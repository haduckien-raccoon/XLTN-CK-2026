"""Run nested speaker-disjoint R07 adapter selection and GMM–HMM evaluation."""

import argparse
from pathlib import Path
from time import perf_counter

from joblib import load
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from common import atomic_file, digest, fingerprint, inference_part, read_json, save_model, write_csv, write_json, write_npz
from r01_inputs import FOLDS, add_inputs
from r04_data import pack, partition, resolve
from r04_engine import BankedHMM
from r05 import metrics
from r05_inputs import PROTOCOLS, arrival, parameters, prepare_query, score_sequences
import r07_adapter as learn
import v12
from word_v10 import Trial
from word_v11 import Norm, _normalize_train
from word_v12 import MapConfig, _fit_cluster_models, _fit_options, _train_clusters, fit_clusters
from word_hmm import fit_recognizer


SEED = 42
PRIMARY = "inductive"
STATE_MODES = ("C2", "C3", "C4")
REFERENCE_METHODS = {"inductive": "A1", "online": "T4", "batch": "B3"}


def inputs(args, resolved, fold, inner):
    protocol, _, _, _, _, p06, _, inner_models, r03, _ = resolved
    record, frozen, model, arrays, _ = partition(resolved, fold, inner)
    train, validation = record["train"], record["validation"]
    if set(train["speaker"]) & set(validation["speaker"]):
        raise ValueError("Optimization and evaluation speakers overlap.")
    features, _ = _normalize_train(train, Norm(**protocol["baseline"]["normalization"]))
    scaled = [model["common"].scaler.transform(x) for x in features]
    origin = np.flatnonzero(train["copy_type"] == "orig")
    originals = {key: np.asarray(train[key])[origin] for key in ("file", "speaker", "word_id")}
    sample = pack([scaled[i] for i in origin], originals, args.device, torch.float32)
    folder = (inner_models if inner else p06) / f"fold{fold}"
    align_path = folder / "train_frames.npz"
    hard, soft = alignments(align_path, train, origin, sample)
    graph_path = r03 / f"fold{fold}" / ("inner/inner_graph.npz" if inner else "outer_train_graph.npz")
    with np.load(graph_path, allow_pickle=False) as data:
        graph = data["weights"]
        if (set(data["speakers"]) != set(originals["speaker"]) or set(data["file_id"]) != set(originals["file"])
                or data["counts"].sum() != len(origin) or not np.allclose(graph, graph.T)
                or not np.isfinite(graph).all() or (graph < 0).any() or np.diag(graph).any()):
            raise ValueError("R03 graph must come from OOF predictions on the current train originals.")
    clusters = fit_clusters(train, protocol["baseline"]["map"]["k"])
    order = arrival(validation["speaker"])
    blind = inference_part(validation)
    queries = {mode: prepare_query(blind, model, clusters, mode, order)[0] for mode in PROTOCOLS}
    return {"train": train, "validation": validation, "model": model, "arrays": arrays, "frozen": frozen,
            "all_training": pack(scaled, train, args.device, torch.float32), "sample": sample,
            "hard": hard, "soft": soft, "graph": torch.as_tensor(graph, device=args.device, dtype=torch.float32),
            "queries": queries, "clusters": clusters, "blind": blind,
            "provenance": {"train_speakers": sorted(set(train["speaker"])),
                           "validation_speakers": sorted(set(validation["speaker"])),
                           "train_originals": len(origin), "train_hmm": len(scaled),
                           "alignment_sha256": digest(align_path), "graph_sha256": digest(graph_path)}}


def alignments(path, train, origin, sample):
    with np.load(path, allow_pickle=False) as data:
        for cached, key in (("filenames", "file"), ("speaker", "speaker"), ("word_id", "word_id"), ("copy_type", "copy_type")):
            if not np.array_equal(data[cached], train[key]):
                raise ValueError(f"Alignment inventory mismatch in {path}: {key}.")
        offsets, states = data["offsets"], data["n_states"]
        if not np.array_equal(offsets, train["features"].boundaries):
            raise ValueError("Alignment spans must match the MFCC frames.")
        hard = np.zeros((*sample.x.shape[:2], int(states.max())), dtype=np.float32)
        soft = np.zeros_like(hard)
        # Decompress the frame arrays once, then visit the original utterances.
        all_posterior, all_state = data["posterior"], data["alignment"]
        for row, src in enumerate(origin):
            span = slice(offsets[src], offsets[src + 1])
            length = int(sample.sizes[row])
            posterior, state = all_posterior[span, :states[src]], all_state[span]
            if ((state < 0).any() or (state >= states[src]).any() or (posterior < 0).any()
                    or not np.allclose(posterior.sum(1), 1, atol=1e-5, rtol=0)):
                raise ValueError("Invalid Viterbi or posterior alignment.")
            hard[row, np.arange(length), state] = 1.
            soft[row, :length, :states[src]] = posterior
    return tuple(torch.as_tensor(x, device=sample.x.device) for x in (hard, soft))


def fit_hmm(data, enhanced, protocol, jobs):
    config = protocol["baseline"]
    recipe = v12.recipe(protocol)
    trial, spec = Trial(**config["trial"]), MapConfig(**config["map"])
    train = data["train"]
    common = fit_recognizer(enhanced, train["word_id"], recipe.hmm, recipe.em,
                            **_fit_options(train, trial, data["model"]["common"].normalization, jobs))
    common.require_final_state = recipe.final_state
    scaled = [common.scaler.transform(x) for x in enhanced]
    adapted = _fit_cluster_models(common, scaled, train["word_id"], _train_clusters(train, data["clusters"]),
                                  spec, recipe, trial, jobs)
    return {"common": common, "adapted": adapted}


def scorer(arrays, device):
    return BankedHMM(arrays, "M0", device=device, dtype=torch.float32)


def reference_scores(data, device, modes, r05=None, fold=None):
    engine = scorer(data["arrays"], device)
    results = {mode: score_sequences(engine, data["queries"][mode]).max(1) for mode in modes}
    if "batch" in modes:
        known = data["frozen"]["scores"]
        if not np.array_equal(results["batch"].argmax(1), known.argmax(1)):
            raise ValueError("Identity adapter disagrees with V12 batch at file level.")
    if r05 is not None:
        val = data["validation"]
        for mode in modes:
            with np.load(r05 / f"fold{fold}" / mode / "scores.npz", allow_pickle=False) as prior:
                if (not np.array_equal(prior["file_id"], val["file"]) or not np.array_equal(prior["truth"], val["word_id"])
                        or not np.array_equal(prior["speaker"], val["speaker"])
                        or not np.array_equal(prior["A0"].argmax(1), results[mode].argmax(1))
                        or not np.allclose(prior["A0"], results[mode], atol=.03, rtol=0)):
                    raise ValueError(f"R05 and R07 {mode} baseline mismatched at WAV level.")
    return results


def geometry(embedding, word, speaker):
    unit = embedding / np.linalg.norm(embedding, axis=1, keepdims=True).clip(min=1e-8)
    d = 1 - unit @ unit.T
    a, b = np.triu_indices(len(word), k=1)
    same_word, same_speaker = word[a] == word[b], speaker[a] == speaker[b]
    distance = d[a, b]
    # Train a post-hoc four-speaker probe on odd words and test on even words.
    # The held-speaker labels enter this diagnostic only, after the adapter is locked.
    odd = word % 2 == 1
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    probe.fit(embedding[odd], speaker[odd])
    return {"intra_word_cross_speaker": float(distance[same_word & ~same_speaker].mean()),
            "inter_word_same_speaker": float(distance[~same_word & same_speaker].mean()),
            "inter_word_cross_speaker": float(distance[~same_word & ~same_speaker].mean()),
            "speaker_probe_accuracy": float(probe.score(embedding[~odd], speaker[~odd]))}


def candidate(data, architecture, mode, args, seed, path, stage):
    checkpoint, info = path / "adapter.pt", path / "training.json"
    if info.is_file():
        report = read_json(info)
        if digest(checkpoint) != report["adapter_sha256"]:
            raise ValueError("Stored R07 adapter failed its checksum.")
        net = learn.Learner(architecture).to(args.device)
        net.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
        return net.eval().requires_grad_(False), report
    net, history, elapsed = learn.train(data["sample"], data["hard"], data["soft"], data["graph"],
                                        architecture, mode, args.epochs, seed)
    atomic_file(checkpoint, lambda temp: torch.save(net.state_dict(), temp))
    val = pack(data["queries"][PRIMARY], data["blind"], args.device, torch.float32)
    _, embedding, prediction, drift = learn.transform(net.adapter, val, net.classifier)
    target = data["validation"]
    report = {"architecture": architecture, "objective": "L1" if mode == "L1" else "L2", "contrastive": mode,
              "epochs": args.epochs, "seed": seed, "fit_adapter_seconds": elapsed,
              "head_correct": int((prediction + 1 == target["word_id"]).sum()),
              "n": len(prediction), "drift_rms": drift, "adapter_sha256": digest(checkpoint),
              **geometry(embedding, target["word_id"], target["speaker"]), "history": history}
    write_json(info, report)
    print(f"{stage} {architecture}/{mode} · head {report['head_correct']}/{len(prediction)} · RMS {drift:.4f}", flush=True)
    return net, report


def evaluate(data, net, modes, args, protocol, path, report):
    dest, fit = path / "model.joblib", path / "hmm.json"
    if fit.is_file():
        meta = read_json(fit)
        if digest(dest) != meta["sha256"] or meta["adapter_sha256"] != report["adapter_sha256"]:
            raise ValueError("R07 refitted HMM checksum does not match its adapter.")
        model = load(dest)
    else:
        start = perf_counter()
        transformed, _, _, _ = learn.transform(net.adapter, data["all_training"])
        model = fit_hmm(data, transformed, protocol, args.jobs)
        save_model(dest, model)
        meta = {"sha256": digest(dest), "adapter_sha256": report["adapter_sha256"],
                "hmm_model_bytes": dest.stat().st_size, "valid_training_utterances": len(transformed),
                "fit_hmm_seconds": perf_counter() - start}
        write_json(fit, meta)
    engine = scorer(parameters(model), args.device)
    scores, latency = {}, {}
    for mode in modes:
        start = perf_counter()
        samples = pack(data["queries"][mode], data["blind"], args.device, torch.float32)
        transformed, _, _, _ = learn.transform(net.adapter, samples)
        values = [model["common"].scaler.transform(x) for x in transformed]
        scores[mode] = score_sequences(engine, values).max(1)
        latency[mode] = 1000 * (perf_counter() - start) / len(values)
    return scores, {**meta, "ms_per_wav": latency}


def compute_metrics(scores, baseline, validation):
    return metrics(scores, validation["word_id"], baseline.argmax(1) + 1, validation["speaker"])


def screen(args, resolved, fold, root):
    data = inputs(args, resolved, fold, inner=True)
    write_json(root / "data.json", data["provenance"])
    seed = SEED + fold
    validation = data["validation"]
    reference = reference_scores(data, args.device, (PRIMARY,))[PRIMARY]
    trials = {}

    def run(arch, mode):
        name = f"{arch}-{mode}"
        trials[name] = candidate(data, arch, mode, args, seed, root / name, f"inner {fold}")
        return name

    def head_key(name):
        row = trials[name][1]
        return (-row["head_correct"], row["drift_rms"], name)

    c1 = min((run(arch, "C1") for arch in learn.ARCHITECTURES), key=head_key)
    arch = trials[c1][1]["architecture"]
    state = min((run(arch, mode) for mode in STATE_MODES), key=head_key)
    l1 = run(arch, "L1")
    finalists = {}
    for name in (c1, state):
        net, report = trials[name]
        scores, cost = evaluate(data, net, (PRIMARY,), args, resolved[0], root / name, report)
        row = compute_metrics(scores[PRIMARY], reference, validation)
        finalists[name] = {**row, **cost}
        print(f"inner {fold} {name} · Inductive HMM {row['correct']}/{row['n']}", flush=True)
    chosen = min(finalists, key=lambda name: (-finalists[name]["correct"], -finalists[name]["top3"],
                                               finalists[name]["broken"], name))
    overview = {"architecture": arch, "l1": l1, "l2": chosen, "c1": c1, "state": state,
                "inner_baseline": compute_metrics(reference, reference, validation), "finalists": finalists,
                "trials": [{k: v for k, v in report.items() if k != "history"} for _, report in trials.values()]}
    write_json(root / "selection.json", overview)
    return arch, trials[chosen][1]["contrastive"]


def outer_fold(args, resolved, fold, path, r05, selection):
    root = path / "outer"
    data = inputs(args, resolved, fold, inner=False)
    write_json(root / "data.json", data["provenance"])
    part = data["validation"]
    freeze = {"file_id": np.asarray(part["file"]), "truth": part["word_id"], "speaker": part["speaker"]}
    baseline = reference_scores(data, args.device, PROTOCOLS, r05, fold)
    methods = {"A0": baseline}
    start_seed = SEED + 100 + fold
    quality, cost = {}, {}
    arch, contrastive_mode = selection
    for name, architecture, mode in (("A0", "A0", "L1"), ("L1", arch, "L1"), ("L2", arch, contrastive_mode)):
        folder = root / name
        net, report = candidate(data, architecture, mode, args, start_seed, folder, f"outer {fold}")
        quality[name] = {k: v for k, v in report.items() if k != "history"}
        if name != "A0":
            methods[name], cost[name] = evaluate(data, net, PROTOCOLS, args, resolved[0], folder, report)
    for mode in PROTOCOLS:
        with np.load(r05 / f"fold{fold}" / mode / "scores.npz", allow_pickle=False) as prior:
            reference = prior[REFERENCE_METHODS[mode]]
        write_npz(root / f"{mode}.npz", **freeze, **{name: scores[mode] for name, scores in methods.items()}, R05=reference)
        rows = {name: compute_metrics(scores[mode], baseline[mode], part) for name, scores in methods.items()}
        print(f"outer {fold} · {mode} · " + " · ".join(f"{name} {row['correct']}/{row['n']}" for name, row in rows.items()), flush=True)
    write_json(root / "diagnostics.json", {"features": quality, "cost": cost})


def summarize(root, folds):
    output, by_fold, by_speaker, predictions, diagnostics, screening = [], [], [], [], [], []
    for fold in folds:
        folder = root / f"fold{fold}"
        info = read_json(folder / "outer" / "diagnostics.json")
        diagnostics.extend({"fold": fold, "method": name, **features} for name, features in info["features"].items())
        selection = read_json(folder / "inner" / "selection.json")
        for trial in selection["trials"]:
            label = f"{trial['architecture']}-{trial['contrastive']}"
            hmm = selection["finalists"].get(label, {})
            screening.append({"fold": fold, **trial, "hmm_correct": hmm.get("correct", ""),
                              "hmm_fixed": hmm.get("fixed", ""), "hmm_broken": hmm.get("broken", ""),
                              "inner_baseline_correct": selection["inner_baseline"]["correct"],
                              "selected_l2": label == selection["l2"]})
    for mode in PROTOCOLS:
        rows = []
        for fold in folds:
            with np.load(root / f"fold{fold}" / "outer" / f"{mode}.npz", allow_pickle=False) as archive:
                data = dict(archive)
            rows.append(data)
            for name in ("A0", "R05", "L1", "L2"):
                by_fold.append({"fold": fold, "protocol": mode, "method": name,
                                **metrics(data[name], data["truth"], data["A0"].argmax(1) + 1, data["speaker"])})
        merged = {key: np.concatenate([data[key] for data in rows]) for key in rows[0]}
        for name in ("A0", "R05", "L1", "L2"):
            y, people, prior = merged["truth"], merged["speaker"], merged["A0"].argmax(1) + 1
            values = merged[name]
            output.append({"protocol": mode, "method": name, **metrics(values, y, prior, people)})
            for speaker in np.unique(people):
                idx = people == speaker
                by_speaker.append({"protocol": mode, "method": name, "speaker": str(speaker),
                                   **metrics(values[idx], y[idx], prior[idx], people[idx])})
            for fold, group in zip(folds, rows, strict=True):
                predictions.extend({"fold": fold, "protocol": mode, "method": name, "file_id": str(f),
                                    "speaker": str(s), "truth": int(t), "prediction": int(p)}
                                   for f, s, t, p in zip(group["file_id"], group["speaker"], group["truth"],
                                                         group[name].argmax(1) + 1, strict=True))
    for filename, rows in (("summary", output), ("by_fold", by_fold), ("by_speaker", by_speaker),
                           ("predictions", predictions), ("diagnostics", diagnostics), ("inner_screen", screening)):
        write_csv(root / f"{filename}.csv", rows)
    counts = {(row["fold"], row["method"]): row["correct"] for row in by_fold if row["protocol"] == PRIMARY}
    delta_a0 = [counts[f, "L2"] - counts[f, "A0"] for f in folds]
    delta_l1 = [counts[f, "L2"] - counts[f, "L1"] for f in folds]
    delta_r05 = [counts[f, "L2"] - counts[f, "R05"] for f in folds]
    full = tuple(folds) == FOLDS
    write_json(root / "gates.json", {"folds": folds, "full_five_fold_evaluation": full,
                                    "l2_minus_a0": delta_a0, "l2_minus_l1": delta_l1, "l2_minus_r05": delta_r05,
                                    "adversarial": full and sum(delta_a0) > 0 and sum(d > 0 for d in delta_a0) >= 3
                                    and sum(delta_l1) > 0,
                                    "r05_b3": full and sum(delta_r05) > 0 and sum(d > 0 for d in delta_a0) >= 3})


def r05_reference(args, resolved):
    options = [p for p in (args.output / "r05" / "runs").glob("*") if (p / "summary.csv").is_file()]
    if args.r05 is None and len(options) != 1:
        raise ValueError("Choose the complete three-protocol comparison with --r05.")
    root = (args.r05 or options[0]).resolve()
    run = read_json(root / "manifest.json")
    cache = read_json(args.output / "r05" / "inputs" / run["input_cache"] / "manifest.json")
    if (run["folds"] != list(FOLDS) or cache["features"] != resolved[3]
            or cache["baseline"] != read_json(resolved[1] / "manifest.json")["run_id"]):
        raise ValueError("R05 does not use the frozen R07 feature inventory and five folds.")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--r03", type=Path)
    parser.add_argument("--r05", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    args = parser.parse_args()
    if args.jobs < 1 or args.epochs < 1 or len(set(args.folds)) != len(args.folds):
        parser.error("Use positive jobs and epochs and distinct folds.")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    resolved = resolve(args)
    r05 = r05_reference(args, resolved)
    folds = sorted(args.folds)
    key = {"baseline": resolved[1].name, "features": resolved[3], "p06": digest(resolved[5] / "summary.json"),
           "r02_inner_models": resolved[7].name, "r03": resolved[8].name, "r05": r05.name,
           "folds": folds, "epochs": args.epochs, "device": args.device, "torch": torch.__version__, "seed": SEED,
           "code": {p.name: digest(p) for p in map(Path, (__file__, learn.__file__))}}
    root = args.output.resolve() / "r07" / "runs" / fingerprint(key)[:20]
    write_json(root / "manifest.json", key)
    print(f"R07 · {root}", flush=True)
    # Verify the identity and padding contract before any fitting.
    check = torch.randn(2, 15, learn.DIM, device=args.device)
    lengths = torch.tensor([9, 15], device=args.device)
    check *= learn.frames_mask(check, lengths)[..., None]
    for name in ("A0", *learn.ARCHITECTURES):
        instance = learn.Adapter(name).to(args.device)
        if not torch.equal(instance(check, lengths), check):
            raise ValueError(f"{name} failed exact identity initialization.")
    for fold in folds:
        path = root / f"fold{fold}"
        selection = screen(args, resolved, fold, path / "inner")
        outer_fold(args, resolved, fold, path, r05, selection)
    summarize(root, folds)
    print(f"R07 · results {root / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()

"""Evaluate frozen GMM–HMM neural emission residuals with nested speaker splits."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from common import atomic_file, digest, fingerprint, inference_part, read_json, write_csv, write_json, write_npz
from r01_inputs import FOLDS, add_inputs
from r03_inputs import next_group
from r04_data import pack, partition, resolve
from r04_engine import BankedHMM, small_forward_check
from r05 import metrics
from r05_inputs import arrival, get, path_for, prepare_query
import r04_engine
import r08_emission as neural
from word_v12 import fit_clusters


SEED = 42
MODES = ("inductive", "batch")
METHODS = ("N0", "R05-A1", *neural.ARCHITECTURES, *neural.OBJECTIVES, "N-selected")


def r05_paths(args, resolved):
    available = [p for p in (args.output / "r05" / "runs").glob("*") if (p / "summary.csv").exists()]
    if args.r05 is None and len(available) != 1:
        raise ValueError("Select one complete R05 run with --r05.")
    run = args.r05 or available[0]
    output = read_json(run / "manifest.json")
    cache = args.output / "r05" / "inputs" / output["input_cache"]
    provenance = read_json(cache / "manifest.json")
    if (output["folds"] != list(FOLDS) or provenance["features"] != resolved[3]
            or provenance["baseline"] != read_json(resolved[1] / "manifest.json")["run_id"]):
        raise ValueError("R05 comparisons must refer to the same corpus and frozen folds.")
    return run, cache


def load_fold(args, resolved, cache, fold, inner):
    record, frozen, model, arrays, checksum = partition(resolved, fold, inner)
    train, val = record["train"], record["validation"]
    if model["common"].require_final_state or set(train["speaker"]) & set(val["speaker"]):
        raise ValueError("R08 expects the frozen V12 end condition and disjoint validation speakers.")
    group = next_group(fold) if inner else fold
    path = path_for(cache, (fold, group) if inner else (), group)
    reference = get(path)
    if (not np.array_equal(reference["file_id"], val["file"]) or not np.array_equal(reference["truth"], val["word_id"])
            or not np.array_equal(reference["speaker"], val["speaker"])
            or not np.array_equal(reference["frames"], np.diff(val["features"].boundaries))):
        raise ValueError("R05 cache and R08 evaluation inventory differ.")
    clusters = fit_clusters(train, 2)
    engine = BankedHMM(arrays, "M0", device=args.device, dtype=torch.float32).requires_grad_(False)
    engine.verify()
    return record, model, engine, clusters, reference, frozen, {
        "parameters_sha256": checksum, "r05_scores_sha256": digest(path),
        "training_speakers": sorted(set(train["speaker"])), "evaluation_speakers": sorted(set(val["speaker"]))}


def evaluation_samples(val, model, clusters, order, mode, device):
    blind = inference_part(val)
    seq, _ = prepare_query(blind, model, clusters, mode, order)
    return pack(seq, blind, device, torch.float32)


def verify_n0(args, resolved, cache, fold):
    record, model, engine, clusters, reference, frozen, provenance = load_fold(args, resolved, cache, fold, False)
    val = record["validation"]
    result = {"fold": fold, **provenance, "modes": {}}
    for mode in MODES:
        queries = evaluation_samples(val, model, clusters, reference["arrival"], mode, args.device)
        block = neural.cache(engine, queries)
        all_scores = neural.score(engine, None, block)
        prior = reference[f"{mode}_scores"]
        label = all_scores.max(1).argmax(1)
        if (not np.allclose(all_scores, prior, atol=.04, rtol=0)
                or not np.array_equal(label, prior.max(1).argmax(1))
                or (mode == "batch" and not np.array_equal(label, frozen["scores"].argmax(1)))):
            raise ValueError(f"N0 failed R05/V12 per-WAV parity in fold {fold} {mode}.")
        # Every neural architecture also reproduces N0 at initialization.
        x, lengths, _, base, _ = block.batch(slice(0, 8))
        for family in neural.ARCHITECTURES:
            net = neural.Residual(neural.Trial(family, "L2"), engine.valid).to(args.device)
            with torch.no_grad():
                correction, _ = net(x, lengths)
                points = engine.forward_emissions(neural.enhanced_emissions(base, correction, .25), lengths)
            if torch.count_nonzero(correction).item() or not np.array_equal(points.cpu().numpy(), all_scores[:len(x)]):
                raise ValueError(f"{family} failed exact zero-residual initialization.")
        result["modes"][mode] = {"correct": int((label + 1 == reference["truth"]).sum()), "files": len(label),
                                 "max_bank_difference": float(np.max(np.abs(all_scores - prior)))}
        del block
    return result


def training_samples(train, model, clusters, engine, aligned, device):
    original = np.flatnonzero(train["copy_type"] == "orig")
    data = {key: np.asarray(train[key])[original] for key in ("speaker", "file", "word_id")}
    data["features"] = [train["features"][i] for i in original]
    seq, _ = prepare_query(data, model, clusters, mode="inductive", order=arrival(data["speaker"]))
    samples = pack(seq, data, device, torch.float32)
    width = engine.valid.shape[1]
    target = np.zeros((*samples.x.shape[:2], width), dtype=np.float32)
    with np.load(aligned, allow_pickle=False) as archive:
        for a, b in (("filenames", "file"), ("copy_type", "copy_type"), ("speaker", "speaker"), ("word_id", "word_id")):
            if not np.array_equal(archive[a], train[b]):
                raise ValueError("P06 alignment IDs do not match training inputs.")
        offsets, sizes, posterior = archive["offsets"], archive["n_states"], archive["posterior"]
        if not np.array_equal(offsets, train["features"].boundaries):
            raise ValueError("P06 posterior frame positions do not match MFCC.")
        expected = engine.valid.sum(1).cpu().numpy()
        for row, index in enumerate(original):
            first, stop = offsets[index:index + 2]
            count = sizes[index]
            value = posterior[first:stop, :count]
            if (count != expected[train["word_id"][index] - 1] or stop - first != samples.sizes[row]
                    or (value < 0).any() or not np.allclose(value.sum(1), 1., atol=1e-5, rtol=0)):
                raise ValueError("P06 posterior has invalid mass or incompatible state count.")
            target[row, :stop-first, :count] = value
    return neural.cache(engine, samples, torch.as_tensor(target, device=device))


def inputs(args, resolved, cache, fold, inner):
    record, model, engine, clusters, reference, _, provenance = load_fold(args, resolved, cache, fold, inner)
    aligned = (resolved[7] if inner else resolved[5]) / f"fold{fold}" / "train_frames.npz"
    train = training_samples(record["train"], model, clusters, engine, aligned, args.device)
    queries = evaluation_samples(record["validation"], model, clusters, reference["arrival"], "inductive", args.device)
    validation = neural.cache(engine, queries)
    n0 = neural.score(engine, None, validation).max(1)
    if not np.array_equal(n0.argmax(1), reference["inductive_scores"].max(1).argmax(1)):
        raise ValueError("Cached inductive N0 predictions differ from R05.")
    provenance.update({"alignment_sha256": digest(aligned), "original_train_wavs": len(train.samples.sizes)})
    return engine, train, validation, n0, reference, provenance


def screen(args, engine, train, validation, n0, reference, fold):
    results = {"probe": {}, "full": {}}
    labels = (reference["truth"], n0.argmax(1) + 1, reference["speaker"])

    def test(trial, stage):
        traces = results[stage]
        if trial not in traces:
            budget = {"epochs": args.probe_epochs, "steps": args.probe_steps} if stage == "probe" else {"epochs": args.epochs}
            _, history, best, elapsed = neural.fit(engine, trial, train, seed=SEED + fold,
                                                    validation=validation, labels=labels, **budget)
            traces[trial] = {"trial": asdict(trial), "best": best, "history": history, "seconds": elapsed}
        return trial

    def choose(trials, stage):
        return max(trials, key=lambda trial: neural.preference(results[stage][trial]["best"]))

    initial = [test(neural.Trial(n, loss), "probe") for n in neural.ARCHITECTURES for loss in neural.OBJECTIVES]
    nonlinear = choose([t for t in initial if t.architecture != "N1"], "probe")
    test(replace(nonlinear, hidden=64), "probe")
    best = choose(results["probe"], "probe")
    for alpha in (.05, .25):
        test(replace(best, alpha=alpha), "probe")
    best = choose(results["probe"], "probe")
    test(replace(best, learning_rate=.0001), "probe")
    chosen = {name: test(choose([t for t in results["probe"] if t.architecture == name], "probe"), "full")
              for name in neural.ARCHITECTURES}
    best_arch = choose(chosen.values(), "full")
    matched = {loss: test(replace(best_arch, loss=loss), "full") for loss in neural.OBJECTIVES}
    chosen.update(matched)
    chosen["N-selected"] = choose(chosen.values(), "full")
    final = {name: {"trial": asdict(t), "selected_epoch": results["full"][t]["best"]["epoch"],
                    "inner_correct": results["full"][t]["best"]["correct"]} for name, t in chosen.items()}
    return final, {stage: list(p.values()) for stage, p in results.items()}


def test_outer(args, resolved, cache, r05, fold, root, selected):
    engine, train, val, n0, reference, provenance = inputs(args, resolved, cache, fold, False)
    file_id, speaker, truth = (reference[k] for k in ("file_id", "speaker", "truth"))
    prior_file = r05 / f"fold{fold}" / "inductive" / "scores.npz"
    with np.load(prior_file, allow_pickle=False) as r05_scores:
        if not all(np.array_equal(r05_scores[k], reference[k]) for k in ("file_id", "speaker", "truth")) or not np.array_equal(
            r05_scores["A0"].argmax(1), n0.argmax(1),
        ):
            raise ValueError("R05-A1 results do not match the R08 WAV inventory and N0 scores.")
        comparison = r05_scores["A1"]
    scores = {"N0": n0, "R05-A1": comparison}
    tested, metadata = {}, {}
    for name, info in selected.items():
        trial, epochs = neural.Trial(**info["trial"]), info["selected_epoch"]
        pair = trial, epochs
        if pair not in tested:
            model, history, _, elapsed = neural.fit(engine, trial, train, epochs, SEED + 100 + fold)
            start = perf_counter()
            points = neural.score(engine, model, val)
            ms = 1000 * (perf_counter() - start) / len(truth)
            checkpoint = root / "checkpoints" / f"{fingerprint(info)[:12]}.pt"
            atomic_file(checkpoint, lambda p: torch.save({k: v.cpu() for k, v in model.state_dict().items()}, p))
            tested[pair] = points.max(1), {**info, "history": history, "fit_seconds": elapsed, "ms_per_cached_wav": ms,
                                           "emission_rms": neural.drift(model, val), "checkpoint": checkpoint.name,
                                           "checkpoint_sha256": digest(checkpoint), "bytes": checkpoint.stat().st_size,
                                           "neural_parameters": sum(p.numel() for p in model.parameters())}
        scores[name], metadata[name] = tested[pair]
    write_npz(root / "scores.npz", **scores, file_id=file_id, speaker=speaker, truth=truth)
    write_json(root / "fits.json", {"provenance": provenance, "methods": metadata})
    print(f"outer {fold} · " + " · ".join(f"{key} {int((scores[key].argmax(1) + 1 == truth).sum())}"
          for key in METHODS), flush=True)


def summarize(path, folds):
    slices, by_fold, rows, speakers, predictions = [], [], [], [], []
    for fold in folds:
        with np.load(path / f"fold{fold}" / "outer" / "scores.npz", allow_pickle=False) as data:
            block = dict(data)
        slices.append(block)
        for method in METHODS:
            m = metrics(block[method], block["truth"], block["N0"].argmax(1) + 1, block["speaker"])
            by_fold.append({"fold": fold, "method": method, **m})
    data = {k: np.concatenate([s[k] for s in slices]) for k in slices[0]}
    if len(set(data["file_id"])) != len(data["file_id"]):
        raise ValueError("R08 outer folds must cover distinct WAVs.")
    truth, speaker, reference = data["truth"], data["speaker"], data["N0"].argmax(1) + 1
    for method in METHODS:
        scores = data[method]
        rows.append({"method": method, **metrics(scores, truth, reference, speaker)})
        for who in sorted(set(speaker)):
            match = speaker == who
            speakers.append({"method": method, "speaker": str(who),
                             **metrics(scores[match], truth[match], reference[match], speaker[match])})
        for fold, group in zip(folds, slices, strict=True):
            predictions.extend({"fold": fold, "method": method, "file_id": str(f), "speaker": str(s),
                                "truth": int(y), "prediction": int(p)} for f, s, y, p in zip(
                                    group["file_id"], group["speaker"], group["truth"], group[method].argmax(1) + 1, strict=True))
    for name, values in (("summary", rows), ("by_fold", by_fold), ("by_speaker", speakers), ("predictions", predictions)):
        write_csv(path / f"{name}.csv", values)
    per_fold = {(r["fold"], r["method"]): r["correct"] for r in by_fold}
    delta = [per_fold[f, "N-selected"] - per_fold[f, "R05-A1"] for f in folds]
    enough = tuple(folds) == FOLDS and sum(delta) >= 5 and sum(d > 0 for d in delta) >= 3
    write_json(path / "gates.json", {"protocol": "inductive", "delta_vs_r05_a1_by_fold": delta,
                                    "net": sum(delta), "wins": sum(d > 0 for d in delta), "open_n4_n5": enough})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--r05", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--probe-epochs", type=int, default=4)
    parser.add_argument("--probe-steps", type=int, default=16)
    args = parser.parse_args()
    if not (0 < args.probe_epochs <= args.epochs <= 20 and args.probe_steps > 0
            and len(set(args.folds)) == len(args.folds)):
        parser.error("Use distinct folds, valid budgets and no more than 20 epochs.")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    resolved = resolve(args, require_graph=False)
    r05, cache = r05_paths(args, resolved)
    folds = sorted(args.folds)
    key = {"features": resolved[3], "baseline": resolved[1].name, "inner": resolved[7].name,
           "p06": digest(resolved[5] / "summary.json"), "r05": r05.name, "r05_cache": cache.name,
           "torch": torch.__version__, "device": args.device, "folds": folds, "seed": SEED,
           "budget": [args.probe_epochs, args.probe_steps, args.epochs],
           "code": {p.name: digest(p) for p in map(Path, (__file__, neural.__file__, r04_engine.__file__))}}
    root = args.output / "r08" / "runs" / fingerprint(key)[:20]
    write_json(root / "manifest.json", key)
    print(f"R08 · {root}", flush=True)
    check = small_forward_check()
    parity = []
    for fold in folds:
        row = verify_n0(args, resolved, cache, fold)
        parity.append(row)
        print(f"N0 fold{fold} · " + " · ".join(f"{mode} {row['modes'][mode]['correct']}" for mode in MODES), flush=True)
    write_json(root / "parity.json", {"forward": check, "folds": parity})
    for fold in folds:
        directory = root / f"fold{fold}"
        path = directory / "inner" / "selection.json"
        if path.exists():
            chosen = read_json(path)["chosen"]
        else:
            engine, train, val, n0, reference, provenance = inputs(args, resolved, cache, fold, True)
            chosen, trials = screen(args, engine, train, val, n0, reference, fold)
            write_json(path, {"chosen": chosen, "trials": trials, "provenance": provenance})
            del engine, train, val, n0, reference
        print(f"inner {fold} · {chosen['N-selected']}", flush=True)
        if not (directory / "outer" / "fits.json").exists():
            test_outer(args, resolved, cache, r05, fold, directory / "outer", chosen)
    summarize(root, folds)
    print(f"R08 · results {root / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()

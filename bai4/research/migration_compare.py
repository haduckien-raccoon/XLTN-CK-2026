"""Evaluate inherited R02, R03 and R08 methods against the same V10 anchors."""

import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import perf_counter, sleep
from types import SimpleNamespace

from joblib import load, hash as object_hash
from numba import set_num_threads
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from common import atomic_file, digest, fingerprint, inference_part, read_json, save_model, write_csv, write_json, write_npz
import final_batch
from migration_v10 import EXPECTED, Inputs, scaled
from r01_inputs import FOLDS, add_inputs
import r02_sharing as share
import r02_states as acoustic
import r03
import r03_experts as experts
from r03_features import FEATURES, feature_path, fit_medoids, hmm_arrays, load_features, tasks
from r03_inputs import next_group
from r04_data import pack
from r04_engine import BankedHMM
from r05 import metrics
import r08
import r08_emission as neural
from word_audio import WORD_IDS
from word_feature_cache import normalize, sequences
from word_v4 import _pack


METHODS = ("M02", "M03", "M04")


def native(model, part):
    return model.score_both(sequences(part, "v4"))[int(model.require_final_state)]


def validation(inputs, group):
    # Outer caches contain the large train portion as well. Map instead of
    # allocating that portion when only the validation records are needed.
    return load(inputs.paths[group - 1], mmap_mode="r")["validation"]


def evidence(model, train):
    wrapped = {"common": model, "adapted": {}}
    means, covariance, weights, offsets, stay, advance = hmm_arrays(wrapped)
    count = np.diff(offsets)
    occupancy = np.zeros(offsets[-1])
    x = scaled(model, train)
    posteriors = []
    with threadpool_limits(limits=1):
        for word, frames in zip(train["word_id"], x, strict=True):
            _, posterior = model.models[word].score_samples(frames)
            a, b = offsets[word - 1:word + 1]
            if not np.allclose(posterior.sum(1), 1., atol=1e-7, rtol=0):
                raise ValueError("Invalid V10 training state posterior.")
            occupancy[a:b] += posterior.sum(0)
            posteriors.append(posterior.astype(np.float32))
    states = acoustic.States(np.repeat(WORD_IDS, count), np.concatenate([np.arange(k) for k in count]),
                            offsets, means, covariance, np.exp(weights), np.exp(stay), np.exp(advance), occupancy)
    return states, x, posteriors


def compare(points, base, part):
    return metrics(points, part["word_id"], base.argmax(1) + 1, part["speaker"])


def shared_scores(states, acoustics, model, part):
    x = scaled(model, inference_part(part))
    flat = np.concatenate(x)
    with threadpool_limits(limits=1):
        return share.score(acoustics, (flat, flat**2, np.r_[0, np.cumsum([len(z) for z in x])]),
                           states.offsets, states.stay, states.advance)


def migration_s1(inner, outer, inner_part, outer_part, baseline, target):
    m, states = inner[:2]
    distances = acoustic.state_distances(states)
    specs = acoustic.SCREEN
    original = native(m, inner_part)
    if not np.allclose(shared_scores(states, share.original(states), m, inner_part), original, atol=1e-7, rtol=0):
        raise ValueError("M02 unshared scorer differs from V10.")
    trials = []

    def search(spec, strengths):
        pool = share.templates(states, acoustic.memberships(states, distances, spec))
        for alpha in strengths:
            variant = share.apply(states, pool, "S1", alpha)
            stats = compare(shared_scores(states, variant, m, inner_part), original, inner_part)
            trials.append(({**asdict(spec), "alpha": alpha, **stats}, spec))

    def prefer(item):
        return item[0]["correct"], -item[0]["broken"], -item[0]["alpha"]

    for spec in specs:
        search(spec, (.50,))
    for _, spec in sorted(trials, key=prefer, reverse=True)[:2]:
        search(spec, (x for x in share.ALPHAS if x != .50))
    best, spec = max(trials, key=prefer)
    m, states = outer[:2]
    pools = share.templates(states, acoustic.memberships(states, acoustic.state_distances(states), spec))
    model = share.apply(states, pools, "S1", best["alpha"])
    points = shared_scores(states, model, m, outer_part)
    bundle = {**share.pack(model, states, {"common": m}), "input": "v10-weighted-cmn"}
    save_model(target / "M02.joblib", bundle)
    saved = load(target / "M02.joblib")
    replay = shared_scores(SimpleNamespace(offsets=saved["offsets"], stay=saved["stay"], advance=saved["advance"]),
                           share.unpack(saved), SimpleNamespace(scaler=saved["scaler"]), outer_part)
    np.testing.assert_array_equal(points, replay)
    info = {"chosen": best, "trials": [r for r, _ in trials], "model_bytes": (target / "M02.joblib").stat().st_size,
            "independent_parameters": share.independent_parameters(bundle), "promote_inner": best["net_gain"] > 0}
    return {"M02": points, "M02-policy": points if info["promote_inner"] else baseline}, info


def engine_v10(model, device):
    n = np.asarray([model.models[w].n_components for w in WORD_IDS])
    shape = (52, int(n.max()), 2, 39)
    mu, cov, weight = np.zeros(shape), np.ones(shape), np.full(shape[:-1], .5)
    stay = np.zeros(shape[:2])
    for row, word in enumerate(WORD_IDS):
        hmm = model.models[word]
        k = n[row]
        if model.require_final_state or not np.array_equal(hmm.startprob_, np.r_[1., np.zeros(k-1)]):
            raise ValueError("M04 requires the original marginal V10 end condition and initial state.")
        mu[row, :k], cov[row, :k], weight[row, :k] = hmm.means_, hmm.covars_, hmm.weights_
        stay[row, :k-1] = np.log(hmm.transmat_.diagonal()[:-1] / hmm.transmat_.diagonal(1))
    engine = BankedHMM((mu[None], cov, weight, stay, n), "M0", device=device, dtype=torch.float32)
    engine.verify()
    return engine


def neural_data(model, engine, train, raw, posteriors, part, device):
    original = np.flatnonzero(train["copy_type"] == "orig")
    info = {k: np.asarray(train[k])[original] for k in ("file", "word_id", "speaker")}
    sample = pack([raw[i] for i in original], info, device, torch.float32)
    target = np.zeros((*sample.x.shape[:2], engine.valid.shape[1]), dtype=np.float32)
    for row, i in enumerate(original):
        p = posteriors[i]
        target[row, :len(p), :p.shape[1]] = p
    blind = inference_part(part)
    query = pack(scaled(model, blind), blind, device, torch.float32)
    return neural.cache(engine, sample, torch.as_tensor(target, device=device)), neural.cache(engine, query)


def migration_neural(args, fold, inner, outer, inner_part, outer_part, inner_train, outer_train, baseline, target):
    model, _, frames, posterior = inner
    engine = engine_v10(model, args.device)
    training, query = neural_data(model, engine, inner_train, frames, posterior, inner_part, args.device)
    control = native(model, inner_part)
    np.testing.assert_array_equal(neural.score(engine, None, query).max(1).argmax(1), control.argmax(1))
    chosen, trials = r08.screen(args, engine, training, query, control,
                               {"truth": inner_part["word_id"], "speaker": inner_part["speaker"]}, fold)
    selected = chosen["N-selected"]
    del engine, training, query
    model, _, frames, posterior = outer
    engine = engine_v10(model, args.device)
    training, query = neural_data(model, engine, outer_train, frames, posterior, outer_part, args.device)
    control = neural.score(engine, None, query).max(1)
    if not np.allclose(control, baseline, rtol=0, atol=.04) or not np.array_equal(control.argmax(1), baseline.argmax(1)):
        raise ValueError("M04 zero-residual scoring failed V10 parity.")
    def frozen_hash():
        return object_hash({k: v.detach().cpu().numpy() for k, v in engine.state_dict().items()}, hash_name="sha1")

    state = frozen_hash()
    trial = neural.Trial(**selected["trial"])
    zero = neural.Residual(trial, engine.valid).to(args.device)
    np.testing.assert_array_equal(neural.score(engine, zero, query).max(1), control)
    net, history, _, elapsed = neural.fit(engine, trial, training, selected["selected_epoch"], r08.SEED + 100 + fold)
    if state != frozen_hash():
        raise ValueError("M04 changed frozen V10 HMM parameters.")
    points = neural.score(engine, net, query).max(1)
    path = target / "M04.pt"
    atomic_file(path, lambda p: torch.save({k: t.cpu() for k, t in net.state_dict().items()}, p))
    replay = neural.Residual(trial, engine.valid).to(args.device)
    replay.load_state_dict(torch.load(path, weights_only=True, map_location=args.device))
    np.testing.assert_array_equal(neural.score(engine, replay.eval(), query).max(1), points)
    promote = selected["inner_correct"] > int((native(inner[0], inner_part).argmax(1) + 1 == inner_part["word_id"]).sum())
    return {"M04": points, "M04-policy": points if promote else baseline}, {"chosen": chosen, "trials": trials,
                  "fit_history": history, "seconds": elapsed, "emission_rms": neural.drift(net, query),
                  "sha256": digest(path), "model_bytes": path.stat().st_size, "promote_inner": promote}


def create_features(inputs, root, excluded, group):
    path = feature_path(root, excluded, group)
    if path.with_suffix(".json").exists():
        load_features(path)
        return
    used = excluded or (group,)
    val = validation(inputs, group)
    checkpoint = inputs.checkpoint(used)
    spec = read_json(checkpoint / "fit.json")
    if group not in used or set(val["speaker"]) & set(spec["train_speakers"]):
        raise ValueError("M03 HMM/prototype train speakers crossed the OOF split.")
    model = inputs.model(used)
    reference = checkpoint / "medoids.joblib"
    if not reference.exists():
        train, checksum = inputs.train_record(used)
        if checksum != spec["features_sha256"]:
            raise ValueError("M03 medoid training cache differs from the V10 checkpoint.")
        keep = np.flatnonzero(train["copy_type"] == "orig")
        originals = {"features": _pack([normalize(train["features"][i], "v4") for i in keep]),
                     "copy_type": train["copy_type"][keep], "word_id": train["word_id"][keep]}
        save_model(reference, fit_medoids(originals))
        del train
    blind = inference_part(val)
    x = scaled(model, blind)
    bank = native(model, blind)[:, None, :]
    raw = sequences(blind, "v4")
    prior = final_batch.raw_features(raw, load(reference))
    table = final_batch.features({"common": model, "adapted": {}}, x, bank, prior)
    write_npz(path, **table, truth=val["word_id"], speaker=val["speaker"], file_id=np.asarray(val["file"]))
    write_json(path.with_suffix(".json"), {"features_sha256": digest(path), "excluded": list(used), "group": group,
                                        "model_sha256": spec["sha256"], "medoid_sha256": digest(reference)})
    print(f"M03 · {path.parent.name}/{path.stem}", flush=True)


def migration_experts(features, fold, target, baseline):
    strict, calibration, refit, outer = r03.training_data(features, fold)
    if not np.allclose(outer["scores"], baseline, atol=1e-8, rtol=0):
        raise ValueError("M03 feature input disagrees with V10 control.")
    ref = experts.reference(calibration)
    scale = r03.scale(strict)
    graph = experts.build_graph(strict)
    families = [(g, 1, e) for g, e in product(experts.GRAPHS, experts.EXPERTS)]
    families += [(g, 2, e) for g, e in product(("G1", "G2"), ("E1", "E2"))]
    groups, grid = {}, []
    for graph_mode, minimum, family in families:
        key = graph_mode, minimum
        if key not in groups:
            groups[key] = r03.graph_groups(strict, graph_mode, minimum, graph)[0]
        fitted = experts.fit(strict, groups[key], family, FEATURES)
        r03.evaluate_rules(calibration, {"graph": graph_mode, "edge_minimum": minimum, "expert": family, "model": fitted},
                           ("D4",), grid, ref, scale)
    best = max(grid, key=r03.quality)
    fitted, rule = r03.setup_model(best, refit)
    bundle = {"model": fitted, "rule": asdict(rule), "scale": r03.scale(refit)}
    artifact = target / "M03.joblib"
    save_model(artifact, bundle)
    points = final_batch.expert_score(bundle, outer)
    np.testing.assert_array_equal(final_batch.expert_score(load(artifact), outer), points)
    write_csv(target / "M03_inner_grid.csv", grid)
    return {"M03": points, "M03-policy": points if best["net_gain"] > 0 else baseline}, {
        "chosen": best, "strict_speakers": sorted(set(strict["speaker"])), "refit_speakers": sorted(set(refit["speaker"])),
        "sha256": digest(artifact), "model_bytes": artifact.stat().st_size, "promote_inner": best["net_gain"] > 0}


def optional_cache(work, target):
    complete = target / "metrics.json"
    path = target / "scores.npz"
    if complete.exists():
        with np.load(path, allow_pickle=False) as archive:
            return dict(archive)
    result, meta = work()
    write_npz(path, **result)
    write_json(complete, meta)
    return result


def run_fold(args, inputs, root, features, fold):
    group = next_group(fold)
    val, dev = validation(inputs, fold), validation(inputs, group)
    outer_model, inner_model = inputs.model((fold,)), inputs.model((fold, group))
    native_base = native(outer_model, inference_part(val))
    if compare(native_base, native_base, val)["correct"] != EXPECTED[fold - 1]:
        raise ValueError("V10 score no longer reproduces the original fold.")
    table = {"V10": native_base, "truth": val["word_id"], "speaker": val["speaker"], "file_id": np.asarray(val["file"])}
    target = root / f"fold{fold}"
    if set(args.methods) & {"M02", "M04"}:
        inner_train, _ = inputs.train_record(tuple(sorted((fold, group))))
        outer_train, _ = inputs.train_record((fold,))
        left, right = ((m, *evidence(m, t)) for m, t in ((inner_model, inner_train), (outer_model, outer_train)))
        if "M02" in args.methods:
            table.update(optional_cache(lambda: migration_s1(left, right, dev, val, native_base, target / "M02"), target / "M02"))
        if "M04" in args.methods:
            table.update(optional_cache(lambda: migration_neural(args, fold, left, right, dev, val, inner_train, outer_train,
                                                                 native_base, target / "M04"), target / "M04"))
    if "M03" in args.methods:
        table.update(optional_cache(lambda: migration_experts(features, fold, target / "M03", native_base), target / "M03"))
    return table


def eval_all(args, inputs):
    key = {"v10": inputs.root.name, "device": args.device, "budgets": [args.probe_epochs, args.probe_steps, args.epochs],
           "files": {p.name: digest(p) for p in (Path(__file__), Path(final_batch.__file__), Path(r03.__file__),
                                               Path(neural.__file__), Path(r08.__file__))}}
    root = inputs.root / "evaluation" / fingerprint(key)[:20]
    write_json(root / "manifest.json", key)
    features = root / "expert_features"
    print(f"M02–M04 · {root}", flush=True)
    if "M03" in args.methods:
        pending = tasks()
        progress = perf_counter()
        while pending:
            ready = [(e, g) for e, g in pending if (inputs.checkpoint(e or (g,)) / "fit.json").is_file()]
            if not ready and (not args.wait or perf_counter() - progress > 900):
                raise FileNotFoundError(f"Missing V10 checkpoints for {pending[0]}.")
            for e, g in ready:
                create_features(inputs, features, e, g)
                pending.remove((e, g))
                progress = perf_counter()
            if not ready:
                sleep(4)
    blocks, by_fold, summary = [], [], []
    for fold in FOLDS:
        required = ((fold,), (fold, next_group(fold)))
        deadline = perf_counter() + 900
        while args.wait and perf_counter() < deadline and not all((inputs.checkpoint(e) / "fit.json").is_file() for e in required):
            sleep(4)
        block = run_fold(args, inputs, root, features, fold)
        blocks.append(block)
        for m in ("V10", *(name for method in args.methods for name in (method, f"{method}-policy"))):
            by_fold.append({"fold": fold, "method": m, **metrics(block[m], block["truth"], block["V10"].argmax(1) + 1, block["speaker"])})
        print(f"fold{fold} · " + " · ".join(f"{r['method']} {r['correct']}" for r in by_fold if r["fold"] == fold), flush=True)
    full = {k: np.concatenate([block[k] for block in blocks]) for k in blocks[0]}
    for m in ("V10", *(name for method in args.methods for name in (method, f"{method}-policy"))):
        summary.append({"method": m, **metrics(full[m], full["truth"], full["V10"].argmax(1) + 1, full["speaker"])})
    prefix = "-".join(args.methods)
    write_csv(root / f"{prefix}_summary.csv", summary)
    write_csv(root / f"{prefix}_by_fold.csv", by_fold)
    write_npz(root / f"{prefix}_scores.npz", **full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--probe-epochs", type=int, default=4)
    parser.add_argument("--probe-steps", type=int, default=16)
    args = parser.parse_args()
    if not (0 < args.probe_epochs <= args.epochs <= 20 and args.probe_steps > 0 and args.jobs > 0
            and len(set(args.methods)) == len(args.methods)):
        parser.error("Choose distinct methods and positive budgets, up to 20 epochs.")
    set_num_threads(args.jobs)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    eval_all(args, Inputs(args))

"""Nested comparison of word priors and state-duration rescoring for V12-D1."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from common import digest, fingerprint, inference_part, read_json, write_csv, write_json, write_npz
from r01_inputs import FOLDS, add_inputs
from r02_states import BANKS, read_states
from r03_inputs import next_group
from r04_data import partition, resolve
from r05 import metrics
from r05_inputs import PROTOCOLS, get, path_for, prepare_query
import r06_duration as duration
import v12
from word_v12 import fit_clusters


METHODS = ("D0", *duration.WORD_METHODS, *duration.STATE_METHODS, "D-selected", "S-selected")


def locate(args, resolved):
    options = [p for p in (args.output / "r05" / "runs").iterdir() if (p / "summary.csv").is_file()]
    if args.r05 is None and len(options) != 1:
        raise ValueError("Select a complete same-fold R05 run with --r05.")
    r05 = args.r05 or options[0]
    manifest = read_json(r05 / "manifest.json")
    root = args.output / "r05" / "inputs" / manifest["input_cache"]
    source = read_json(root / "manifest.json")
    if (manifest["folds"] != list(FOLDS) or source["features"] != resolved[3]
            or source["baseline"] != read_json(resolved[1] / "manifest.json")["run_id"]):
        raise ValueError("R05 and R06 must use the same frozen folds and feature cache.")
    return root, r05


def load_partition(resolved, score_root, fold, inner):
    record, frozen, model, _, params_hash = partition(resolved, fold, inner)
    fit, query = record["train"], record["validation"]
    if set(fit["speaker"]) & set(query["speaker"]) or set(query["copy_type"]) != {"orig"}:
        raise ValueError("Duration optimization speakers must be separate from evaluation speakers.")
    source = (resolved[7] if inner else resolved[5]) / f"fold{fold}"
    calibration = next_group(fold)
    score_path = path_for(score_root, (fold, calibration) if inner else (), calibration if inner else fold)
    prior = get(score_path)
    baseline = prior["batch_scores"].max(axis=1)
    if (not np.array_equal(prior["file_id"], query["file"]) or not np.array_equal(prior["speaker"], query["speaker"])
            or not np.array_equal(prior["truth"], query["word_id"])
            or not np.array_equal(prior["frames"], np.diff(query["features"].boundaries))
            or not np.allclose(baseline, frozen["scores"], atol=.04, rtol=0)
            or not np.array_equal(baseline.argmax(1), frozen["scores"].argmax(1))):
        raise ValueError("The R05 cache differs from the frozen V12 inputs and predictions.")
    return record, model, source, prior, {"hmm_parameters_sha256": params_hash,
                                          "r05_scores_sha256": digest(score_path),
                                          "train_alignment_sha256": digest(source / "train_frames.npz")}


def fit_duration(record, model, source):
    train = record["train"]
    banks = v12.banks(model)
    if model["common"].require_final_state:
        raise ValueError("Duration rescoring here uses the frozen marginal V12 end condition.")
    states, _ = read_states(source / "parameters.npz", source / "train_frames.npz", train, banks)
    word = duration.word_priors(train)
    runs = duration.train_runs(source / "train_frames.npz", train, states.offsets)
    hazard, description = duration.fit_hazards(states, runs, word["median"])
    return banks, states, word, hazard, description


def prepare(resolved, score_root, fold, inner, target):
    record, model, source, prior, provenance = load_partition(resolved, score_root, fold, inner)
    source_info = target / "duration_features.json"
    dest = target / "duration_features.npz"
    if source_info.is_file():
        report = read_json(source_info)
        if report["provenance"] != provenance or report["sha256"] != digest(dest):
            raise ValueError("Stale duration features do not match this fold's HMM or score cache.")
        with np.load(dest, allow_pickle=False) as cached:
            return dict(cached), report
    start = perf_counter()
    banks, states, word, hazard, description = fit_duration(record, model, source)
    fit_seconds = perf_counter() - start
    train, val = record["train"], record["validation"]
    clusters = fit_clusters(train, 2)
    blind = inference_part(val)
    lengths = prior["frames"]
    output = {k: prior[k] for k in ("file_id", "speaker", "truth", "frames")}
    word_terms = duration.word_correction(lengths, word)
    output.update(word_terms)
    latency, parity, censored_before_final = {}, {}, {}
    for mode in PROTOCOLS:
        query, _ = prepare_query(blind, model, clusters, mode, prior["arrival"])
        start = perf_counter()
        aligned, native = duration.alignment(query, banks, BANKS)
        base = prior[f"{mode}_scores"]
        parity[mode] = float(np.max(np.abs(native - base)))
        if not np.allclose(native, base, atol=.04, rtol=0) or not np.array_equal(
            base.max(1).argmax(1), native.max(1).argmax(1),
        ):
            raise ValueError(f"Duration scoring changed baseline predictions in {mode}.")
        score = duration.state_correction(lengths, aligned, states, hazard, word["median"])
        latency[mode] = 1000 * (perf_counter() - start) / len(query)
        output[f"{mode}_acoustic"] = base / lengths[:, None, None]
        output.update({f"{mode}_{key}": value for key, value in score.items()})
        row = np.arange(len(query))
        winner = base.max(1).argmax(1)
        winning_banks = base.argmax(1)[row, winner]
        active = np.count_nonzero(aligned[row, winning_banks, winner], axis=1)
        censored_before_final[mode] = int((active < np.diff(states.offsets)[winner]).sum())
    write_npz(dest, **output)
    report = {"fold": fold, "inner": inner, "provenance": provenance, "sha256": digest(dest),
              "train_speakers": sorted(set(train["speaker"])), "evaluation_speakers": sorted(set(val["speaker"])),
              "original_train_wavs": int((train["copy_type"] == "orig").sum()), "fit_duration_seconds": fit_seconds,
              "viterbi_forward_and_state_rescoring_ms_per_wav": latency, "max_native_score_error": parity,
              "winning_path_stopped_before_final": censored_before_final, **description}
    write_json(source_info, report)
    return output, report


def decision(block, mode, method, weight):
    base = block[f"{mode}_acoustic"]
    acoustic = base.max(axis=1)
    if weight == 0:
        return acoustic
    if method in duration.WORD_METHODS:
        return acoustic + weight * block[method]
    return (base + weight * block[f"{mode}_{method}"]).max(axis=1)


def select(block, mode):
    old = decision(block, mode, "D0", 0.).argmax(1) + 1 == block["truth"]
    trials = []
    for method in (*duration.WORD_METHODS, *duration.STATE_METHODS):
        for weight in duration.WEIGHTS:
            accuracy = decision(block, mode, method, weight).argmax(1) + 1 == block["truth"]
            trials.append({"method": method, "weight": weight, "correct": int(accuracy.sum()),
                           "fixed": int((accuracy & ~old).sum()), "broken": int((~accuracy & old).sum())})
    order = lambda row: (-row["correct"], row["broken"], row["weight"], row["method"])
    best = {method: min((r for r in trials if r["method"] == method), key=order) for method in METHODS[1:-2]}
    best["D-selected"] = min((best[k] for k in duration.WORD_METHODS), key=order)
    best["S-selected"] = min((best[k] for k in duration.STATE_METHODS), key=order)
    return {"baseline_correct": int(old.sum()), "selection": best, "trials": trials}


def evaluate_fold(args, resolved, score_root, fold, root):
    inner, _ = prepare(resolved, score_root, fold, True, root / "inner")
    chosen = {mode: select(inner, mode) for mode in PROTOCOLS}
    write_json(root / "selection.json", chosen)
    outer, _ = prepare(resolved, score_root, fold, False, root / "outer")
    out = {k: outer[k] for k in ("file_id", "truth", "speaker", "frames")}
    for mode, config in chosen.items():
        scores = {name: decision(outer, mode, item["method"], item["weight"])
                  for name, item in config["selection"].items()}
        scores["D0"] = decision(outer, mode, "D0", 0)
        out.update({f"{mode}_{name}": value for name, value in scores.items()})
        print(f"fold{fold} {mode} · " + " · ".join(
            f"{key} {(scores[key].argmax(1) + 1 == out['truth']).sum()}"
            for key in ("D0", "D-selected", "S-selected")), flush=True)
    write_npz(root / "scores.npz", **out)


def summarize(root, folds):
    blocks = []
    for fold in folds:
        with np.load(root / f"fold{fold}" / "scores.npz", allow_pickle=False) as archive:
            blocks.append(dict(archive))
    merged = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    summary, by_fold, by_speaker, predictions, gate = [], [], [], [], {}
    for mode in PROTOCOLS:
        base = merged[f"{mode}_D0"].argmax(1) + 1
        truth, speaker = merged["truth"], merged["speaker"]
        for name in METHODS:
            key = f"{mode}_{name}"
            scores = merged[key]
            row = metrics(scores, truth, base, speaker)
            summary.append({"protocol": mode, "method": name, **row})
            for group in sorted(set(speaker)):
                match = speaker == group
                by_speaker.append({"protocol": mode, "method": name, "speaker": str(group),
                                   **metrics(scores[match], truth[match], base[match], speaker[match])})
            for fold, block in zip(folds, blocks, strict=True):
                current = block[key]
                actual = metrics(current, block["truth"], block[f"{mode}_D0"].argmax(1) + 1, block["speaker"])
                by_fold.append({"protocol": mode, "method": name, "fold": fold, **actual})
                predictions.extend({"protocol": mode, "method": name, "fold": fold, "file_id": str(f),
                                    "speaker": str(s), "frames": int(d), "truth": int(y), "prediction": int(p)}
                                   for f, s, d, y, p in zip(block["file_id"], block["speaker"], block["frames"],
                                                           block["truth"], current.argmax(1) + 1, strict=True))
        delta = [row["net_gain"] for row in by_fold if row["protocol"] == mode and row["method"] == "S-selected"]
        gate[mode] = {"state_delta_by_fold": delta, "net": sum(delta), "wins": sum(x > 0 for x in delta),
                      "enable_hsmm": tuple(folds) == FOLDS and sum(delta) > 0 and sum(x > 0 for x in delta) >= 3}
    for name, rows in (("summary", summary), ("by_fold", by_fold), ("by_speaker", by_speaker), ("predictions", predictions)):
        write_csv(root / f"{name}.csv", rows)
    write_json(root / "gates.json", gate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--r05", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds):
        parser.error("Use distinct folds.")
    resolved = resolve(args, require_graph=False)
    score_root, r05 = locate(args, resolved)
    key = {"baseline": resolved[1].name, "features": resolved[3], "p06": digest(resolved[5] / "summary.json"),
           "inner": resolved[7].name, "r05": r05.name, "r05_score_cache": score_root.name, "folds": sorted(args.folds),
           "code": {p.name: digest(p) for p in map(Path, (__file__, duration.__file__))}}
    root = args.output / "r06" / "runs" / fingerprint(key)[:20]
    write_json(root / "manifest.json", key)
    print(f"R06 · {root}", flush=True)
    for fold in key["folds"]:
        evaluate_fold(args, resolved, score_root, fold, root / f"fold{fold}")
    summarize(root, key["folds"])
    print(f"R06 · results {root / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()

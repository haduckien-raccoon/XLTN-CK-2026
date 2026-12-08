"""Screen acoustic state sharing inside train, then evaluate on held-out speakers."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from joblib import load
from numba import set_num_threads
import numpy as np
from threadpoolctl import threadpool_limits

from common import digest, fingerprint, read_json, save_model, write_csv, write_json, write_npz
from r01_inputs import FOLDS, add_inputs, inner_record, outer_record
from r02_inputs import locations, read_inner_model
import r02_sharing as shared
import r02_states as acoustic
import v12
from word_audio import WORD_IDS

LABELS = np.asarray(WORD_IDS)
MODES = ("S0", *shared.FAMILIES, "Selection")


def rankings(score):
    return LABELS[np.argsort(-score, axis=1, kind="stable")]


def metrics(score, prior):
    rank = rankings(score)
    truth, speaker = prior["truth"], prior["speaker"]
    base = LABELS[prior["scores"].argmax(axis=1)] == truth
    hit = rank[:, 0] == truth
    n, correct = len(truth), int(hit.sum())
    fixed, broken = int((hit & ~base).sum()), int((~hit & base).sum())
    return {"n": n, "correct": correct, "accuracy": correct / n, "fixed": fixed, "broken": broken,
            "net_gain": fixed - broken,
            "top3": float((rank[:, :3] == truth[:, None]).any(axis=1).mean()),
            "top5": float((rank[:, :5] == truth[:, None]).any(axis=1).mean()),
            **{f"{s}_correct": int(hit[speaker == s].sum()) for s in ("I", "K")}}


def preference(row):
    return row["net_gain"], -row["broken"], -row["alpha"], row["fraction"], row["metric"] in ("D3", "D4")


def partition(record, model, cache, protocol):
    states, posterior = acoustic.read_states(cache / "parameters.npz", cache / "train_frames.npz",
                                           record["train"], v12.banks(model))
    prepared = shared.prepare_validation(model, record["validation"])
    distances = acoustic.state_distances(states)
    return states, posterior, prepared, distances


def predict(model, prepared, states):
    return shared.score(model, prepared, states.offsets, states.stay, states.advance)


def verify_baseline(states, prepared, prior):
    baseline = predict(shared.original(states), prepared, states)
    if not np.allclose(baseline, prior["scores"], rtol=0, atol=1e-7):
        raise ValueError("R02 left-to-right scoring disagrees with V12-D1.")


def write_distances(path, states, distances):
    write_npz(path, **distances, words=states.words, states=states.ordinals, occupancy=states.occupancy)


def shortlist(results, family):
    probe = family if family in ("S1", "S2") else None
    eligible = [row for row in results if (probe is None or row["family"] == probe)
                and (family != "S4" or row["method"] != "C5")]
    ranked = sorted(eligible, key=preference, reverse=True)
    first = ranked[0]
    others = [row for row in ranked if row["cluster"] != first["cluster"]]
    second = next((row for row in others if row["metric"] in ("D3", "D4")), others[0])
    return [row["cluster"] for row in (first, second)]


def guard_choice(best, baseline):
    return best if preference(best) > preference(baseline) else baseline


def inner_fold(fold, target, record, prior, model, cache, protocol):
    if (target / "selected.json").exists():
        return read_json(target / "selected.json")
    states, posterior, prepared, distances = partition(record, model, cache, protocol)
    verify_baseline(states, prepared, prior)
    write_distances(target / "state_distances.npz", states, distances)
    summaries, rows, specs, pools = [], [], {}, {}
    stats = shared.component_stats(states, posterior, record["train"], model, protocol)
    base = {"stage": "baseline", "family": "S0", "alpha": 0.0, "cluster": "none",
            "method": "none", "metric": "none", "fraction": 1.0, **metrics(prior["scores"], prior)}
    rows.append(base)
    scored = {(base["cluster"], base["family"], base["alpha"]): base}

    def trial(spec, family, alpha, stage):
        key = (spec.name, family, alpha)
        if key not in scored:
            changed = shared.apply(states, pools[spec.name], family, alpha, stats)
            scores = predict(changed, prepared, states)
            row = {"stage": stage, "family": family, "alpha": alpha, "cluster": spec.name,
                   **asdict(spec), **metrics(scores, prior)}
            rows.append(row)
            scored[key] = row
        return scored[key]

    probe = []
    for spec in acoustic.SCREEN:
        classes = acoustic.memberships(states, distances, spec)
        pools[spec.name] = shared.templates(states, classes)
        specs[spec.name] = spec
        summaries.append({"cluster": spec.name, **asdict(spec), **acoustic.clustering_summary(states, distances, classes)})
        for family in ("S1", "S2"):
            probe.append(trial(spec, family, .25, "probe"))
    selected = {"S0": base}
    for family in shared.FAMILIES:
        strengths = (1.0,) if family == "S4" else shared.ALPHAS
        candidates = [trial(specs[name], family, alpha, "strength")
                      for name in shortlist(probe, family) for alpha in strengths]
        selected[family] = max(candidates, key=preference)
    selected["Selection"] = guard_choice(max((selected[key] for key in shared.FAMILIES), key=preference), base)
    write_csv(target / "screen.csv", rows)
    write_csv(target / "clustering.csv", summaries)
    write_json(target / "selected.json", selected)
    chosen = selected["Selection"]
    print(f"inner fold{fold} · {len(rows) - 1} candidates · selected {chosen['family']} "
          f"{chosen['cluster']} α={chosen['alpha']} net={chosen['net_gain']:+d}", flush=True)
    return selected


def build_variant(states, classes, chosen, stats):
    if chosen["family"] == "S0":
        return shared.original(states)
    pool = shared.templates(states, classes[chosen["cluster"]])
    return shared.apply(states, pool, chosen["family"], chosen["alpha"], stats)


def score_and_store(target, mode, states, acoustic_model, model, validation, expected):
    scoring = shared.pack(acoustic_model, states, model)
    path = target / f"{mode}.joblib"
    save_model(path, scoring)
    bundle = load(path)
    begin = perf_counter()
    scores = shared.score_bundle(bundle, validation)
    duration = perf_counter() - begin
    if not np.allclose(scores, expected, rtol=0, atol=1e-7):
        raise ValueError(f"Compact checkpoint changed predictions for {mode}.")
    return scores, {"independent_params": shared.independent_parameters(bundle), "bytes": path.stat().st_size,
                    "score_ms_per_wav": 1000 * duration / len(validation["file"])}


def outer_fold(fold, target, record, prior, model, cache, protocol, selected, legacy_bytes):
    if (target / "summary.json").exists():
        with np.load(target / "scores.npz", allow_pickle=False) as data:
            return dict(data), read_json(target / "summary.json"), read_json(target / "clustering.json")
    states, posterior, prepared, distances = partition(record, model, cache, protocol)
    verify_baseline(states, prepared, prior)
    write_distances(target / "state_distances.npz", states, distances)
    stats = shared.component_stats(states, posterior, record["train"], model, protocol)
    classes = {spec.name: acoustic.memberships(states, distances, spec) for spec in acoustic.SCREEN}
    info = {}
    for spec in acoustic.SCREEN:
        matrix = classes[spec.name]
        info[spec.name] = {"assignments": {
            f"{word:02d}/{index:02d}": int(j)
            for word, index, j in zip(states.words, states.ordinals, matrix.argmax(axis=1), strict=True)},
            **acoustic.clustering_summary(states, distances, matrix)}
    rows, predictions = [], {}
    for mode in MODES:
        choice = selected[mode]
        changed = build_variant(states, classes, choice, stats)
        expected = predict(changed, prepared, states)
        result, efficiency = score_and_store(target, mode, states, changed, model, record["validation"], expected)
        row = {"fold": fold, "mode": mode, "family": choice["family"], "cluster": choice["cluster"],
               "alpha": choice["alpha"], **metrics(result, prior), **efficiency}
        rows.append(row)
        predictions[mode] = result
    write_npz(target / "scores.npz", **predictions)
    write_json(target / "clustering.json", info)
    report = {"rows": rows, "legacy_model_bytes": legacy_bytes}
    write_json(target / "summary.json", report)
    print(f"outer fold{fold} · " + " · ".join(f"{row['mode']}={row['correct']}/208" for row in rows), flush=True)
    return predictions, report, info


def comparison(predicted, truth, baseline, mode, labels):
    def errors(column):
        return Counter((int(t), int(p)) for t, p in zip(truth, column, strict=True) if t != p)

    before, after = errors(baseline), errors(predicted)
    pairs = sorted(before.keys() | after.keys())
    return [{"mode": mode, "true_id": a, "predicted_id": b, "true_label": labels[a],
             "predicted_label": labels[b], "before_wrong": before[a, b], "after_wrong": after[a, b],
             "delta": after[a, b] - before[a, b]} for a, b in pairs]


def aggregate(root, blocks, reports, cluster_folds, labels):
    prior = {name: np.concatenate([block[name] for block, _ in blocks])
             for name in ("scores", "truth", "speaker", "filenames")}
    rows = [row for report in reports for row in report["rows"]]
    totals, confusion, by_speaker, prediction_rows = [], [], [], []
    for i, wav in enumerate(prior["filenames"]):
        prediction_rows.append({"filename": str(wav), "speaker": str(prior["speaker"][i]),
                                "truth": int(prior["truth"][i])})
    for mode in MODES:
        scores = np.concatenate([scores[mode] for _, scores in blocks])
        sizes = [row["bytes"] for row in rows if row["mode"] == mode]
        params = [row["independent_params"] for row in rows if row["mode"] == mode]
        latency = [row["score_ms_per_wav"] for row in rows if row["mode"] == mode]
        totals.append({"mode": mode, **metrics(scores, prior), "mean_model_bytes": float(np.mean(sizes)),
                       "mean_independent_params": float(np.mean(params)), "mean_score_ms_per_wav": float(np.mean(latency))})
        pred, base = LABELS[scores.argmax(axis=1)], LABELS[prior["scores"].argmax(axis=1)]
        confusion.extend(comparison(pred, prior["truth"], base, mode, labels))
        for i, label in enumerate(pred):
            prediction_rows[i][mode] = int(label)
        for speaker in sorted(set(prior["speaker"])):
            keep = prior["speaker"] == speaker
            m = metrics(scores[keep], {name: value[keep] for name, value in prior.items()})
            by_speaker.append({"mode": mode, "speaker": str(speaker), **m})
    stability = []
    for spec in acoustic.SCREEN:
        assignments = {fold: info[spec.name]["assignments"] for fold, info in cluster_folds.items()}
        stability.extend({"cluster": spec.name, **row} for row in acoustic.stability(assignments))
    write_csv(root / "summary.csv", totals)
    write_csv(root / "by_fold.csv", rows)
    write_csv(root / "by_speaker.csv", by_speaker)
    write_csv(root / "predictions.csv", prediction_rows)
    write_csv(root / "confusion_pairs.csv", confusion)
    write_csv(root / "cluster_stability.csv", stability,
              ("cluster", "fold_a", "fold_b", "states_in_common", "adjusted_rand", "coassignment_jaccard"))
    write_csv(root / "outer_clustering.csv", [
        {"fold": fold, "cluster": name, **{k: v for k, v in item.items() if k != "assignments"}}
        for fold, info in cluster_folds.items() for name, item in info.items()
    ])
    return totals, rows


def run(args):
    protocol, baseline, paths, feature_id, calibration, p06, sources, cache = locations(args)
    provenance = {"inner_model_cache": cache.name, "outer_p06": sources,
                  "code": {p.name: digest(p) for p in map(Path, (__file__, acoustic.__file__, shared.__file__))}}
    key = fingerprint(provenance)
    root = args.output.resolve() / "r02" / "runs" / key[:20]
    write_json(root / "manifest.json", provenance)
    print(f"R02 · {root}", flush=True)
    set_num_threads(args.jobs)
    if args.stage == "screen":
        for fold in sorted(args.folds):
            record, prior, memo = inner_record(calibration, fold)
            source = cache / f"fold{fold}"
            model = read_inner_model(source, memo)
            inner_fold(fold, root / "inner" / f"fold{fold}", record, prior, model, source, protocol)
        return
    blocks, reports, clusters = [], [], {}
    output = root / ("folds-" + "-".join(map(str, sorted(args.folds))))
    for fold in sorted(args.folds):
        record, prior, source = outer_record(paths[fold - 1], fold, feature_id, baseline)
        target = output / f"fold{fold}"
        original_path = baseline / f"fold{fold}" / "model.joblib"
        p06_entry = sources["folds"][fold - 1]
        if p06_entry["scores_sha256"] != source or p06_entry["model_sha256"] != digest(original_path):
            raise ValueError("Outer scores or parameters do not match P06 provenance.")
        chosen = read_json(root / "inner" / f"fold{fold}" / "selected.json")
        predictions, report, info = outer_fold(fold, target, record, prior, load(original_path), p06 / f"fold{fold}",
                                                protocol, chosen, original_path.stat().st_size)
        blocks.append((prior, predictions))
        reports.append(report)
        clusters[fold] = info
    totals, rows = aggregate(output, blocks, reports, clusters, record["labels"])
    chosen = next(row for row in totals if row["mode"] == "Selection")
    positives = sum(row["net_gain"] > 0 for row in rows if row["mode"] == "Selection")
    qualify = len(args.folds) == len(FOLDS) and chosen["net_gain"] > 0 and positives >= 3
    write_json(output / "summary.json", {"methods": totals, "confusion_qualifies": qualify,
                                          "positive_folds": positives,
                                          "legacy_model_bytes": [report["legacy_model_bytes"] for report in reports]})
    print(f"outer · selection gain {chosen['net_gain']:+d}, positive folds {positives}, "
          f"confusion-aware qualifying = {qualify}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "outer"))
    add_inputs(parser)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.folds)) != len(args.folds):
        parser.error("Use positive jobs and distinct folds.")
    with threadpool_limits(limits=args.jobs):
        run(args)

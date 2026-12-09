"""Evaluate standalone DTW prototypes and nested HMM–DTW fusion."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from joblib import load
import numpy as np
from sklearn.metrics import f1_score

from common import digest, fingerprint, write_csv, write_json
from r01_inputs import ALPHAS, FOLDS, GATE_QUANTILES, add_inputs, inner_record, inputs, outer_record
from r01_prototypes import (
    DISTANCE_METHODS, NEIGHBOR_COUNTS, distance_metric, distances_to, soft_value, warm_up,
)
from r01_scores import load_distances, score_root, sources_inner, sources_outer
from word_audio import WORD_IDS

WORD_ARRAY = np.asarray(WORD_IDS)
STRATEGIES = {"C1": (52, False), "C2-Top3": (3, False), "C2-Top5": (5, False),
              "C3-Top3": (3, True), "C3-Top5": (5, True)}


@dataclass(frozen=True)
class Setting:
    method: str
    alpha: float
    top: int
    gate_quantile: float | None = None
    gate_margin: float | None = None


def top_order(scores, top):
    return np.argsort(-scores, axis=1, kind="stable")[:, :top]


def margins(scores, frames):
    order = top_order(scores, 2)
    leaders = np.take_along_axis(scores, order, axis=1)
    return (leaders[:, 0] - leaders[:, 1]) / frames


def normalize_rows(values):
    scale = values.std(axis=1, keepdims=True)
    return (values - values.mean(axis=1, keepdims=True)) / np.where(scale > 1e-12, scale, 1)


def fuse(hmm, dtw, alpha):
    return (alpha * normalize_rows(hmm) - (1 - alpha) * normalize_rows(dtw)).argmax(axis=1)


def predict(setting, scores, frames, distances):
    order = top_order(scores, setting.top)
    base = WORD_ARRAY[order[:, 0]]
    active = np.full(len(scores), setting.alpha != 1.0)
    if setting.gate_margin is not None:
        active &= margins(scores, frames) <= setting.gate_margin
    if active.any():
        candidates = order[active]
        hmm = np.take_along_axis(scores[active], candidates, axis=1)
        dtw = np.take_along_axis(distances[setting.method][active], candidates, axis=1).astype(float)
        best = fuse(hmm, dtw, setting.alpha)
        base[active] = WORD_ARRAY[candidates[np.arange(len(best)), best]]
    return base, active


def changes(predicted, truth, base):
    correct, baseline = predicted == truth, base == truth
    fixed = int((correct & ~baseline).sum())
    broken = int((~correct & baseline).sum())
    return int(correct.sum()), fixed, broken


def summary(predicted, truth, base, speaker, active=None):
    correct, fixed, broken = changes(predicted, truth, base)
    rows = {"n": len(truth), "correct": correct, "accuracy": correct / len(truth),
            "macro_f1": float(f1_score(truth, predicted, labels=WORD_IDS, average="macro", zero_division=0)),
            "fixed": fixed, "broken": broken, "net_gain": fixed - broken,
            "changed": int((predicted != base).sum()), "intervened": int(active.sum()) if active is not None else None}
    for who in ("I", "K"):
        mask = speaker == who
        n = int(mask.sum())
        hits, plus, minus = changes(predicted[mask], truth[mask], base[mask])
        rows.update({f"{who}_n": n, f"{who}_correct": hits, f"{who}_accuracy": hits / n if n else None,
                     f"{who}_fixed": plus, f"{who}_broken": minus})
    return rows


def select(setting_name, hmm, dist):
    top, gated = STRATEGIES[setting_name]
    scores, frames, truth = (hmm[key] for key in ("scores", "frames", "truth"))
    baseline = WORD_ARRAY[scores.argmax(axis=1)]
    calibration_margins = margins(scores, frames)
    settings = [Setting("A0", 1.0, top)] if gated else []
    gates = [(q, float(np.quantile(calibration_margins, q))) for q in GATE_QUANTILES] if gated else [(None, None)]
    settings.extend(Setting(method, alpha, top, quantile, threshold)
                    for method in DISTANCE_METHODS for alpha in ALPHAS for quantile, threshold in gates)
    rows, choice, best_key = [], settings[0], None
    for setting in settings:
        predictions, active = predict(setting, scores, frames, dist)
        correct, fixed, broken = changes(predictions, truth, baseline)
        count = int(active.sum())
        rows.append({**asdict(setting), "correct": correct, "fixed": fixed, "broken": broken,
                     "net_gain": fixed - broken, "intervened": count})
        key = (fixed - broken, -broken, -count, setting.alpha)
        if best_key is None or key > best_key:
            best_key, choice = key, setting
    return choice, rows


def standalone(distance_scores, inner_scores, inner_truth):
    output = {name: WORD_ARRAY[distance_scores[name].argmin(axis=1)] for name in DISTANCE_METHODS}
    for k in NEIGHBOR_COUNTS:
        output[f"A2-K{k}"] = distance_scores[f"A2-K{k}"]
    k = max(NEIGHBOR_COUNTS, key=lambda k: int((inner_scores[f"A2-K{k}"] == inner_truth).sum()))
    output["A2"] = output[f"A2-K{k}"]
    return output, k


def measure(method, setting, hmm, features, model, expected):
    scores, frames = hmm["scores"], hmm["frames"]
    n = len(scores)
    predicted = np.empty(n, dtype=np.int16)
    if setting is not None and setting.alpha == 1.0:
        return np.zeros(n)
    name = setting.method if setting is not None else ("A1" if method.startswith("A2") else method)
    metric = distance_metric(name)
    groups = model["methods"][name]
    proto_self = [[soft_value(p.sequence, p.sequence) for p in group] for group in groups] if metric == 2 else [
        [0.0] * len(group) for group in groups
    ]
    first = model["scaler"].transform(features[0])
    warm_up(first)
    distances_to(first, groups[0][0].sequence, metric, 0.0, proto_self[0][0])
    latencies = np.empty(n)
    for i, sequence in enumerate(features):
        start = perf_counter()
        order = np.argsort(-scores[i], kind="stable")[:setting.top] if setting else np.arange(len(WORD_IDS))
        active = setting is None or setting.gate_margin is None or (
            (scores[i, order[0]] - scores[i, order[1]]) / frames[i] <= setting.gate_margin
        )
        if active:
            query = model["scaler"].transform(sequence)
            qself = soft_value(query, query) if metric == 2 else 0.0
            values = [
                np.array([distances_to(query, p.sequence, metric, qself, c)
                          for p, c in zip(groups[j], proto_self[j], strict=True)], dtype=np.float32)
                for j in order
            ]
            if method.startswith("A2"):
                k = int(method.split("K")[-1])
                raw_distances = np.concatenate(values)
                labels = np.repeat(order, [len(row) for row in values])
                shortlist = np.argsort(raw_distances, kind="stable")[:k]
                vote_counts = np.bincount(labels[shortlist], minlength=len(WORD_IDS))
                vote_sum = np.bincount(labels[shortlist], weights=raw_distances[shortlist], minlength=len(WORD_IDS))
                label = WORD_ARRAY[np.lexsort((vote_sum, -vote_counts))[0]]
            else:
                dtw = np.asarray([row.min() for row in values])
                selected = fuse(scores[i, order][None, :], dtw[None, :].astype(float),
                                setting.alpha)[0] if setting else dtw.argmin()
                label = WORD_ARRAY[order[selected]]
        else:
            label = WORD_ARRAY[order[0]]
        latencies[i] = (perf_counter() - start) * 1000
        predicted[i] = label
    if not np.array_equal(predicted, expected):
        raise ValueError(f"Focused inference and cached outputs disagree for {method}.")
    return latencies


def bench_fold(hmm, record, model, predictions, choices):
    part = record["validation"]
    features = [part["features"][i] for i in range(len(part["file"]))]
    times = {"A0": np.zeros(len(features))}
    for method, prediction in predictions.items():
        if method not in ("A0", "A2"):
            times[method] = measure(method, choices.get(method), hmm, features, model, prediction)
    times["A2"] = times[f"A2-K{choices['A2']}"]
    return times


def collect(args):
    protocol, baseline, paths, feature_id, calibration = inputs(args)
    scores = score_root(args.output.resolve(), baseline, feature_id, calibration)
    setup = {"score_cache": scores.name, "folds": sorted(args.folds), "alphas": ALPHAS, "gate_quantiles": GATE_QUANTILES,
             "strategies": STRATEGIES, "source": digest(Path(__file__)), "benchmark": not args.skip_benchmark}
    out = args.output.resolve() / "r01" / "runs" / fingerprint(setup)[:20]
    write_json(out / "manifest.json", setup)
    selected, tuning, audit, rows, result = [], [], [], [], []
    for fold in sorted(args.folds):
        record, hmm, hmm_digest = outer_record(paths[fold - 1], fold, feature_id, baseline)
        _, inner, inner_memo = inner_record(calibration, fold)
        folder = scores / f"fold{fold}"
        outside = load_distances(folder / "outer", sources_outer(hmm_digest, feature_id, record))
        inside = load_distances(folder / "inner", sources_inner(inner_memo))
        if not (np.array_equal(outside["filenames"], hmm["filenames"])
                and np.array_equal(inside["filenames"], inner["filenames"])):
            raise ValueError("DTW and HMM scores refer to different observations.")
        base = WORD_ARRAY[hmm["scores"].argmax(axis=1)]
        predictions, k = standalone(outside, inside, inner["truth"])
        predictions = {"A0": base, **predictions}
        settings, active = {"A2": k}, {}
        selected.append({"fold": fold, "strategy": "A2", **asdict(Setting(f"A2-K{k}", 0.0, 52))})
        for name in STRATEGIES:
            choice, grid = select(name, inner, inside)
            tuning.extend({"fold": fold, "strategy": name, **row} for row in grid)
            selected.append({"fold": fold, "strategy": name, **asdict(choice)})
            predictions[name], active[name] = predict(choice, hmm["scores"], hmm["frames"], outside)
            settings[name] = choice
        latencies = (bench_fold(hmm, record, load(folder / "outer" / "model.joblib"), predictions, settings)
                     if not args.skip_benchmark else {})
        for method, prediction in predictions.items():
            totals = summary(prediction, hmm["truth"], base, hmm["speaker"], active.get(method))
            elapsed = latencies.get(method)
            rows.append({"fold": fold, "method": method, **totals,
                         "additional_ms_per_wav": float(elapsed.mean()) if elapsed is not None else None})
        confidence = margins(hmm["scores"], hmm["frames"])
        for i, filename in enumerate(hmm["filenames"]):
            audit.append({"fold": fold, "filename": filename, "speaker": hmm["speaker"][i],
                          "truth": int(hmm["truth"][i]), "hmm_margin_per_frame": float(confidence[i]),
                          **{method: int(pred[i]) for method, pred in predictions.items()},
                          **{f"{method}_active": bool(mask[i]) for method, mask in active.items()},
                          **{f"{method}_ms": float(times[i]) for method, times in latencies.items()}})
        result.append((hmm, predictions, active, latencies))
        print(f"fold{fold} · A0 {int((base == hmm['truth']).sum())}/208 · calibrated "
              + ", ".join(f"{method}={setting.method}" for method, setting in settings.items() if method != "A2"),
              flush=True)
    aggregate = []
    truth = np.concatenate([hmm["truth"] for hmm, *_ in result])
    speaker = np.concatenate([hmm["speaker"] for hmm, *_ in result])
    base = np.concatenate([pred["A0"] for _, pred, *_ in result])
    for method in result[0][1]:
        prediction = np.concatenate([pred[method] for _, pred, *_ in result])
        mask = np.concatenate([active[method] for _, _, active, _ in result]) if method in STRATEGIES else None
        timing = np.concatenate([lat[method] for _, _, _, lat in result]) if not args.skip_benchmark else None
        aggregate.append({"method": method, **summary(prediction, truth, base, speaker, mask),
                          "additional_ms_per_wav": float(timing.mean()) if timing is not None else None,
                          "p95_additional_ms": float(np.percentile(timing, 95)) if timing is not None else None})
    oracle = {f"top{k}_oracle": int(sum((top_order(hmm["scores"], k) + 1 == hmm["truth"][:, None]).any(axis=1).sum()
                                        for hmm, *_ in result)) for k in (3, 5)}
    write_csv(out / "summary.csv", aggregate)
    write_csv(out / "by_fold.csv", rows)
    write_csv(out / "predictions.csv", audit)
    write_csv(out / "selected.csv", selected)
    write_csv(out / "calibration_grid.csv", tuning)
    write_json(out / "summary.json", {"n": len(truth), **oracle, "methods": aggregate})
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.folds)) != len(args.folds):
        parser.error("Use positive jobs and distinct folds.")
    collect(args)

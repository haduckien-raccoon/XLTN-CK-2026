"""Measure gated R03 on demand, including HMM traces and DTW feature work."""

import argparse
from pathlib import Path
from time import perf_counter

from joblib import load
import numpy as np
from threadpoolctl import threadpool_limits

from common import inference_part, read_json, write_csv
from feature_analysis import dtw
from r01_inputs import FOLDS, add_inputs, outer_record
from r01_scores import score_root
from r03 import MODES, Rule, decision
from r03_features import acoustics, align_summary, basic_features, feature_path, feature_root, load_features, obtain_medoids
from r03_inputs import setup
import r03_experts as local
import v12


def local_query(acoustical, bundle, cached, i, feature, raw, medoids, val_reference):
    order, margin, confidence = val_reference
    baseline = int(order[0,0])+1
    rule = Rule(**bundle["decision"])
    if rule.threshold is not None and confidence[0] > rule.threshold:
        return baseline
    model = bundle["expert_model"]
    choices = order[0]
    allowed = np.zeros(len(choices), dtype=bool)
    for expert in model["experts"]:
        if choices[0] in expert.group.words:
            hit = np.isin(choices, expert.group.words)
            if hit.sum() > 1:
                allowed |= hit
    if not allowed.any():
        return baseline
    keywords = model["features"]
    data = {}
    if "F1" in keywords:
        data["F1"] = basic_features(cached["scores"][i:i+1], cached["frames"][i:i+1])
    trace = set(keywords) & {"F2", "F3", "F4"}
    for key, width in (("F2",6),("F3",8),("F4",14)):
        if key in trace:
            data[key] = np.zeros((1,52,width))
    if "F5" in keywords:
        data["F5"] = np.zeros((1,52,1), dtype=np.float32)
        norm = medoids["scaler"].transform(raw)
    if "F6" in keywords:
        data["F6"] = acoustics(raw)[None]
    for word in choices[allowed]:
        if trace:
            hmm = acoustical[int(cached["winner"][i,word])][int(word)+1]
            with np.errstate(divide="ignore"):
                stay = np.log(hmm.transmat_.diagonal())
                advance = np.log(np.r_[hmm.transmat_.diagonal(1),0.0])
            vals = align_summary(hmm._compute_log_likelihood(feature), stay, advance)
            for key, value in zip(("F2","F3","F4"), vals, strict=True):
                if key in trace:
                    data[key][0,word] = value
        if "F5" in keywords:
            data["F5"][0,word,0] = dtw(norm, medoids["sequences"][word])
    evidence = local.evidence(model, data, order)
    result, _, _ = decision(rule, (order, margin, confidence), evidence, bundle["hmm_scale"])
    return int(result[0])


def run(args):
    _, baseline, paths, feature_id, calibration, _, hmm_root = setup(args)
    dtw_root = score_root(args.output.resolve(), baseline, feature_id, calibration)
    features = feature_root(args, baseline, hmm_root, dtw_root)
    root = args.run.resolve()
    manifest = read_json(root / "manifest.json")
    if manifest["features"] != features.name or manifest["folds"] != list(FOLDS):
        raise ValueError("Benchmark expects a complete R03 run for this feature cache.")
    per_fold, values = [], {mode: [] for mode in MODES}
    for fold in FOLDS:
        target = root / f"fold{fold}"
        record, _, _ = outer_record(paths[fold-1], fold, feature_id, baseline)
        part = record["validation"]
        model_file = baseline / f"fold{fold}" / "model.joblib"
        model = load(model_file)
        acoustic = list(v12.banks(model).values())
        cached = load_features(feature_path(features, (), fold))
        normalized = [model["common"].scaler.transform(x) for x in v12.input_features(model, inference_part(part))]
        medoids = obtain_medoids(None, dtw_root, record["train"], (), fold, "")
        with np.load(target / "predictions.npz", allow_pickle=False) as direct:
            saved = dict(direct)
        for mode in MODES:
            bundle = load(target / f"{mode}.joblib")
            latency, result = [], []
            raw = part["features"]
            # Warm the tracing path even when the first WAV falls outside the gate.
            example = acoustic[0][1]
            with np.errstate(divide="ignore"):
                align_summary(example._compute_log_likelihood(normalized[0]), np.log(example.transmat_.diagonal()),
                              np.log(np.r_[example.transmat_.diagonal(1),0.]))
            dtw(medoids["scaler"].transform(raw[0]), medoids["sequences"][0])
            for i, x in enumerate(normalized):
                start = perf_counter()
                reference = local.reference({"scores": cached["scores"][i:i+1], "frames": cached["frames"][i:i+1]})
                label = local_query(acoustic, bundle, cached, i, x, raw[i], medoids, reference)
                latency.append(1000*(perf_counter()-start))
                result.append(label)
            if not np.array_equal(result, saved[mode]):
                raise ValueError(f"Fold {fold} {mode} focused predictions disagree with the cached experiment.")
            values[mode].extend(latency)
            per_fold.append({"fold": fold, "mode": mode, "mean_extra_ms": float(np.mean(latency)),
                             "p95_extra_ms": float(np.percentile(latency,95))})
        print(f"R03 focused inference · fold{fold} verified", flush=True)
    write_csv(root / "inference_by_fold.csv", per_fold)
    write_csv(root / "inference.csv", [{"mode": name, "mean_extra_ms": float(np.mean(times)),
                                       "p95_extra_ms": float(np.percentile(times,95)), "n": len(times)}
                                      for name, times in values.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)

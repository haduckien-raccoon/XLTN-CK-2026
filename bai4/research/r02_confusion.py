"""Run R02.4 only when the unconstrained nested policy passes its prespecified gate."""

import argparse
from pathlib import Path

from joblib import load
from numba import set_num_threads
import numpy as np
from threadpoolctl import threadpool_limits

from common import digest, read_json, write_csv, write_json, write_npz
from r01_inputs import FOLDS, add_inputs, inner_record, outer_record
from r02_inputs import locations, read_inner_model
from r02 import comparison, metrics, partition, predict, preference, rankings, score_and_store
import r02_sharing as shared
import r02_states as acoustic

STRATEGIES = ("constrained", "selective")


def sharing_groups(states, membership, graph, strategy):
    candidates = acoustic.confusion_memberships(states, membership, graph, strategy)
    if strategy == "constrained":
        return candidates
    # Every pair of different words in a selective pool must be linked by an inner edge.
    groups = []
    for column in candidates.T:
        local = []
        for i in np.flatnonzero(column):
            word = states.words[i]
            block = next((b for b in local if np.all((word == states.words[b]) | graph[word, states.words[b]])),
                         None)
            if block is None:
                local.append([i])
            else:
                block.append(i)
        for block in local:
            groups.extend([block] if len(np.unique(states.words[block])) > 1 else [[i] for i in block])
    result = np.zeros((len(states.words), len(groups)))
    for j, block in enumerate(groups):
        result[block, j] = 1
    return result


def run(args):
    root = args.run.resolve()
    outer_root = root / "folds-1-2-3-4-5"
    evaluation = read_json(outer_root / "summary.json")
    output = root / "confusion-aware"
    if not evaluation["confusion_qualifies"]:
        write_json(output / "status.json", {"status": "skipped", "required_positive_folds": 3,
                                            "observed_positive_folds": evaluation["positive_folds"],
                                            "gate": "positive pooled Selection gain and at least three positive outer folds"})
        print("R02.4 · skipped by the prespecified gate", flush=True)
        return
    protocol, baseline, paths, feature_id, calibration, p06, _, inner_models = locations(args)
    if read_json(root / "manifest.json")["inner_model_cache"] != inner_models.name:
        raise ValueError("R02 results and calibration models do not refer to the same experiment.")
    blocks, rows, tuning, pairs = [], [], [], []
    for fold in FOLDS:
        train, prior, memo = inner_record(calibration, fold)
        cache = inner_models / f"fold{fold}"
        model = read_inner_model(cache, memo)
        chosen = read_json(root / "inner" / f"fold{fold}" / "selected.json")
        choice = chosen["Selection"] if chosen["Selection"]["family"] != "S0" else chosen["S1"]
        spec = next(spec for spec in acoustic.SCREEN if spec.name == choice["cluster"])
        graph = acoustic.confusion_edges(prior)
        states, posterior, data, distances = partition(train, model, cache, protocol)
        stats = shared.component_stats(states, posterior, train["train"], model, protocol) if choice["family"] == "S5" else None
        membership = acoustic.memberships(states, distances, spec)
        picked = {}
        for strategy in STRATEGIES:
            family = choice["family"] if strategy == "constrained" else "S1"
            strength = (1.0,) if family == "S4" else shared.ALPHAS
            matrix = sharing_groups(states, membership, graph, strategy)
            template = shared.templates(states, matrix)
            candidates = []
            for alpha in strength:
                changed = shared.apply(states, template, family, alpha, stats)
                scores = predict(changed, data, states)
                candidates.append({"strategy": strategy, "fold": fold, "family": family,
                                   "cluster": spec.name, "metric": spec.metric, "fraction": spec.fraction,
                                   "alpha": alpha, **metrics(scores, prior)})
            tuning.extend(candidates)
            picked[strategy] = max(candidates, key=preference)
        fold_path = output / f"fold{fold}"
        write_json(fold_path / "selected.json", picked)
        write_npz(fold_path / "inner_confusion_graph.npz", graph=graph, inner_files=prior["filenames"])

        # Outer labels and predictions enter only after the gate, graph and strengths are chosen.
        outer, ref, source_hash = outer_record(paths[fold - 1], fold, feature_id, baseline)
        model_path = baseline / f"fold{fold}" / "model.joblib"
        entry = read_json(p06 / "summary.json")["folds"][fold - 1]
        if source_hash != entry["scores_sha256"] or digest(model_path) != entry["model_sha256"]:
            raise ValueError("P06 provenance failed for R02.4.")
        model = load(model_path)
        states, posterior, data, distances = partition(outer, model, p06 / f"fold{fold}", protocol)
        stats = shared.component_stats(states, posterior, outer["train"], model, protocol) if choice["family"] == "S5" else None
        membership = acoustic.memberships(states, distances, spec)
        with np.load(outer_root / f"fold{fold}" / "scores.npz", allow_pickle=False) as previous:
            variants = {"unconstrained": previous["Selection"]}
        for strategy, best in picked.items():
            matrix = sharing_groups(states, membership, graph, strategy)
            changed = shared.apply(states, shared.templates(states, matrix), best["family"], best["alpha"], stats)
            expected = predict(changed, data, states)
            scores, efficiency = score_and_store(fold_path, strategy, states, changed, model, outer["validation"], expected)
            variants[strategy] = scores
            rows.append({"fold": fold, "mode": strategy, **metrics(scores, ref), **efficiency})
        blocks.append((ref, variants))
        write_npz(fold_path / "scores.npz", **variants)
        print(f"R02.4 · outer fold{fold} scored", flush=True)
    ref = {name: np.concatenate([data[name] for data, _ in blocks]) for name in ("scores", "truth", "speaker")}
    summary = []
    for name in ("unconstrained", *STRATEGIES):
        score = np.concatenate([variants[name] for _, variants in blocks])
        timing = [row for row in rows if row["mode"] == name]
        measures = {} if not timing else {
            f"mean_{key}": float(np.mean([row[key] for row in timing]))
            for key in ("independent_params", "bytes", "score_ms_per_wav")
        }
        summary.append({"mode": name, **metrics(score, ref),
                        **dict.fromkeys(("mean_independent_params", "mean_bytes", "mean_score_ms_per_wav")),
                        **measures})
        pairs.extend(comparison(rankings(score)[:, 0], ref["truth"], rankings(ref["scores"])[:, 0], name, outer["labels"]))
    write_csv(output / "summary.csv", summary)
    write_csv(output / "by_fold.csv", rows)
    write_csv(output / "inner_screen.csv", tuning)
    write_csv(output / "confusion_pairs.csv", pairs)
    write_json(output / "status.json", {"status": "completed", "methods": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use positive jobs.")
    set_num_threads(args.jobs)
    with threadpool_limits(limits=args.jobs):
        run(args)

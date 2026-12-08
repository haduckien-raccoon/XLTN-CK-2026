"""Fit strict nested local experts, choose decision rules, and score outer folds."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, sleep

from joblib import load
import numpy as np
from threadpoolctl import threadpool_limits

from common import digest, fingerprint, read_json, save_model, versions, write_csv, write_json, write_npz
from r01_inputs import FOLDS, add_inputs, outer_record
from r01_scores import score_root
from r03_features import FEATURES, feature_path, feature_root, load_features
from r03_inputs import next_group, setup
import r03_experts as local

MODES = ("D1", "D2", "D3", "D4")
ABLATIONS = {
    "D4-F1": ("F1",),
    "D4-F134": ("F1", "F3", "F4"),
    "D4-noF3": tuple(name for name in FEATURES if name != "F3"),
    "D4-noF4": tuple(name for name in FEATURES if name != "F4"),
}
FUSION = (.35, .50, .65, .80, .90)
GATES = (.10, .20, .35, .50)
EVIDENCE = (.25, .50, 1.0)


@dataclass(frozen=True)
class Rule:
    mode: str
    alpha: float
    quantile: float | None
    threshold: float | None
    minimum: float


def merge(blocks):
    return {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}


def training_data(root, fold):
    calibration = next_group(fold)
    others = [g for g in FOLDS if g not in (fold, calibration)]
    strict = merge([load_features(feature_path(root, (fold, calibration, g), g)) for g in others])
    validation = load_features(feature_path(root, (fold, calibration), calibration))
    final = merge([load_features(feature_path(root, (fold,g), g)) for g in FOLDS if g != fold])
    outer = load_features(feature_path(root, (), fold))
    sets = [set(table["speaker"]) for table in (strict, validation, final, outer)]
    training, tuning, refit, held = sets
    if (len(training) != 12 or len(tuning) != 4 or len(refit) != 16 or len(held) != 4
            or training & tuning or refit & held or training | tuning != refit
            or any(len(table["file_id"]) != len(set(table["file_id"])) for table in (strict, validation, final, outer))):
        raise ValueError("Speaker isolation or WAV uniqueness fails for the R03 stack.")
    return strict, validation, final, outer


def graph_groups(train, graph_mode, minimum, graph_data=None):
    graph, counts, weights = graph_data if graph_data else local.build_graph(train)
    reduced = graph.edge_subgraph([(a, b) for a,b,attr in graph.edges(data=True) if attr["count"] >= minimum])
    return local.communities(reduced, graph_mode), counts, weights


def scale(train):
    return max(float(np.median(local.reference(train)[2])), .1)


def decision(rule, reference, evidence, hmm_scale):
    order, hmm, confidence = reference
    eligible = np.isfinite(evidence)
    eligible[:,0] = False
    if rule.threshold is not None:
        eligible &= confidence[:,None] <= rule.threshold
    if rule.minimum:
        eligible &= evidence >= rule.minimum
    value = np.tanh(evidence)
    if rule.alpha:
        value = rule.alpha * np.tanh(hmm / hmm_scale) + (1 - rule.alpha) * value
    value[~eligible] = -np.inf
    selected = value.argmax(axis=1)
    best = value[np.arange(len(value)), selected]
    chosen = np.where(best > 0, selected, 0)
    return order[np.arange(len(order)), chosen] + 1, np.isfinite(evidence[:,1:]).any(axis=1), eligible.any(axis=1)


def counts(predicted, truth, base, speaker):
    hit, was = predicted == truth, base == truth
    n = len(truth)
    correct, fixed, broken = int(hit.sum()), int((hit & ~was).sum()), int((~hit & was).sum())
    return {"n": n, "correct": correct, "accuracy": correct/n if n else None, "fixed": fixed, "broken": broken,
            "net_gain": fixed-broken, "i_correct": int(hit[speaker=="I"].sum()),
            "k_correct": int(hit[speaker=="K"].sum()), "changes": int((predicted!=base).sum()),
            "fixed_share_of_base_errors": fixed / int((~was).sum()) if (~was).any() else None}


def rules(mode, confidence):
    if mode == "D1":
        return [Rule(mode, 0., None, None, 0.)]
    if mode == "D2":
        return [Rule(mode, a, None, None, 0.) for a in FUSION]
    return [Rule(mode, a, q, float(np.quantile(confidence,q)), m)
            for a in FUSION for q in GATES for m in (EVIDENCE if mode == "D4" else (0.,))]


def quality(row):
    return (row["net_gain"], -row["broken"], -row["changes"], -row["n_experts"],
            -int(row["expert"][1:]), -int(row["graph"][1:]), row["alpha"], row["minimum"])


def evaluate_rules(data, combo, kinds, tuning, reference, score_scale):
    evidence = local.evidence(combo["model"], data, reference[0])
    base = reference[0][:,0]+1
    rows = []
    for mode in kinds:
        for rule in rules(mode, reference[2]):
            prediction, routed, active = decision(rule, reference, evidence, score_scale)
            row = {"graph": combo["graph"], "edge_minimum": combo["edge_minimum"], "expert": combo["expert"],
                   "features": "+".join(combo["model"]["features"]), "n_experts": len(combo["model"]["experts"]),
                   **asdict(rule), **counts(prediction, data["truth"], base, data["speaker"]),
                   "routed": int(routed.sum()), "eligible": int(active.sum())}
            tuning.append(row)
            rows.append(row)
    return rows


def inner_screen(path, fold, strict, calibration):
    target = path / "selected.json"
    if target.exists():
        return read_json(target)
    print(f"fold{fold} · calibrating G1–G5, E1–E6, D1–D4", flush=True)
    reference = local.reference(calibration)
    score_scale = scale(strict)
    tuning, candidates = [], []
    grid = [(g, 1, e) for g in local.GRAPHS for e in local.EXPERTS]
    grid += [(g, 2, e) for g in ("G1","G2") for e in ("E1","E2")]
    graph_data = local.build_graph(strict)
    cached_groups = {}
    for graph, minimum, expert in grid:
        key = graph, minimum
        if key not in cached_groups:
            cached_groups[key], _, _ = graph_groups(strict, graph, minimum, graph_data)
        groups = cached_groups[key]
        model = local.fit(strict, groups, expert, FEATURES)
        combo = {"graph": graph, "edge_minimum": minimum, "expert": expert, "model": model}
        candidates.extend(evaluate_rules(calibration, combo, MODES, tuning, reference, score_scale))
    chosen = {mode: max((row for row in candidates if row["mode"] == mode), key=quality) for mode in MODES}
    picked = chosen["D4"]
    groups = cached_groups[picked["graph"],picked["edge_minimum"]]
    for name, enabled in ABLATIONS.items():
        combo = {"graph": picked["graph"], "edge_minimum": picked["edge_minimum"], "expert": picked["expert"],
                 "model": local.fit(strict, groups, picked["expert"], enabled)}
        chosen[name] = max(evaluate_rules(calibration, combo, ("D4",), tuning, reference, score_scale), key=quality)
    write_csv(path / "screen.csv", tuning)
    write_npz(path / "inner_graph.npz", counts=graph_data[1], weights=graph_data[2],
              speakers=np.unique(strict["speaker"]), file_id=strict["file_id"])
    write_json(target, chosen)
    return chosen


def setup_model(row, train):
    groups, _, _ = graph_groups(train, row["graph"], row["edge_minimum"])
    model = local.fit(train, groups, row["expert"], row["features"].split("+"))
    rule = Rule(row["mode"], row["alpha"], row["quantile"], row["threshold"], row["minimum"])
    return model, rule


def outer_fold(path, chosen, train, outer):
    reference = local.reference(outer)
    base = reference[0][:,0]+1
    config = {"D0": (base, np.zeros_like(base, bool), np.zeros_like(base, bool))}
    shared = scale(train)
    details, by_group = [], []
    graph = local.build_graph(train)
    write_npz(path / "outer_train_graph.npz", counts=graph[1], weights=graph[2],
              speakers=np.unique(train["speaker"]), file_id=train["file_id"])
    for name, row in chosen.items():
        experts, rule = setup_model(row, train)
        artifact = {"expert_model": experts, "decision": asdict(rule), "hmm_scale": shared, "selection": row}
        checkpoint = path / f"{name}.joblib"
        save_model(checkpoint, artifact)
        artifact = load(checkpoint)
        evidence = local.evidence(artifact["expert_model"], outer, reference[0])
        result = decision(Rule(**artifact["decision"]), reference, evidence, artifact["hmm_scale"])
        config[name] = result
        predicted, routed, active = result
        for e in experts["experts"]:
            words = np.asarray(e.group.words)+1
            mask = np.isin(outer["truth"], words)
            by_group.append({"mode": name, "group": " ".join(map(str,words)),
                             "base_correct": int((base[mask]==outer["truth"][mask]).sum()),
                             "routed": int(routed[mask].sum()), "eligible": int(active[mask].sum()),
                             **counts(predicted[mask], outer["truth"][mask], base[mask], outer["speaker"][mask])})
        details.append({"mode": name, "graph": row["graph"], "edge_minimum": row["edge_minimum"],
                        "expert": row["expert"], "features": row["features"], "n_experts": len(experts["experts"]),
                        "expert_bytes": checkpoint.stat().st_size, **asdict(rule)})
    rows, columns = [], {}
    for mode, (predicted, routed, active) in config.items():
        rows.append({"mode": mode, **counts(predicted, outer["truth"], base, outer["speaker"]),
                     "routed": int(routed.sum()), "eligible": int(active.sum()),
                     "base_errors_routed": int((routed & (base != outer["truth"])).sum()),
                     "base_errors_eligible": int((active & (base != outer["truth"])).sum())})
        columns.update({mode: predicted, f"{mode}-routed": routed, f"{mode}-active": active})
    write_npz(path / "predictions.npz", **columns, file_id=outer["file_id"], truth=outer["truth"], speaker=outer["speaker"])
    write_csv(path / "communities.csv", by_group, ("mode", "group", "base_correct", "routed", "eligible",
              "n", "correct", "accuracy", "fixed", "broken", "net_gain", "i_correct", "k_correct",
              "changes", "fixed_share_of_base_errors"))
    write_json(path / "summary.json", {"metrics": rows, "selected": details})
    print("outer · " + " · ".join(f"{r['mode']}={r['correct']}" for r in rows), flush=True)


def summarize(root, folds):
    blocks, by_fold, communities = [], [], []
    import csv

    for fold in folds:
        path = root / f"fold{fold}"
        with np.load(path / "predictions.npz", allow_pickle=False) as data:
            blocks.append(dict(data))
        by_fold.extend({"fold": fold, **row} for row in read_json(path / "summary.json")["metrics"])
        with (path / "communities.csv").open(encoding="utf-8-sig", newline="") as file:
            communities.extend({"fold": fold, **row} for row in csv.DictReader(file))
    rows, predictions = [], merge(blocks)
    modes = ("D0", *MODES, *ABLATIONS)
    base, truth, speaker = (predictions[key] for key in ("D0", "truth", "speaker"))
    for mode in modes:
        row = counts(predictions[mode], truth, base, speaker)
        elig = predictions[f"{mode}-active"]
        routed = predictions[f"{mode}-routed"]
        errors = int((elig & (base!=truth)).sum())
        rows.append({"mode": mode, **row, "routed": int(routed.sum()), "eligible": int(elig.sum()),
                     "base_errors_eligible": errors, "fixed_share_of_eligible_errors": row["fixed"]/errors if errors else None})
    write_csv(root / "summary.csv", rows)
    write_csv(root / "by_fold.csv", by_fold)
    write_csv(root / "by_community.csv", communities, ("fold", "mode", "group", "base_correct", "routed", "eligible",
              "n", "correct", "accuracy", "fixed", "broken", "net_gain", "i_correct", "k_correct",
              "changes", "fixed_share_of_base_errors"))
    write_npz(root / "predictions.npz", **predictions)


def report_root(args, cache):
    key = {"features": cache.name, "source": digest(Path(__file__)), "experts": digest(Path(local.__file__)),
           "libraries": versions(("networkx", "leidenalg", "igraph", "lightgbm", "scikit-learn")),
           "folds": sorted(args.folds)}
    root = args.output.resolve() / "r03" / "runs" / fingerprint(key)[:20]
    write_json(root / "manifest.json", key)
    return root


def run(args):
    _, base, paths, feature_id, calibration, _, hmm = setup(args)
    dtw = score_root(args.output.resolve(), base, feature_id, calibration)
    cache = feature_root(args, base, hmm, dtw)
    root = report_root(args, cache)
    print(f"R03 · {root}", flush=True)
    for fold in sorted(args.folds):
        path = root / f"fold{fold}"
        accepted = path / "summary.json"
        if accepted.exists():
            continue
        exclusions = (fold, next_group(fold))
        expected = [feature_path(cache, (), fold)]
        expected += [feature_path(cache, (fold,g), g) for g in FOLDS if g != fold]
        expected += [feature_path(cache, (*exclusions,g), g) for g in FOLDS if g not in exclusions]
        until = perf_counter() + 600
        while not all(p.with_suffix(".json").exists() for p in expected):
            if not args.wait or perf_counter() > until:
                raise FileNotFoundError(f"Incomplete R03 feature cache for outer fold {fold}.")
            sleep(3)
        strict, validation, final, outer = training_data(cache, fold)
        _, reference, _ = outer_record(paths[fold-1], fold, feature_id, base)
        if (not np.array_equal(outer["file_id"], reference["filenames"])
                or not np.allclose(outer["scores"], reference["scores"], rtol=0, atol=1e-7)):
            raise ValueError("R03 outer files or scores differ from V12.")
        selected = inner_screen(path / "inner", fold, strict, validation)
        outer_fold(path, selected, final, outer)
    summarize(root, sorted(args.folds))
    print(f"R03 · wrote {root/'summary.csv'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.folds)) != len(args.folds):
        parser.error("Use positive jobs and distinct folds.")
    with threadpool_limits(limits=args.jobs):
        run(args)

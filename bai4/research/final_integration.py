"""Evaluate the five requested compositions with speaker-disjoint inner selection."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from common import digest, fingerprint, inference_part, read_json, write_csv, write_json, write_npz
import final_batch as batch
from final_diagnostics import PROTOCOLS, STUDIES, comparisons
from final_scoring import bank_scale, equal_fusion, relative_batch_adapt
from r01_inputs import FOLDS, add_inputs
import r03
from r03_features import feature_path, load_features
from r03_inputs import next_group, setup
from r04_data import resolve
from r04_engine import BankedHMM
from r05 import metrics, split, stack
from r05_adapt import Adaptation, QUANTILES, RIDGES, adapt, confidence
import r05_inputs as r05
from r06_duration import WEIGHTS, word_correction, word_priors
import r08
import r08_emission as neural
import v12
from word_v12 import fit_clusters


ARMS = {"inductive": ("F1",), "online": ("F2",), "batch": ("F3", "F4", "F5")}
INCUMBENT = {"inductive": "A1", "online": "T4", "batch": "B3"}


class Integration:
    def __init__(self, args):
        self.args = args
        self.runs = {name: args.output / path for name, path in STUDIES.items()}
        r05_manifest = read_json(self.runs["R05"] / "manifest.json")
        self.r05_cache = args.output / "r05" / "inputs" / r05_manifest["input_cache"]
        r03_manifest = read_json(self.runs["R03"] / "manifest.json")
        self.r03_cache = args.output / "r03" / "features" / r03_manifest["features"]
        self.prepared = setup(args)
        self.protocol, self.baseline, _, self.features_id, *_ = self.prepared
        self.resolved = resolve(args, require_graph=False)
        if (read_json(self.r05_cache / "manifest.json")["features"] != self.features_id
                or read_json(self.r03_cache / "manifest.json")["baseline"] != read_json(self.baseline / "manifest.json")["run_id"]):
            raise ValueError("F01 study inputs refer to a different acoustic corpus.")
        key = {"baseline": self.baseline.name, "feature_id": self.features_id, "studies": STUDIES,
               "s1_recipe": batch.S1_OPTIONS, "b3_expert_quantile": batch.EXPERT_B3_QUANTILE,
               "device": args.device, "code": {p.name: digest(p) for p in
                    (Path(__file__), Path(batch.__file__), Path(r08.__file__), Path(neural.__file__))}}
        self.root = args.output / "final" / "integration" / fingerprint(key)[:20]
        write_json(self.root / "manifest.json", key)

    def prior(self, group, excluded):
        return r05.get(r05.path_for(self.r05_cache, excluded, group))

    def source(self, group, excluded):
        train, val, model, arrays, _, _ = r05.partition(self.prepared, excluded, group)
        if set(train["speaker"]) & set(val["speaker"]):
            raise ValueError("F01 train speakers overlap the query block.")
        engine = BankedHMM(arrays, "M0", device=self.args.device, dtype=torch.float32).requires_grad_(False)
        return train, val, model, engine

    def reference(self, fold, mode):
        path = self.runs["R05"] / f"fold{fold}" / mode
        with np.load(path / "scores.npz", allow_pickle=False) as saved:
            return dict(saved)

    def r05_config(self, fold, mode, method):
        return read_json(self.runs["R05"] / f"fold{fold}" / mode / "selected.json")["adaptation"][method]

    def batch_block(self, group, excluded, shared):
        name = "s1" if shared else "v12"
        excluded = tuple(sorted(excluded))
        key = "-".join(map(str, excluded)) if excluded else "outer"
        dest = self.root / "batch_features" / name / key / f"group{group}.npz"
        if dest.is_file():
            with np.load(dest, allow_pickle=False) as saved:
                data = dict(saved)
            return data, read_json(dest.with_suffix(".json"))
        prior = self.prior(group, excluded)
        train, val, model, engine = self.source(group, excluded)
        if shared:
            model = batch.covariance_share(model, train, self.protocol)
            engine = BankedHMM(r05.parameters(model), "M0", device=self.args.device, dtype=torch.float32).requires_grad_(False)
        clusters = fit_clusters(train, 2)
        x, _ = r05.prepare_query(inference_part(val), model, clusters, "batch", prior["arrival"])
        points = r05.score_sequences(engine, x) if shared else prior["batch_scores"]
        new, used, sequences, thresholds = relative_batch_adapt(model, x, points, prior["speaker"], prior["arrival"],
                                    batch.EXPERT_B3_QUANTILE, scorer=r05.score_sequences, engine=engine)
        raw = load_features(feature_path(self.r03_cache, excluded, group))
        if not (np.array_equal(raw["file_id"], prior["file_id"]) and np.array_equal(raw["truth"], prior["truth"])):
            raise ValueError("R03 raw DTW features and fMLLR query files differ.")
        kept = {k: raw[k] for k in ("F5", "F6", "truth", "speaker", "file_id")}
        transformed = batch.features(model, sequences, new, kept)
        meta = {"adaptation": {"family": "B3", "tactic": "T1", "ridge": 1., "quantile": batch.EXPERT_B3_QUANTILE,
                               "per_speaker_thresholds": thresholds},
                "adapted_wavs": int(used.sum()), "training_speakers": sorted(set(train["speaker"]))}
        write_json(dest.with_suffix(".json"), meta)
        write_npz(dest, **transformed)
        print(f"F01 Batch {name}/{key}/group{group} · adapted {used.sum()}/{len(used)}", flush=True)
        return transformed, meta


def result(points, part, comparator):
    return metrics(points, part["truth"], comparator.argmax(1) + 1, part["speaker"])


def inductive(ctx, fold, inner, meta, part):
    # Reuse the chosen R08 inner recipe. Inner retraining reproduces its seed;
    # outer uses the checksummed R08 checkpoint and locks the recipe.
    folder = ctx.runs["R08"] / f"fold{fold}"
    item = read_json(folder / "inner" / "selection.json")["chosen"]["N-selected"]
    trial = neural.Trial(**item["trial"])
    engine, train, query, _, reference, _ = r08.inputs(ctx.args, ctx.resolved, ctx.r05_cache, fold, inner)
    if not np.array_equal(reference["file_id"], part["file_id"]):
        raise ValueError("R08 evaluation rows differ from F01.")
    if inner:
        net = neural.fit(engine, trial, train, item["selected_epoch"], r08.SEED + fold)[0]
        incumbent = equal_fusion(part["inductive_scores"], part["frames"],
                                bank_scale(meta["inductive_scores"], meta["frames"]))
    else:
        fitted = read_json(folder / "outer" / "fits.json")["methods"]["N-selected"]
        path = folder / "outer" / "checkpoints" / fitted["checkpoint"]
        if digest(path) != fitted["checkpoint_sha256"] or fitted["trial"] != item["trial"]:
            raise ValueError("R08 checkpoint does not match the selected configuration.")
        net = neural.Residual(trial, engine.valid).to(ctx.args.device)
        net.load_state_dict(torch.load(path, weights_only=True, map_location=ctx.args.device))
        incumbent = ctx.reference(fold, "inductive")[INCUMBENT["inductive"]]
    train_points = neural.score(engine, net.eval(), train)
    scale = bank_scale(train_points, train.samples.sizes)
    points = equal_fusion(neural.score(engine, net, query), part["frames"], scale)
    return incumbent, {"F1": points}, {"F1": {**item, "bank_scale": scale.tolist()}}


def online(ctx, fold, inner, meta, part, chosen=None):
    group = next_group(fold) if inner else fold
    train, val, model, engine = ctx.source(group, (fold, group) if inner else ())
    x, _ = r05.prepare_query(inference_part(val), model, fit_clusters(train, 2), "online", part["arrival"])
    base = part["online_scores"]
    banks = list(v12.banks(model).values())
    old = ctx.r05_config(fold, "online", "T4")

    def adaptation(config):
        result, _ = adapt(x, banks, engine, base, part["speaker"], part["arrival"], "online", Adaptation(**config))
        return result.max(1)

    incumbent = adaptation(old) if inner else ctx.reference(fold, "online")["T4"]
    lengths = part["frames"]
    term = word_correction(lengths, word_priors(train))["D1"]
    if not inner:
        points = adaptation(chosen["adaptation"]) / lengths[:, None] + chosen["beta"] * term
        return incumbent, {"F2": points}, {"F2": chosen}
    margin = confidence(meta["online_scores"], meta["frames"])
    tests = []
    for q in QUANTILES:
        for ridge in RIDGES:
            config = asdict(Adaptation("B2", "T1", ridge, q, float(np.quantile(margin, q))))
            adapted = adaptation(config) / lengths[:, None]
            for beta in WEIGHTS:
                points = adapted + beta * term
                row = result(points, part, incumbent)
                tests.append((points, {"beta": beta, "adaptation": config, **row}))
    points, best = max(tests, key=lambda x: (x[1]["correct"], -x[1]["broken"], -x[1]["beta"]))
    return incumbent, {"F2": points}, {"F2": {"beta": best["beta"], "adaptation": best["adaptation"],
                                                    "grid": [row for _, row in tests]}}


def batching(ctx, fold, inner, part, chosen=None):
    calibration = next_group(fold)
    group = calibration if inner else fold
    omitted = (fold, calibration) if inner else (fold,)
    query_removed = omitted if inner else ()
    if inner:
        train, val, model, engine = ctx.source(group, query_removed)
        seq, _ = r05.prepare_query(inference_part(val), model, fit_clusters(train, 2), "batch", part["arrival"])
        old = ctx.r05_config(fold, "batch", "B3")
        incumbent = adapt(seq, list(v12.banks(model).values()), engine, part["batch_scores"], part["speaker"],
                          part["arrival"], "batch", Adaptation(**old))[0].max(1)
    else:
        incumbent = ctx.reference(fold, "batch")["B3"]
    template = read_json(ctx.runs["R03"] / f"fold{fold}" / "inner" / "selected.json")["D4"]
    points, config = {}, {}
    for shared in (False, True):
        query, adapt_meta = ctx.batch_block(group, query_removed, shared)
        if not np.array_equal(query["file_id"], part["file_id"]):
            raise ValueError("Adapted batch queries are out of order.")
        if shared:
            points["F3"] = query["scores"]
            config["F3"] = {"s1": batch.S1_OPTIONS, **adapt_meta}
        name = "F5" if shared else "F4"
        train = stack([ctx.batch_block(g, (*omitted, g), shared)[0] for g in FOLDS if g not in omitted])
        if set(train["speaker"]) & set(query["speaker"]):
            raise ValueError("Expert OOF features overlap speakers used to evaluate the gate.")
        if inner:
            expert, trials = batch.tune_expert(template, train, query)
        else:
            expert = batch.fit_expert(template, train, chosen[name]["rule"])
            trials = []
        points[name] = batch.expert_score(expert, query)
        config[name] = {"rule": expert["rule"], "expert": {k: template[k] for k in ("graph", "edge_minimum", "expert", "features")},
                        "gate_grid": trials, **adapt_meta}
    return incumbent, points, config


def run_fold(ctx, fold):
    where = ctx.root / f"fold{fold}"
    if (where / "summary.json").is_file():
        return read_json(where / "summary.json")
    meta, inner, _, outer = split(ctx.r05_cache, fold)
    output, summaries = {}, {}
    for mode in PROTOCOLS:
        cached = where / f"{mode}_scores.npz"
        complete = where / f"{mode}.json"
        if complete.is_file():
            with np.load(cached, allow_pickle=False) as saved:
                output.update(dict(saved))
            summaries[mode] = read_json(complete)
            continue
        if mode == "inductive":
            ref, trials, config = inductive(ctx, fold, True, meta, inner)
            control, actual, applied = inductive(ctx, fold, False, meta, outer)
        elif mode == "online":
            ref, trials, config = online(ctx, fold, True, meta, inner)
            control, actual, applied = online(ctx, fold, False, meta, outer, config["F2"])
        else:
            ref, trials, config = batching(ctx, fold, True, inner)
            control, actual, applied = batching(ctx, fold, False, outer, config)
        scores = {name: result(value, inner, ref) for name, value in trials.items()}
        chosen = max(ARMS[mode], key=lambda name: (scores[name]["net_gain"], -scores[name]["broken"], name))
        if scores[chosen]["net_gain"] <= 0:
            chosen = "incumbent"
        sets = {"incumbent": control, **actual}
        sets["F-selected"] = sets[chosen]
        summaries[mode] = {"selected_on_inner": chosen, "inner": scores, "config_inner": config,
                           "config_outer": applied, "outer": {k: result(v, outer, control) for k, v in sets.items()}}
        block = {f"{mode}_{key}": value for key, value in sets.items()}
        output.update(block)
        write_npz(cached, **block)
        write_json(complete, summaries[mode])
        print(f"F01 outer {fold} {mode} · " + " · ".join(
            f"{key}={summaries[mode]['outer'][key]['correct']}" for key in sets), flush=True)
    write_npz(where / "scores.npz", **output, **{k: outer[k] for k in ("file_id", "truth", "speaker")})
    write_json(where / "summary.json", summaries)
    return summaries


def summarize(root, folds, trial_rows):
    all_scores, rows, by_fold, predictions, final = [], [], [], [], {}
    for fold in folds:
        with np.load(root / f"fold{fold}" / "scores.npz", allow_pickle=False) as data:
            all_scores.append(dict(data))
    all_data = stack(all_scores)
    for mode in PROTOCOLS:
        control = all_data[f"{mode}_incumbent"]
        aggregate = {}
        for method in ("incumbent", *ARMS[mode], "F-selected"):
            key = f"{mode}_{method}"
            aggregate[method] = result(all_data[key], all_data, control)
            rows.append({"protocol": mode, "method": method, **aggregate[method]})
            for fold, data, trial in zip(folds, all_scores, trial_rows, strict=True):
                by_fold.append({"protocol": mode, "fold": fold, "method": method, **trial[mode]["outer"][method]})
                predictions.extend({"protocol": mode, "fold": fold, "method": method, "file_id": str(f),
                                    "speaker": str(s), "truth": int(y), "prediction": int(p)} for f, s, y, p in
                                   zip(data["file_id"], data["speaker"], data["truth"], data[key].argmax(1) + 1, strict=True))
        winners = [item[mode]["selected_on_inner"] for item in trial_rows]
        inner_only = max(ARMS[mode], key=lambda name: (winners.count(name), sum(
            item[mode]["inner"][name]["net_gain"] for item in trial_rows), name))
        gain = aggregate["F-selected"]["net_gain"]
        fixed_gain = aggregate[inner_only]["net_gain"]
        promote = (tuple(folds) == FOLDS and gain > 0 and fixed_gain > 0
                   and winners.count(inner_only) > winners.count("incumbent"))
        final[mode] = {"method": inner_only if promote else f"R05-{INCUMBENT[mode]}",
                       "nested_policy_net": gain, "fixed_candidate_from_inner": inner_only, "fixed_candidate_net": fixed_gain,
                       "inner_choices": winners, "promoted": promote}
    for name, data in (("summary", rows), ("by_fold", by_fold), ("predictions", predictions)):
        write_csv(root / f"{name}.csv", data)
    write_json(root / "final_selection.json", final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--folds", nargs="+", default=FOLDS, choices=FOLDS, type=int)
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--summarize-only", type=Path, metavar="RUN")
    args = parser.parse_args()
    if len(args.folds) != len(set(args.folds)):
        parser.error("Use distinct folds.")
    folds = sorted(args.folds)
    if args.summarize_only is not None:
        root = args.summarize_only
        runs = [read_json(root / f"fold{fold}" / "summary.json") for fold in folds]
        summarize(root, folds, runs)
        print(f"F01 · {root / 'summary.csv'}", flush=True)
        return
    comparisons(args.output, args.output / "final" / "diagnostics")
    if args.diagnostics_only:
        return
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    ctx = Integration(args)
    print(f"F01 · {ctx.root}", flush=True)
    runs = [run_fold(ctx, fold) for fold in folds]
    summarize(ctx.root, folds, runs)
    print(f"F01 · {ctx.root / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()

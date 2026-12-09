"""Package the F01-selected protocols around the full-corpus acoustic refit."""

import argparse
from collections import Counter
from pathlib import Path

from joblib import load
import numpy as np
import torch

from common import digest, fingerprint, read_json, save_model, write_json
import final_batch as batch
from final_deploy import load_checkpoint, predict
from final_integration import Integration, PROTOCOLS
from final_refit import refit
from final_scoring import bank_scale
from internals import export_training_frames
from r01_inputs import FOLDS, add_inputs
from r03_features import fit_medoids
from r04_engine import BankedHMM
from r05 import stack
from r05_adapt import confidence
from r05_inputs import arrival, parameters
from r06_duration import word_priors
import r08
import r08_emission as neural
from word_v12 import fit_clusters


def popular(items, fields):
    values = [tuple(item[k] for k in fields) for item in items]
    selected = Counter(values).most_common(1)[0][0]
    return dict(zip(fields, selected, strict=True))


def adaptation_config(items, mode, oof):
    family = popular(items, ("family",))["family"]
    config = popular([item for item in items if item["family"] == family], ("family", "tactic", "ridge", "quantile"))
    config["threshold"] = float(np.quantile(confidence(oof[f"{mode}_scores"], oof["frames"]), config["quantile"]))
    return config


def train_neural(ctx, train, model, target, fold_rows):
    folds = [r["inductive"]["config_inner"]["F1"] for r in fold_rows]
    trial = popular([r["trial"] for r in folds], ("architecture", "loss", "hidden", "alpha", "learning_rate"))
    epochs = int(np.median([r["selected_epoch"] for r in folds if r["trial"] == trial]))
    alignment = target / "full_train_alignment.npz"
    if not alignment.is_file():
        export_training_frames(alignment, train, model, model["common"].models, ctx.protocol)
    engine = BankedHMM(parameters(model), "M0", device=ctx.args.device, dtype=torch.float32)
    samples = r08.training_samples(train, model, fit_clusters(train, 2), engine, alignment, ctx.args.device)
    net, history, _, seconds = neural.fit(engine, neural.Trial(**trial), samples, epochs, 242)
    scale = bank_scale(neural.score(engine, net, samples), samples.samples.sizes)
    return {"bank_scale": scale, "neural": {"trial": trial, "state": {k: v.cpu().numpy() for k, v in net.state_dict().items()}},
            "epochs": epochs, "fit_seconds": seconds, "history": history}


def package(args, ctx, run):
    planned = read_json(run / "final_selection.json")
    fold_rows = [read_json(run / f"fold{fold}" / "summary.json") for fold in FOLDS]
    anchor = refit(args)
    manifest = read_json(anchor / "manifest.json")
    base = load(anchor / "acoustic.joblib")
    cached = args.output / "features" / ctx.features_id[:20] / "full.joblib"
    if digest(cached) != manifest["inputs"]["full_feature_sha256"]:
        raise ValueError("The final package must use the verified full-corpus acoustic data.")
    train = load(cached)["train"]
    model = base["model"]
    oof = stack([ctx.prior(f, ()) for f in FOLDS])
    if set(oof["speaker"]) != set(train["speaker"]) or len(set(oof["file_id"])) != 1040:
        raise ValueError("Final calibration must cover the 20 speakers using frozen OOF scores.")
    recipe = {"integration_run": run.name, "integration_sha256": digest(run / "final_selection.json"),
              "acoustic_sha256": manifest["acoustic_sha256"], "selections": planned,
              "package_code": digest(Path(__file__))}
    target = args.output / "final" / "deployment" / fingerprint(recipe)[:20]
    path = target / "final_model.joblib"
    if path.with_suffix(".json").is_file() and (target / "reload_check.json").is_file():
        load_checkpoint(path)
        return path
    models, policies = {"v12": model}, {}
    for mode in PROTOCOLS:
        method = planned[mode]["method"]
        policy = {"method": method, "acoustic": "v12"}
        if method == "R05-A1":
            policy["bank_scale"] = bank_scale(oof["inductive_scores"], oof["frames"])
        elif method in ("R05-T4", "R05-B3"):
            policies_from_folds = [ctx.r05_config(f, mode, method[4:]) for f in FOLDS]
            policy["adaptation"] = adaptation_config(policies_from_folds, mode, oof)
        elif method == "F1":
            policy.update(train_neural(ctx, train, model, target, fold_rows))
        elif method == "F2":
            configs = [row["online"]["config_inner"]["F2"] for row in fold_rows]
            policy.update({"adaptation": adaptation_config([c["adaptation"] for c in configs], "online", oof),
                           "beta": popular(configs, ("beta",))["beta"], "duration": word_priors(train)})
        elif method in ("F3", "F4", "F5"):
            shared = method in ("F3", "F5")
            if shared:
                models["s1"] = batch.covariance_share(model, train, ctx.protocol)
                policy["acoustic"] = "s1"
            policy["batch_quantile"] = batch.EXPERT_B3_QUANTILE
            if method in ("F4", "F5"):
                config = [row["batch"]["config_inner"][method] for row in fold_rows]
                template = popular([c["expert"] for c in config], ("graph", "edge_minimum", "expert", "features"))
                rule = {**popular([c["rule"] for c in config], ("mode", "alpha", "quantile", "minimum")),
                        "threshold": None}
                crossfit = stack([ctx.batch_block(f, (), shared)[0] for f in FOLDS])
                policy.update({"expert": batch.fit_expert(template, crossfit, rule), "medoids": fit_medoids(train)})
        else:
            raise ValueError(f"Unsupported final method {method}.")
        policies[mode] = policy
    bundle = {"format": "bai4-final-v1", "models": models, "policies": policies,
              "feature_config": base["feature_config"], "labels": base["labels"]}
    save_model(path, bundle)
    metadata = {**recipe, "checkpoint_sha256": digest(path), "bytes": path.stat().st_size,
                "speakers": manifest["speakers"], "copy_counts": manifest["copy_counts"],
                "policies": {mode: {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in policy.items()
                            if k in ("method", "acoustic", "adaptation", "bank_scale", "beta", "epochs", "batch_quantile")}
                             for mode, policy in policies.items()}}
    write_json(path.with_suffix(".json"), metadata)
    loaded, _ = load_checkpoint(path)
    keep = (train["copy_type"] == "orig") & (train["speaker"] == manifest["speakers"][0])
    idx = np.flatnonzero(keep)
    x = [train["features"][i] for i in idx]
    speakers = train["speaker"][idx]
    order = arrival(speakers)
    for mode in PROTOCOLS:
        previous, previous_used = predict(bundle, x, speakers, order, mode)
        actual, actual_used = predict(loaded, x, speakers, order, mode)
        np.testing.assert_array_equal(actual, previous)
        np.testing.assert_array_equal(actual_used, previous_used)
    write_json(target / "reload_check.json", {"reproduced_wavs_per_protocol": len(x), "score_comparison": "exact"})
    print(f"Final package · {path}", flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--integration", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    package(args, Integration(args), args.integration)

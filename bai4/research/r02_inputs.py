"""Reuse P06 and cache the inner V12 models required for state sharing."""

import argparse
from pathlib import Path
from time import perf_counter

from joblib import load
import numpy as np

from common import digest, fingerprint, inference_part, read_json, save_model, write_json
from internals import export_parameters, export_training_frames
from r01_inputs import FOLDS, add_inputs, inner_record, inputs
import v12


def locations(args):
    protocol, baseline, paths, feature_id, calibration = inputs(args)
    p06 = baseline / "internals" / "folds-1-2-3-4-5"
    sources = read_json(p06 / "summary.json")
    key = {"baseline_run_id": read_json(baseline / "manifest.json")["run_id"],
           "feature_id": feature_id, "inner": read_json(calibration / "manifest.json")["id"],
           "p06": digest(p06 / "summary.json"), "source": digest(Path(__file__))}
    cache = args.output.resolve() / "r02" / "models" / fingerprint(key)[:20]
    write_json(cache / "manifest.json", key)
    return protocol, baseline, paths, feature_id, calibration, p06, sources, cache


def read_inner_model(path, source):
    manifest = read_json(path / "manifest.json")
    if (manifest["inner_scores_sha256"] != source["scores_sha256"]
            or any(digest(path / name) != value for name, value in manifest["artifacts"].items())):
        raise ValueError("Inner V12 checkpoint or P06 cache failed integrity check.")
    return load(path / "model.joblib")


def prepare_inner(args):
    protocol, _, _, _, calibration, _, _, cache = locations(args)
    for fold in args.folds:
        target = cache / f"fold{fold}"
        record, scores, source = inner_record(calibration, fold)
        if (target / "manifest.json").exists():
            read_inner_model(target, source)
            print(f"inner fold{fold} · reused V12 and train alignment", flush=True)
            continue
        print(f"inner fold{fold} · fitting V12 on {''.join(source['train_speakers'])}", flush=True)
        start = perf_counter()
        model = v12.fit(record["train"], protocol, args.jobs)
        actual = v12.score(model, inference_part(record["validation"]))["scores"]
        if not np.allclose(actual, scores["scores"], rtol=0, atol=1e-7):
            raise ValueError(f"Inner fold {fold} did not reproduce the R01 scores.")
        save_model(target / "model.joblib", model)
        export_parameters(target / "parameters.npz", v12.banks(model))
        export_training_frames(target / "train_frames.npz", record["train"], model, model["common"].models, protocol)
        files = ("model.joblib", "parameters.npz", "train_frames.npz")
        write_json(target / "manifest.json", {
            "inner_scores_sha256": source["scores_sha256"],
            "artifacts": {name: digest(target / name) for name in files},
            "fit_and_cache_seconds": perf_counter() - start,
        })
        print(f"inner fold{fold} · verified exact V12 score parity and cached train alignment", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.folds)) != len(args.folds):
        parser.error("Use positive jobs and distinct folds.")
    prepare_inner(args)

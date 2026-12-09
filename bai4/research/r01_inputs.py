"""Read certified V12 predictions and fit strictly nested calibration HMMs."""

import argparse
from pathlib import Path
from time import perf_counter

from joblib import load
import numpy as np

from common import (
    DEFAULT_OUTPUT, HERE, LEGACY, digest, fingerprint, inference_part, read_json, save_model,
    versions, write_json, write_npz, MODEL_LIBS,
)
from run import fold_manifest, prepare
import v12
from word_audio import TRAIN_DIR, WORD_IDS, find_text_labels
from word_feature_cache import VALIDATION_SPEAKERS, _build
from word_v4 import prepare_v4

ALPHAS = (.25, .50, .65, .75, .85, .95)
GATE_QUANTILES = (.10, .20, .30, .40, .50, .70)
FOLDS = tuple(range(1, 6))


def calibration_speakers(fold):
    return VALIDATION_SPEAKERS[fold % len(FOLDS)]


def outer_record(path, fold, feature_id, baseline_dir):
    record = load(path)
    manifest = fold_manifest(record, fold, feature_id)
    root = baseline_dir / f"fold{fold}"
    if read_json(root / "manifest.json") != manifest:
        raise ValueError(f"V12 and feature cache manifests disagree at fold {fold}.")
    score_path = root / "scores.npz"
    with np.load(score_path, allow_pickle=False) as saved:
        data = dict(saved)
    verify_scores(data, record["validation"])
    return record, data, digest(score_path)


def verify_scores(data, part):
    if (not np.array_equal(data["filenames"], part["file"])
            or not np.array_equal(data["speaker"], part["speaker"])
            or not np.array_equal(data["truth"], part["word_id"])
            or not np.array_equal(data["frames"], np.diff(part["features"].boundaries))
            or not np.array_equal(data["words"], WORD_IDS)
            or data["scores"].shape != (len(part["file"]), len(WORD_IDS))
            or not np.isfinite(data["scores"]).all()):
        raise ValueError("Score matrix metadata differs from the feature partition.")


def resolve_baseline(output, candidate):
    if candidate is not None:
        return candidate.resolve()
    runs = [p for p in (output / "runs").glob("v12-*")
            if all((p / f"fold{fold}" / "scores.npz").is_file() for fold in FOLDS)]
    if len(runs) != 1:
        raise ValueError("Provide --baseline with the path of one complete V12 run.")
    return runs[0]


def inputs(args):
    protocol = read_json(HERE / "protocol.json")
    output = args.output.resolve()
    baseline = resolve_baseline(output, args.baseline)
    manifest = read_json(baseline / "manifest.json")
    paths, feature_id = prepare(args.train.resolve(), output, protocol)
    key = manifest["inputs"]
    if (key["method"] != "v12" or key["protocol"] != protocol or key["feature_id"] != feature_id
            or key["libraries"] != versions(MODEL_LIBS)
            or any(key["source"].get(path.name) != digest(path)
                   for path in (*v12.SOURCE_FILES, Path(v12.__file__)))):
        raise ValueError("The selected baseline is not the frozen V12 run for this environment and corpus.")
    calibration_keys = {
        "baseline_run_id": manifest["run_id"], "feature_id": feature_id,
        "calibration_speakers": [calibration_speakers(fold) for fold in FOLDS],
        "input_code": digest(Path(__file__)),
        "feature_cache_code": digest(LEGACY / "word_feature_cache.py"),
    }
    key_id = fingerprint(calibration_keys)
    calibration = output / "r01" / "calibration" / key_id[:20]
    write_json(calibration / "manifest.json", {"id": key_id, **calibration_keys})
    return protocol, baseline, paths, feature_id, calibration


def verify_inner(record, fold):
    train, val = record["train"], record["validation"]
    held = set(VALIDATION_SPEAKERS[fold - 1])
    calibration = set(calibration_speakers(fold))
    training = set("ABCDEFGHIJKLMNOPQRST") - held - calibration
    counts = {kind: int((train["copy_type"] == kind).sum())
              for kind in ("orig", "speed0.9", "speed1.1", "noise")}
    if (set(train["speaker"]) != training or set(val["speaker"]) != calibration
            or not {row["donor_speaker"] for row in record["noise_audit"]} <= training
            or set(val["copy_type"]) != {"orig"} or len(val["file"]) != 208
            or any(count != 624 for count in counts.values())):
        raise ValueError(f"Nested split fails speaker isolation at outer fold {fold}.")
    return {"outer_fold": fold, "outer_speakers": sorted(held), "train_speakers": sorted(training),
            "calibration_speakers": sorted(calibration), "train_counts": counts}


def inner_record(root, fold):
    path = root / f"fold{fold}"
    record = load(path / "features.joblib")
    digest_data = read_json(path / "scores.json")
    if (digest(path / "features.joblib") != digest_data["features_sha256"]
            or digest(path / "scores.npz") != digest_data["scores_sha256"]):
        raise ValueError("Nested calibration artifacts failed the integrity check.")
    verify_inner(record, fold)
    with np.load(path / "scores.npz", allow_pickle=False) as stored:
        rows = dict(stored)
    verify_scores(rows, record["validation"])
    return record, rows, digest_data


def calibrate(args):
    protocol, _, _, _, root = inputs(args)
    recipe = v12.recipe(protocol)
    corpus = None
    for fold in args.folds:
        folder = root / f"fold{fold}"
        if (folder / "scores.json").exists():
            inner_record(root, fold)
            print(f"outer {fold} · reused nested HMM calibration", flush=True)
            continue
        print(f"outer {fold} · fitting calibration with speakers {calibration_speakers(fold)} held back inside train",
              flush=True)
        feature_path = folder / "features.joblib"
        if feature_path.exists():
            record = load(feature_path)
        else:
            if corpus is None:
                corpus = prepare_v4(args.train, find_text_labels(args.train), recipe)
            excluded = set(VALIDATION_SPEAKERS[fold - 1] + calibration_speakers(fold))
            train = np.flatnonzero(~np.isin(corpus.speakers, sorted(excluded)))
            val = np.flatnonzero(np.isin(corpus.speakers, list(calibration_speakers(fold))))
            record = _build(corpus, train, val, recipe, fold, root.name)
            verify_inner(record, fold)
            save_model(feature_path, record)
        manifest = verify_inner(record, fold)
        validation = record["validation"]
        begin = perf_counter()
        model = v12.fit(record["train"], protocol, args.jobs)
        score = v12.score(model, inference_part(validation))["scores"]
        write_npz(folder / "scores.npz", scores=score, truth=validation["word_id"], words=np.asarray(WORD_IDS),
                  filenames=np.asarray(validation["file"]), speaker=validation["speaker"],
                  frames=np.diff(validation["features"].boundaries))
        write_json(folder / "scores.json", {
            **manifest, "features_sha256": digest(feature_path), "scores_sha256": digest(folder / "scores.npz"),
            "fit_and_score_seconds": perf_counter() - begin,
        })
        print(f"outer {fold} · calibration finished", flush=True)


def add_inputs(parser):
    parser.add_argument("--train", type=Path, default=TRAIN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--jobs", type=int, default=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    arguments = parser.parse_args()
    if arguments.jobs < 1 or len(set(arguments.folds)) != len(arguments.folds):
        parser.error("Use positive jobs and distinct folds.")
    calibrate(arguments)

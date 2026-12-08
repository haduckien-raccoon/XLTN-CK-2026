"""Prepare, evaluate and diagnose a frozen speaker-disjoint experiment."""

import argparse
from dataclasses import asdict
import importlib
from pathlib import Path
from time import perf_counter

from joblib import load
import numpy as np

from common import (
    DEFAULT_OUTPUT, FEATURE_LIBS, HERE, LEGACY, MODEL_LIBS, dataset_manifest, digest,
    fingerprint, inference_part, read_json, save_model, versions, write_json, write_npz,
)
from word_audio import TRAIN_DIR, WORD_IDS, extract_features
from word_feature_cache import VALIDATION_SPEAKERS, prepare_cache
from word_hmm import SEED
from word_v4 import NOISE_SNR_DB, _pack
from threadpoolctl import threadpool_limits
import v12


def prepare(train_dir, output, protocol):
    if (tuple(protocol["validation_speakers"]) != VALIDATION_SPEAKERS
            or protocol["random_seed"] != SEED
            or protocol["augmentation"] != {"mode": "V4-Both", "speeds": [0.9, 1.1],
                                             "noise_snr_db": NOISE_SNR_DB}):
        raise ValueError("Protocol does not match the frozen feature cache.")
    labels, dataset = dataset_manifest(train_dir)
    dataset_id = fingerprint(dataset)
    lock = HERE / "dataset.sha256"
    if lock.is_file() and dataset_id != lock.read_text(encoding="utf-8").strip():
        raise ValueError("Dataset fingerprint differs from the frozen corpus.")
    recipe = v12.recipe(protocol)
    feature_key = {
        "dataset": dataset_id, "feature": asdict(recipe.features),
        "folds": protocol["validation_speakers"], "seed": SEED,
        "augmentation": protocol["augmentation"], "libraries": versions(FEATURE_LIBS),
        "source": {name: digest(LEGACY / name) for name in ("word_audio.py", "word_v4.py", "word_feature_cache.py")},
    }
    feature_id = fingerprint(feature_key)
    cache = output / "features" / feature_id[:20]
    paths, full = prepare_cache(train_dir, labels, recipe, cache)
    write_json(cache / "manifest.json", {"id": feature_id, "inputs": feature_key, "dataset": dataset,
                                         "full_refit_only": full.name})
    return paths, feature_id


def fold_manifest(record, fold, feature_id):
    train, val = record["train"], record["validation"]
    held_out = set(VALIDATION_SPEAKERS[fold - 1])
    train_speakers = set(train["speaker"])
    counts = {kind: int((train["copy_type"] == kind).sum()) for kind in ("orig", "speed0.9", "speed1.1", "noise")}
    donors = {row["donor_speaker"] for row in record["noise_audit"]}
    if (record["fold"] != fold or set(val["speaker"]) != held_out or train_speakers & held_out
            or not donors <= train_speakers or set(val["copy_type"]) != {"orig"}
            or any(count != 832 for count in counts.values()) or len(val["file"]) != 208):
        raise ValueError(f"Invalid fold {fold} or speaker leakage.")
    return {"fold": fold, "feature_id": feature_id, "feature_signature": record["signature"],
            "train_speakers": sorted(train_speakers), "validation_speakers": sorted(held_out),
            "train_counts": counts, "validation_count": len(val["file"]),
            "train_original_files": [name for name, kind in zip(train["file"], train["copy_type"], strict=True)
                                     if kind == "orig"],
            "validation_files": list(val["file"]), "noise_audit": record["noise_audit"]}


def experiment(output, protocol, feature_id, method, paths):
    key = {"method": method.NAME, "feature_id": feature_id, "protocol": protocol,
           "libraries": versions(MODEL_LIBS),
           "source": {path.name: digest(path) for path in (*method.SOURCE_FILES, Path(method.__file__))}}
    run_id = fingerprint(key)
    directory = output / "runs" / f"{method.NAME}-{run_id[:20]}"
    write_json(directory / "manifest.json", {"run_id": run_id, "inputs": key,
                                             "feature_cache": str(paths[0].parent)})
    return directory


def run_fold(path, directory, fold, feature_id, protocol, method, jobs):
    record = load(path)
    manifest = fold_manifest(record, fold, feature_id)
    target = directory / f"fold{fold}"
    write_json(target / "manifest.json", manifest)
    model_path, fit_path = target / "model.joblib", target / "fit.json"
    val = record["validation"]
    if model_path.exists() and fit_path.exists():
        model = load(model_path)
        fit_info = read_json(fit_path)
        if fit_info["model_bytes"] != model_path.stat().st_size or fit_info["model_sha256"] != digest(model_path):
            raise ValueError(f"Model checkpoint integrity check failed for fold {fold}.")
        print(f"fold{fold} · loaded model", flush=True)
    else:
        print(f"fold{fold} · fitting {method.NAME}", flush=True)
        start = perf_counter()
        model = method.fit(record["train"], protocol, jobs)
        fit_info = {"fit_seconds": perf_counter() - start, "jobs": jobs}
        save_model(model_path, model)
        fit_info.update(model_bytes=model_path.stat().st_size, model_sha256=digest(model_path))
        write_json(fit_path, fit_info)

    start = perf_counter()
    result = method.score(model, inference_part(val))
    scores = result["scores"]
    if scores.shape != (len(val["file"]), len(WORD_IDS)) or not np.isfinite(scores).all():
        raise ValueError("Invalid validation score matrix.")
    elapsed = perf_counter() - start
    write_npz(target / "scores.npz", **result, words=np.asarray(WORD_IDS), filenames=np.asarray(val["file"]),
              speaker=val["speaker"], truth=val["word_id"], frames=np.diff(val["features"].boundaries))
    write_json(target / "timing.json", {**fit_info, "score_seconds": elapsed,
                                      "score_ms_per_wav": elapsed * 1000 / len(val["file"])})
    correct = int((np.asarray(WORD_IDS)[scores.argmax(axis=1)] == val["word_id"]).sum())
    print(f"fold{fold} · {correct}/{len(val['file'])} · fit {fit_info['fit_seconds']:.1f}s", flush=True)


def measure_inference(paths, directory, folds, protocol, method, train_dir):
    # Warm lazy librosa imports and JIT before measuring steady-state WAV inference.
    config = v12.recipe(protocol).features
    for fold in sorted(folds):
        root = directory / f"fold{fold}"
        part = load(paths[fold - 1])["validation"]
        model = load(root / "model.joblib")
        if digest(root / "model.joblib") != read_json(root / "fit.json")["model_sha256"]:
            raise ValueError(f"Invalid model checkpoint in fold {fold}.")
        with threadpool_limits(limits=1):
            extract_features(train_dir / part["file"][0], config)
            start = perf_counter()
            raw = _pack([extract_features(train_dir / filename, config) for filename in part["file"]])
            fresh = method.score(model, inference_part({**part, "features": raw}))
            duration = perf_counter() - start
        with np.load(root / "scores.npz", allow_pickle=False) as stored:
            if not np.allclose(stored["scores"], fresh["scores"], rtol=0, atol=1e-7):
                raise ValueError(f"WAV-to-score results disagree with cached features at fold {fold}.")
        write_json(root / "wav_inference.json", {
            "wav_to_score_seconds": duration,
            "wav_to_score_ms_per_wav": 1000 * duration / len(part["file"]),
            "scores_sha256": digest(root / "scores.npz"),
        })
        print(f"fold{fold} · WAV-to-score {duration:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "inference", "errors", "internals", "features", "all"))
    parser.add_argument("--protocol", type=Path, default=HERE / "protocol.json")
    parser.add_argument("--train", type=Path, default=TRAIN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--method", default="v12", help="Module with NAME, SOURCE_FILES, fit() and score().")
    parser.add_argument("--dtw-per-word", type=int, choices=range(1, 21), metavar="1..20")
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.folds)) != len(args.folds):
        parser.error("Use positive jobs and distinct fold numbers.")
    protocol = read_json(args.protocol)
    paths, feature_id = prepare(args.train.resolve(), args.output.resolve(), protocol)
    print(f"feature cache · {paths[0].parent}", flush=True)
    if args.stage == "prepare":
        return
    if args.stage == "features":
        from feature_analysis import analyze

        analyze(paths, paths[0].parent, protocol, args.dtw_per_word)
        return
    method = importlib.import_module(args.method)
    if method.NAME == "v12" and protocol["baseline"]["decision"] != "D1":
        parser.error("The V12 research adapter implements the frozen D1 decision.")
    directory = experiment(args.output.resolve(), protocol, feature_id, method, paths)
    print(f"run · {directory}", flush=True)
    if args.stage in ("fit", "all"):
        for fold in args.folds:
            run_fold(paths[fold - 1], directory, fold, feature_id, protocol, method, args.jobs)
    if args.stage in ("inference", "all"):
        measure_inference(paths, directory, args.folds, protocol, method, args.train.resolve())
    if args.stage == "internals" or (args.stage == "all" and hasattr(method, "banks")):
        from internals import analyze

        analyze(directory, paths, args.folds, method, protocol)
    if args.stage in ("errors", "all"):
        from errors import analyze

        analyze(directory, paths, args.folds, protocol)
    if args.stage == "all":
        from feature_analysis import analyze

        analyze(paths, paths[0].parent, protocol, args.dtw_per_word)


if __name__ == "__main__":
    main()

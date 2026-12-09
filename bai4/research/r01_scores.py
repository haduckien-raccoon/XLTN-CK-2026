"""Cache DTW prototypes and scores for outer and nested calibration splits."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from common import digest, fingerprint, read_json, save_model, versions, write_csv, write_json, write_npz
import feature_analysis
from r01_inputs import FOLDS, add_inputs, inner_record, inputs, outer_record
import r01_prototypes as prototypes
from word_audio import WORD_IDS


def score_root(output, baseline, feature_id, calibration):
    calibration_manifest = read_json(calibration / "manifest.json")
    key = {
        "feature_id": feature_id, "baseline_run_id": read_json(baseline / "manifest.json")["run_id"],
        "calibration_id": calibration_manifest["id"],
        "code": {path.name: digest(path) for path in map(Path, (
            __file__, prototypes.__file__, feature_analysis.__file__,
        ))},
        "libraries": versions(("numba", "numpy", "scipy", "scikit-learn", "joblib")),
    }
    key_id = fingerprint(key)
    root = output / "r01" / "scores" / key_id[:20]
    write_json(root / "manifest.json", {"id": key_id, **key})
    return root


def load_distances(path, sources):
    memo = read_json(path / "manifest.json")
    if (memo["sources"] != sources or memo["scores_sha256"] != digest(path / "distances.npz")
            or memo["model_sha256"] != digest(path / "model.joblib")):
        raise ValueError(f"DTW artifacts failed integrity checks at {path}.")
    with np.load(path / "distances.npz", allow_pickle=False) as saved:
        return dict(saved)


def build_scores(path, record, sources, jobs):
    if (path / "manifest.json").exists():
        data = load_distances(path, sources)
        if not np.array_equal(data["filenames"], record["validation"]["file"]):
            raise ValueError("DTW scores have an unexpected file inventory.")
        print(f"{path.parent.name} {path.name} · reused DTW scores", flush=True)
        return
    print(f"{path.parent.name} {path.name} · building prototypes and distances", flush=True)
    start = perf_counter()
    model = prototypes.fit(record["train"], jobs)
    fit_seconds = perf_counter() - start
    validation = record["validation"]
    features = [validation["features"][i] for i in range(len(validation["file"]))]
    start = perf_counter()
    distances, votes = prototypes.score(model, features, jobs)
    score_seconds = perf_counter() - start
    if not all(x.shape == (len(features), len(WORD_IDS)) and np.isfinite(x).all()
               for x in distances.values()):
        raise ValueError("Invalid DTW comparison scores.")
    save_model(path / "model.joblib", model)
    write_npz(path / "distances.npz", **distances, **votes,
              filenames=np.asarray(validation["file"]), words=np.asarray(WORD_IDS))
    rows = [
        {"method": name, "word_id": word, "prototype": i + 1, "length_frames": len(proto.sequence),
         "source_wav": proto.source_file, "members": len(proto.member_files),
         "member_wavs": " ".join(proto.member_files)}
        for name, words in model["methods"].items()
        for word, group in zip(WORD_IDS, words, strict=True)
        for i, proto in enumerate(group)
    ]
    write_csv(path / "prototypes.csv", rows)
    write_json(path / "manifest.json", {
        "sources": sources, "scores_sha256": digest(path / "distances.npz"),
        "model_sha256": digest(path / "model.joblib"), "jobs": jobs,
        "fit_seconds": fit_seconds, "all_methods_score_seconds": score_seconds,
    })
    print(f"{path.parent.name} {path.name} · fit {fit_seconds:.1f}s, all DTW scoring {score_seconds:.1f}s", flush=True)


def sources_outer(hmm, feature_id, record):
    return {"baseline_scores_sha256": hmm, "feature_id": feature_id, "feature_signature": record["signature"],
            "train_speakers": sorted(set(record["train"]["speaker"]))}


def sources_inner(manifest):
    return {"baseline_scores_sha256": manifest["scores_sha256"], "features_sha256": manifest["features_sha256"],
            "train_speakers": manifest["train_speakers"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    parser.add_argument("--partition", choices=("outer", "inner", "both"), default="both")
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.folds)) != len(args.folds):
        parser.error("Use positive jobs and distinct folds.")
    protocol, baseline, paths, feature_id, calibration = inputs(args)
    root = score_root(args.output.resolve(), baseline, feature_id, calibration)
    print(f"R01 score cache · {root}", flush=True)
    for fold in args.folds:
        folder = root / f"fold{fold}"
        if args.partition != "inner":
            record, _, hmm = outer_record(paths[fold - 1], fold, feature_id, baseline)
            build_scores(folder / "outer", record, sources_outer(hmm, feature_id, record), args.jobs)
        if args.partition != "outer":
            record, _, memo = inner_record(calibration, fold)
            build_scores(folder / "inner", record, sources_inner(memo), args.jobs)

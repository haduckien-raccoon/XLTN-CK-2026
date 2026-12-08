"""Fit and reuse V12 checkpoints for strict, speaker-disjoint R03 stacking."""

import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter

from joblib import load
import numpy as np

from common import digest, fingerprint, read_json, save_model, write_json
from r01_inputs import FOLDS, add_inputs, inner_record
from r02_inputs import locations, read_inner_model
import v12
from word_audio import find_text_labels
from word_feature_cache import VALIDATION_SPEAKERS, _build
from word_v4 import prepare_v4


def next_group(fold):
    return fold % len(FOLDS) + 1


def model_key(groups):
    return "-".join(map(str, sorted(groups)))


def needed_models():
    pairs = list(combinations(FOLDS, 2))
    triples = sorted({tuple(sorted((fold, next_group(fold), target)))
                      for fold in FOLDS for target in FOLDS if target not in (fold, next_group(fold))})
    return pairs + triples


def setup(args):
    protocol, baseline, paths, feature_id, calibration, _, _, old_models = locations(args)
    key = {"baseline": read_json(baseline / "manifest.json")["run_id"], "feature_id": feature_id,
           "r02_models": old_models.name, "source": digest(Path(__file__)),
           "validation_speakers": list(VALIDATION_SPEAKERS)}
    root = args.output.resolve() / "r03" / "hmm" / fingerprint(key)[:20]
    write_json(root / "manifest.json", key)
    return protocol, baseline, paths, feature_id, calibration, old_models, root


def verify_train(record, excluded):
    held = set("".join(VALIDATION_SPEAKERS[group - 1] for group in excluded))
    available = set("ABCDEFGHIJKLMNOPQRST") - held
    train = record["train"]
    counts = {kind: int((train["copy_type"] == kind).sum()) for kind in ("orig", "speed0.9", "speed1.1", "noise")}
    if (set(train["speaker"]) != available or any(n != len(available) * 52 for n in counts.values())
            or not {row["donor_speaker"] for row in record["noise_audit"]} <= available):
        raise ValueError("R03 HMM training or donor speakers cross an exclusion boundary.")
    return sorted(available)


def pair_from_r02(groups):
    return next((fold for fold in FOLDS if set(groups) == {fold, next_group(fold)}), None) if len(groups) == 2 else None


def load_reuse(calibration, old_models, groups):
    old = pair_from_r02(groups)
    if old is None:
        raise ValueError("R02 reuse requested for an unknown speaker partition.")
    record, _, source = inner_record(calibration, old)
    model = read_inner_model(old_models / f"fold{old}", source)
    return record, model, source


def load_trained(root, calibration, old_models, groups):
    key = model_key(groups)
    target = root / key
    meta = read_json(target / "manifest.json")
    if meta["excluded_groups"] != sorted(groups):
        raise ValueError("Incorrect R03 HMM exclusion set in cache.")
    if meta["reused_r02"]:
        record, model, source = load_reuse(calibration, old_models, groups)
        stored = read_json(old_models / f"fold{meta['reused_r02']}" / "manifest.json")
        if (meta["features_sha256"] != source["features_sha256"]
                or meta["model_sha256"] != stored["artifacts"]["model.joblib"]):
            raise ValueError("Reused R02 identity differs from the R03 manifest.")
    else:
        feature, fitted = target / "features.joblib", target / "model.joblib"
        if digest(feature) != meta["features_sha256"] or digest(fitted) != meta["model_sha256"]:
            raise ValueError("R03 trained cache failed the integrity check.")
        record, model = load(feature), load(fitted)
    if verify_train(record, groups) != meta["train_speakers"]:
        raise ValueError("Invalid speaker list in R03 cached HMM.")
    return record, model, meta


def prepare(args):
    protocol, _, _, _, calibration, old_models, root = setup(args)
    corpus = None
    print(f"R03 HMM cache · {root}", flush=True)
    tasks = needed_models()
    # Rotate assignment so the expensive two-exclusion fits and lighter three-exclusion fits mix across workers.
    for i, groups in enumerate(tasks):
        if i % args.shards != args.shard:
            continue
        target = root / model_key(groups)
        if (target / "manifest.json").exists():
            load_trained(root, calibration, old_models, groups)
            continue
        reused = pair_from_r02(groups)
        start = perf_counter()
        if reused:
            record, _, source = load_reuse(calibration, old_models, groups)
            stored = read_json(old_models / f"fold{reused}" / "manifest.json")
            model_sha, feature_sha, seed_id = stored["artifacts"]["model.joblib"], source["features_sha256"], reused
        else:
            if corpus is None:
                recipe = v12.recipe(protocol)
                corpus = prepare_v4(args.train, find_text_labels(args.train), recipe)
            available = np.flatnonzero(~np.isin(corpus.speakers, list("".join(VALIDATION_SPEAKERS[g - 1] for g in groups))))
            seed_id = int("".join(map(str, groups)))
            record = _build(corpus, available, None, recipe, seed_id, root.name)
            verify_train(record, groups)
            print(f"HMM {target.name} · fitting with {len(available) // 52} speakers", flush=True)
            model = v12.fit(record["train"], protocol, args.jobs)
            save_model(target / "model.joblib", model)
            save_model(target / "features.joblib", {"train": record["train"], "noise_audit": record["noise_audit"]})
            model_sha, feature_sha = digest(target / "model.joblib"), digest(target / "features.joblib")
        write_json(target / "manifest.json", {"excluded_groups": list(groups), "train_speakers": verify_train(record, groups),
                                              "reused_r02": reused, "augmentation_seed_id": seed_id,
                                              "model_sha256": model_sha, "features_sha256": feature_sha,
                                              "seconds": perf_counter() - start})
        print(f"HMM {target.name} · ready · {'reused' if reused else 'fit'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.jobs < 1 or args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("Use positive jobs and valid shard indices.")
    prepare(args)

"""Đo nhiễu do seed trước khi thử F1, F3 và tổ hợp điểm."""

import argparse
from dataclasses import asdict
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from si_augment import Data
from si_common import TRAIN_DIR, source_manifest, write_bundle
from si_stack import _raw_scores
from si_v2.training import OUTPUT_DIR, V1_OUTPUT, cache_path, core_model, module_hash, nested_splits, seed_experts
from word_audio import find_text_labels
from si_frontend import apply_cmn


def seed_scores(data, directory, fold, expert):
    path = cache_path(directory, data, "seeds", module_hash("training.py"), module_hash("seeds.py"),
                      fold.fit, fold.heldout, fold.seed_id, asdict(expert))
    if path.is_file():
        return joblib.load(path)
    with threadpool_limits(limits=1):
        model = core_model(data, directory, fold, expert)["recognizer"]
        originals = data.originals(expert.config.frontend)[0]
        start = perf_counter()
        scores = []
        for i in fold.heldout:
            x = apply_cmn(originals[i], expert.config.frontend)
            scores.append(_raw_scores(model, model.scaler.transform(x)) / len(x))
        value = np.stack(scores), 1000 * (perf_counter() - start) / len(fold.heldout)
    write_bundle(path, value)
    print(f"F2 seed {expert.seed} · split {fold.seed_id} · "
          f"{np.count_nonzero(value[0].argmax(axis=1) + 1 == data.truth[fold.val_indices])}/{len(fold.heldout)}",
          flush=True)
    return value


def precompute(data, directory, jobs):
    from joblib import Parallel, delayed, parallel_config

    folds = [f for _, outer, inner in nested_splits(data) for f in (outer, *inner)]
    with threadpool_limits(limits=1):
        data.originals(seed_experts()[0].config.frontend)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        Parallel(n_jobs=jobs)(delayed(seed_scores)(data, directory, fold, expert)
                              for fold in folds for expert in seed_experts())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    data = Data.load(TRAIN_DIR, find_text_labels(TRAIN_DIR), V1_OUTPUT / "cache", source_manifest())
    precompute(data, OUTPUT_DIR, args.jobs)


if __name__ == "__main__":
    main()

"""Fit V10 on the inherited outer and strict cross-fit speaker partitions."""

import argparse
from pathlib import Path
from time import perf_counter

from joblib import load
import numpy as np

from common import LEGACY, digest, fingerprint, read_json, save_model, write_json
from r01_inputs import FOLDS, add_inputs
from r03_inputs import load_trained, model_key, needed_models, next_group, setup, verify_train
from word_audio import WORD_IDS
from word_feature_cache import sequences
from word_hmm import fit_recognizer
from word_v10 import Trial, state_counts
from word_v4 import _pack
import v12


TRIAL = Trial("R3", 2, "split", False)
EXPECTED = (200, 172, 180, 197, 166)


def weighted(part):
    return {**part, "features": _pack(sequences(part, "v4"))}


def scaled(model, part):
    return [model.scaler.transform(x) for x in sequences(part, "v4")]


class Inputs:
    def __init__(self, args):
        self.protocol, self.baseline, self.paths, self.feature_id, self.calibration, self.inner, self.r03 = setup(args)
        self.recipe = v12.recipe(self.protocol)
        key = {"dataset_features": self.feature_id, "donor_partitions": self.r03.name, "trial": TRIAL.name,
               "em": self.protocol["baseline"]["em"], "final_state": self.recipe.final_state,
               "files": {p.name: digest(p) for p in (Path(__file__), LEGACY / "word_v10.py",
                                                           LEGACY / "word_feature_cache.py", LEGACY / "word_hmm.py")}}
        self.root = args.output / "migration" / "v10" / fingerprint(key)[:20]
        write_json(self.root / "manifest.json", key)

    def train_record(self, excluded):
        if len(excluded) == 1:
            source = self.paths[excluded[0] - 1]
            record = load(source)
            checksum = digest(source)
        else:
            record, _, source = load_trained(self.r03, self.calibration, self.inner, excluded)
            checksum = source["features_sha256"]
        verify_train(record, excluded)
        return record["train"], checksum

    def validation(self, group):
        return load(self.paths[group - 1])["validation"]

    def checkpoint(self, excluded):
        return self.root / "checkpoints" / model_key(excluded)

    def model(self, excluded):
        target = self.checkpoint(excluded)
        path = target / "model.joblib"
        manifest = read_json(target / "fit.json")
        if sorted(excluded) != manifest["excluded"] or digest(path) != manifest["sha256"]:
            raise ValueError("V10 fit provenance mismatch.")
        return load(path)

    def fit(self, excluded, jobs):
        target = self.checkpoint(excluded)
        if (target / "fit.json").exists():
            return
        train, checksum = self.train_record(excluded)
        print(f"V10 · excluding {model_key(excluded)} · fit {len(set(train['speaker']))} speakers", flush=True)
        start = perf_counter()
        model = fit_recognizer(sequences(train, "v4"), train["word_id"], self.recipe.hmm, self.recipe.em,
                               states_by_word={word: state["n_states"] for word, state in state_counts(train, TRIAL.rule).items()},
                               mix_init=TRIAL.mix_init, transition_by_length=TRIAL.transition_by_length, jobs=jobs)
        model.require_final_state = self.recipe.final_state
        verification = None
        if len(excluded) == 1:
            fold = excluded[0]
            val = self.validation(fold)
            scores = model.score_both(sequences(val, "v4"))[int(model.require_final_state)]
            verification = int((np.asarray(WORD_IDS)[scores.argmax(1)] == val["word_id"]).sum())
            if verification != EXPECTED[fold - 1]:
                raise ValueError(f"V10 fold {fold} got {verification}, expected notebook {EXPECTED[fold-1]}.")
        path = target / "model.joblib"
        save_model(path, model)
        write_json(target / "fit.json", {"excluded": sorted(excluded), "features_sha256": checksum,
                                          "sha256": digest(path), "train_speakers": sorted(set(train["speaker"])),
                                          "seconds": perf_counter() - start, "notebook_correct": verification})
        print(f"V10 · {model_key(excluded)} · ready · {verification if verification is not None else 'OOF'}", flush=True)


def anchor_keys(tier):
    outer = [(fold,) for fold in FOLDS]
    inner = [tuple(sorted((fold, next_group(fold)))) for fold in FOLDS]
    return outer + inner + ([k for k in needed_models() if k not in inner] if tier == "all" else [])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--tier", choices=("core", "all"), default="all")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use positive jobs.")
    inputs = Inputs(args)
    print(f"V10 · {inputs.root}", flush=True)
    for key in anchor_keys(args.tier):
        inputs.fit(key, args.jobs)

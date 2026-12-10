"""Retrain all V12 banks with genuine pre-delta weighted CMN at strength 0.5."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from joblib import load
import numpy as np
import torch

from common import HERE, LEGACY, digest, fingerprint, inference_part, read_json, save_model, write_csv, write_json, write_npz
from r01_inputs import FOLDS, add_inputs
from r04_engine import BankedHMM
from r05 import metrics
from r05_inputs import PROTOCOLS, get, parameters, path_for, prepare_query, score_sequences
from run import prepare
import v12
from word_audio import find_text_labels
from word_feature_cache import VALIDATION_SPEAKERS, _build
from word_v4 import prepare_v4
from word_v12 import fit_clusters


def evaluate(args):
    baseline = read_json(HERE / "protocol.json")
    protocol = deepcopy(baseline)
    protocol["feature"]["wcmn_strength"] = .5
    paths, input_id = prepare(args.train, args.output, baseline)
    scores = args.output / "r05" / "inputs" / read_json(args.r05 / "manifest.json")["input_cache"]
    if read_json(scores / "manifest.json")["features"] != input_id:
        raise ValueError("M01 must match the frozen R05 corpus.")
    key = {"input": input_id, "protocol": protocol, "r05_scores": scores.name, "device": args.device,
           "code": {x.name: digest(x) for x in (Path(__file__), LEGACY / "word_audio.py", LEGACY / "word_feature_cache.py")}}
    output = args.output / "migration" / "m01" / fingerprint(key)[:20]
    write_json(output / "manifest.json", key)
    print(f"M01 · {output}", flush=True)
    recipe = v12.recipe(protocol)
    corpus = None
    all_scores, by_fold = [], []
    for fold in sorted(args.folds):
        folder = output / f"fold{fold}"
        result_file = folder / "scores.npz"
        if result_file.is_file():
            with np.load(result_file, allow_pickle=False) as stored:
                block = dict(stored)
        else:
            if corpus is None:
                corpus = prepare_v4(args.train, find_text_labels(args.train), recipe)
            held = np.isin(corpus.speakers, list(VALIDATION_SPEAKERS[fold - 1]))
            record = _build(corpus, np.flatnonzero(~held), np.flatnonzero(held), recipe, fold, fingerprint(key))
            former = load(paths[fold - 1])
            for section in ("train", "validation"):
                new, old = record[section], former[section]
                if not all(np.array_equal(new[k], old[k]) for k in ("file", "word_id", "speaker", "copy_type")):
                    raise ValueError("M01 changed samples, splits or augmentation order.")
                if not np.array_equal(new["features"].boundaries, old["features"].boundaries):
                    raise ValueError("M01 unexpectedly changed VAD or frame counts.")
            if record["noise_audit"] != former["noise_audit"]:
                raise ValueError("M01 changed the noise augmentation recipe.")
            if np.array_equal(record["train"]["features"].samples, former["train"]["features"].samples):
                raise ValueError("Weighted CMN produced no feature change.")
            del former
            checkpoint = folder / "model.joblib"
            if checkpoint.is_file():
                fitted = load(checkpoint)
            else:
                print(f"M01 fold{fold} · fitting new scaler and HMM banks", flush=True)
                start = perf_counter()
                model = v12.fit(record["train"], protocol, args.jobs)
                fitted = {"model": model, "feature_config": recipe.features, "seconds": perf_counter() - start}
                save_model(checkpoint, fitted)
            model = fitted["model"]
            engine = BankedHMM(parameters(model), "M0", device=args.device, dtype=torch.float32)
            prior = get(path_for(scores, (), fold))
            val = record["validation"]
            if not np.array_equal(prior["file_id"], val["file"]):
                raise ValueError("M01 evaluation WAV order differs from V12-D1.")
            clusters = fit_clusters(record["train"], protocol["baseline"]["map"]["k"])
            block = {k: prior[k] for k in ("truth", "speaker", "file_id")}
            for mode in PROTOCOLS:
                x, _ = prepare_query(inference_part(val), model, clusters, mode, prior["arrival"])
                block[mode] = score_sequences(engine, x).max(1)
                block[f"{mode}_base"] = prior[f"{mode}_scores"].max(1)
            write_json(folder / "fit.json", {"seconds": fitted["seconds"], "model_sha256": digest(checkpoint),
                                              "wcmn_strength": recipe.features.wcmn_strength, "train_wavs": len(record["train"]["file"])})
            write_npz(result_file, **block)
        all_scores.append(block)
        for mode in PROTOCOLS:
            a = metrics(block[mode], block["truth"], block[f"{mode}_base"].argmax(1) + 1, block["speaker"])
            by_fold.append({"fold": fold, "protocol": mode, **a})
        print(f"M01 fold{fold} · " + " · ".join(f"{r['protocol']} {r['correct']}" for r in by_fold[-3:]), flush=True)
    full = {k: np.concatenate([view[k] for view in all_scores]) for k in all_scores[0]}
    summary = []
    for mode in PROTOCOLS:
        old = full[f"{mode}_base"].argmax(1) + 1
        for method, results in (("V12-D1", full[f"{mode}_base"]), ("M01", full[mode])):
            summary.append({"protocol": mode, "method": method, **metrics(results, full["truth"], old, full["speaker"])})
    write_csv(output / "summary.csv", summary)
    write_csv(output / "by_fold.csv", by_fold)
    write_npz(output / "scores.npz", **full)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--r05", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    args = parser.parse_args()
    if args.jobs < 1 or len(args.folds) != len(set(args.folds)):
        parser.error("Use positive jobs and distinct folds.")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    evaluate(args)

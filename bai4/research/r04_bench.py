"""Verify saved R04 models and measure three-bank scoring time from scaled MFCC."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score
import torch

from common import read_json, write_csv
from r01_inputs import FOLDS, add_inputs
from r04_data import partition, prepared_validation, resolve
from r04_engine import BankedHMM
from r04_train import bank_scores, decisions


def benchmark(args):
    resolved = resolve(args)
    root = args.run.resolve()
    info = read_json(root / "manifest.json")
    if info["baseline"] != read_json(resolved[1] / "manifest.json")["run_id"] or info["folds"] != list(FOLDS):
        raise ValueError("Benchmark requires a complete R04 run using the selected baseline.")
    device = torch.device(args.device)
    rows = []
    for fold in FOLDS:
        record, _, inherited, arrays, _ = partition(resolved, fold, False)
        valid = prepared_validation(record, inherited, device, torch.float32)
        target = root / f"fold{fold}" / "outer"
        with np.load(target / "scores.npz", allow_pickle=False) as cache:
            for name in ("M0", "MMI-selected", "D1-CE"):
                path = target / f"{name}.pt"
                model = BankedHMM(arrays, "M0", dtype=torch.float32, device=device)
                if name != "M0":
                    saved = torch.load(path, weights_only=True, map_location=device)
                    if saved["format"] != "r04-v12-pytorch-v1":
                        raise ValueError("Unknown R04 model format.")
                    model.load_state_dict(saved["state_dict"])
                model.verify()
                expected = decisions(cache[name])
                output = bank_scores(model, valid)
                if not np.array_equal(decisions(output), expected):
                    raise ValueError(f"Reloaded {name} fold {fold} changed a label.")
                times = []
                for _ in range(3):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    start = perf_counter()
                    bank_scores(model, valid)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    times.append((perf_counter()-start)*1000/len(valid.sizes))
                baseline = resolved[1] / f"fold{fold}" / "model.joblib"
                rows.append({"fold": fold, "mode": name, "ms_per_wav": float(np.median(times)),
                             "bytes": (baseline if name == "M0" else path).stat().st_size})
    write_csv(root / "inference_by_fold.csv", rows)
    write_csv(root / "inference.csv", [
        {"mode": name, "mean_ms_per_wav": float(np.mean([r["ms_per_wav"] for r in rows if r["mode"] == name])),
         "mean_bytes": float(np.mean([r["bytes"] for r in rows if r["mode"] == name]))}
        for name in ("M0", "MMI-selected", "D1-CE")
    ])
    with np.load(root / "predictions.npz", allow_pickle=False) as prediction:
        truth = prediction["truth"]
        write_csv(root / "macro_f1.csv", [
            {"mode": name, "macro_f1": float(f1_score(truth, prediction[name], labels=np.arange(1,53),
                                                      average="macro", zero_division=0))}
            for name in prediction.files if name not in ("truth","speaker","filenames")
        ])
    print(f"Verified all read-back labels · {root/'inference.csv'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--r03", type=Path)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.output = args.output.resolve()
    torch.set_num_threads(args.jobs)
    torch.set_float32_matmul_precision("highest")
    benchmark(args)

"""So sánh log-energy và chuẩn hóa cepstrum trong Bài 4 V2."""

import csv
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from train import prepare
from word_audio import FeatureConfig, N_MFCC
from word_evaluation import export_evaluation, write_csv
from word_hmm import N_FOLDS, SEED, cross_validate
from word_v1 import HMM_V1

VARIANTS = {
    "V1": "MFCC với C0",
    "V2-E": "Thay C0 bằng log-energy",
    "V2-C": "Giữ C0, chuẩn hóa cepstrum có trọng số",
    "V2-EC": "Kết hợp log-energy và chuẩn hóa",
}


def _cached_v1(data, train_dir, baseline_dir, config):
    """Dùng lại dự đoán V1 khi cấu hình và danh sách WAV khớp."""
    prediction_path = baseline_dir / "validation_predictions.csv"
    summary_path = baseline_dir / "validation_summary.json"
    if not prediction_path.is_file() or not summary_path.is_file():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    recorded = {**asdict(FeatureConfig()), **summary["feature_config"]}
    expected = {"n_mfcc": N_MFCC, **asdict(HMM_V1)}
    if (recorded != asdict(config) or summary["seed"] != SEED
            or any(summary["validation"][key] != value for key, value in expected.items())):
        return None
    with prediction_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    by_file = {row["file"].replace("\\", "/"): row for row in rows}
    paths, speakers, word_ids, labels, _ = data
    names = [path.relative_to(train_dir).as_posix() for path in paths]
    if len(rows) != len(by_file) or set(by_file) != set(names):
        return None
    ordered = [by_file[name] for name in names]
    if any(row["speaker"] != speaker or int(row["true_id"]) != word
           or row["true_label"] != labels[word]
           for row, speaker, word in zip(ordered, speakers, word_ids, strict=True)):
        return None
    print(f"V1 · dùng lại dự đoán của {len(ordered)} WAV cùng cấu hình.", flush=True)
    return (np.array([int(row["predicted_id"]) for row in ordered]),
            np.array([int(row["fold"]) for row in ordered]))


def _metrics(truth, v1, prediction, mask):
    old = (v1 == truth)[mask]
    new = (prediction == truth)[mask]
    return {
        "total": int(mask.sum()), "v1_correct": int(old.sum()), "correct": int(new.sum()),
        "v1_accuracy_pct": 100 * old.mean(), "accuracy_pct": 100 * new.mean(),
        "delta_pp": 100 * (new.mean() - old.mean()),
        "fixed": int((~old & new).sum()), "regressed": int((old & ~new).sum()),
    }


def validate_v2(train_dir, text_labels, baseline_dir, output_dir, jobs=5):
    base = FeatureConfig(adaptive_vad=True)
    configs = {
        "V1": base,
        "V2-E": replace(base, use_log_energy=True),
        "V2-C": replace(base, wcmn_strength=0.5),
        "V2-EC": replace(base, use_log_energy=True, wcmn_strength=0.5),
    }
    runs = {}
    for variant, config in configs.items():
        print(f"\n{variant} · {VARIANTS[variant]}", flush=True)
        data = prepare(train_dir, text_labels, config)
        result = _cached_v1(data, train_dir, baseline_dir, config) if variant == "V1" else None
        if result is None:
            _, _, predicted, folds = cross_validate(
                data[-1], data[2], data[1],
                n_states=(HMM_V1.n_states,), n_mixes=(HMM_V1.n_mixes,), jobs=jobs,
            )
        else:
            predicted, folds = result
        runs[variant] = data, predicted, folds

    truth = np.asarray(runs["V1"][0][2])
    v1, folds = runs["V1"][1:]
    all_files = np.ones(len(truth), dtype=bool)
    candidates = []
    for variant, (_, predicted, candidate_folds) in runs.items():
        if not np.array_equal(folds, candidate_folds):
            raise ValueError(f"{variant} và V1 phải dùng cùng fold cho từng WAV.")
        candidates.append({
            "variant": variant, "features": VARIANTS[variant],
            **_metrics(truth, v1, predicted, all_files),
        })
    # Thứ tự thử ưu tiên giữ V1 nếu số dự đoán đúng bằng nhau.
    winner = max(candidates, key=lambda row: row["correct"])["variant"]
    data, selected, _ = runs[winner]
    paths, speakers, _, labels, _ = data
    rel_paths = [path.relative_to(train_dir) for path in paths]
    speakers = np.asarray(speakers)

    fold_rows = []
    for fold in range(1, N_FOLDS + 1):
        mask = folds == fold
        row = {"fold": fold, "speakers": " ".join(sorted(set(speakers[mask]))),
               "total": int(mask.sum())}
        for variant, (_, predicted, _) in runs.items():
            row[variant] = 100 * (predicted[mask] == truth[mask]).mean()
        fold_rows.append(row)

    tables = {
        "candidates": candidates,
        "by_fold": fold_rows,
        "by_speaker": [
            {"speaker": speaker, **_metrics(truth, v1, selected, speakers == speaker)}
            for speaker in sorted(set(speakers))
        ],
        "by_word": [
            {"word_id": f"{word:02d}", "word": label, **_metrics(truth, v1, selected, truth == word)}
            for word, label in labels.items()
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output_dir / f"validation_{name}.csv", rows)
    write_csv(output_dir / "validation_all_predictions.csv", [
        {
            "file": path.as_posix(), "speaker": speaker, "fold": int(fold),
            "true_id": f"{word:02d}", "true_label": labels[word],
            **{variant: labels[runs[variant][1][i]] for variant in configs},
        }
        for i, (path, speaker, fold, word) in enumerate(zip(rel_paths, speakers, folds, truth, strict=True))
    ])
    export_evaluation(
        output_dir, rel_paths, list(zip(speakers, truth, strict=True)), selected, labels,
        "validation", folds=folds,
    )
    summary = {
        "seed": SEED, "n_folds": N_FOLDS, "n_mfcc": N_MFCC, "hmm": asdict(HMM_V1),
        "selected": winner, "feature_config": asdict(configs[winner]), "candidates": candidates,
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return winner, configs[winner], data, tables


def refit_em_summary(recognizer, labels):
    rows = []
    for word, model in recognizer.models.items():
        history = list(model.monitor_.history)
        rows.append({
            "word_id": f"{word:02d}", "word": labels[word], "iterations": len(history),
            "first_ll": history[0], "last_ll": history[-1], "ll_gain": history[-1] - history[0],
        })
    return rows

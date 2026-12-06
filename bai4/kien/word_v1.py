"""Thực nghiệm V1 và đối chiếu theo từng WAV với mô hình V0."""

import csv
from dataclasses import asdict
import json
from os.path import relpath
from pathlib import Path
import statistics

from threadpoolctl import threadpool_limits

from train import prepare
from word_audio import (
    FeatureConfig, N_MFCC, extract_features_with_segmentation, read_text_labels, training_records,
)
from word_evaluation import export_evaluation, write_csv
from word_hmm import HMMConfig, SEED, cross_validate

HMM_V1 = HMMConfig(n_states=7, n_mixes=3)


def prepare_v1(train_dir, text_labels, config, output_dir):
    """Trích đặc trưng và ghi lại biên cắt để kiểm tra từng bản thu."""
    labels = read_text_labels(text_labels)
    records = training_records(train_dir)
    paths, speakers, word_ids = zip(*records, strict=True)
    features, segmentation = [], []
    with threadpool_limits(limits=1):
        for path, speaker, word in records:
            sequence, segment = extract_features_with_segmentation(path, config)
            features.append(sequence)
            scale = 1000 / config.sample_rate
            v0_ms = (segment.v0_stop - segment.v0_start) * scale
            v1_ms = (segment.stop - segment.start) * scale
            segmentation.append({
                "file": path.relative_to(train_dir).as_posix(),
                "speaker": speaker, "word": labels[word],
                "recording_ms": segment.total_samples * scale,
                "v0_start_ms": segment.v0_start * scale, "v0_stop_ms": segment.v0_stop * scale,
                "v1_start_ms": segment.start * scale, "v1_stop_ms": segment.stop * scale,
                "v0_duration_ms": v0_ms, "v1_duration_ms": v1_ms,
                "removed_ms_vs_v0": v0_ms - v1_ms,
                "v1_fallback": int(segment.used_fallback), "mfcc_frames": len(sequence),
            })

    by_speaker = []
    for speaker in sorted(set(speakers)):
        group = [row for row in segmentation if row["speaker"] == speaker]
        by_speaker.append({
            "speaker": speaker, "total": len(group),
            "median_recording_ms": statistics.median(row["recording_ms"] for row in group),
            "median_v0_duration_ms": statistics.median(row["v0_duration_ms"] for row in group),
            "median_v1_duration_ms": statistics.median(row["v1_duration_ms"] for row in group),
            "fallback_count": sum(row["v1_fallback"] for row in group),
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "segmentation_by_file.csv", segmentation)
    write_csv(output_dir / "segmentation_by_speaker.csv", by_speaker)
    print(f"{len(paths)} WAV, {len(set(speakers))} người nói, "
          f"{sum(row['v1_fallback'] for row in segmentation)} lần dùng biên cắt V0.", flush=True)
    return (paths, speakers, word_ids, labels, features), by_speaker


def _validate(data, train_dir, output_dir, split, jobs):
    paths, speakers, word_ids, labels, features = data
    _, rows, predictions, folds = cross_validate(
        features, word_ids, speakers,
        n_states=(HMM_V1.n_states,), n_mixes=(HMM_V1.n_mixes,), jobs=jobs,
    )
    export_evaluation(
        output_dir, [path.relative_to(train_dir) for path in paths],
        list(zip(speakers, word_ids, strict=True)), predictions, labels, split, folds=folds,
    )
    return rows[0]


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _baseline_path(train_dir, text_labels, baseline_dir, output_dir, jobs):
    prediction_path = baseline_dir / "validation_predictions.csv"
    summary_path = baseline_dir / "validation_summary.json"
    if prediction_path.is_file() and summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        model = summary.get("best", {})
        expected = {"n_mfcc": N_MFCC, **asdict(HMM_V1)}
        if all(model.get(key) == value for key, value in expected.items()) and summary.get("seed") == SEED:
            return prediction_path

    print("Chạy lại V0 (7 trạng thái, 3 Gauss) để tạo mốc đối chiếu.", flush=True)
    _validate(prepare(train_dir, text_labels, FeatureConfig()),
              train_dir, output_dir, "v0_reference", jobs)
    return output_dir / "v0_reference_predictions.csv"


def _pairs(path_v0, path_v1):
    v0 = {row["file"].replace("\\", "/"): row for row in _read_csv(path_v0)}
    v1 = _read_csv(path_v1)
    keys = {row["file"].replace("\\", "/") for row in v1}
    if len(v1) != len(keys) or keys != set(v0):
        raise ValueError("V0 và V1 phải chấm cùng danh sách WAV.")
    pairs = []
    for current in v1:
        filename = current["file"].replace("\\", "/")
        baseline = v0[filename]
        for field in ("speaker", "fold", "true_id", "true_label"):
            if baseline[field] != current[field]:
                raise ValueError(f"V0 và V1 lệch {field} ở {filename}.")
        pairs.append({
            "file": filename, "speaker": current["speaker"], "fold": int(current["fold"]),
            "true_id": current["true_id"], "true_label": current["true_label"],
            "v0_predicted": baseline["predicted_label"],
            "v1_predicted": current["predicted_label"],
            "v0_correct": int(baseline["correct"]), "v1_correct": int(current["correct"]),
        })
    return pairs


def _paired_metrics(pairs):
    count = len(pairs)
    correct_v0 = sum(row["v0_correct"] for row in pairs)
    correct_v1 = sum(row["v1_correct"] for row in pairs)
    return {
        "total": count, "v0_correct": correct_v0, "v1_correct": correct_v1,
        "v0_accuracy_pct": 100 * correct_v0 / count, "v1_accuracy_pct": 100 * correct_v1 / count,
        "delta_pp": 100 * (correct_v1 - correct_v0) / count,
        "fixed": sum(row["v1_correct"] > row["v0_correct"] for row in pairs),
        "regressed": sum(row["v1_correct"] < row["v0_correct"] for row in pairs),
    }


def _group_metrics(pairs, key, extra_field=None):
    results = []
    for value in sorted({row[key] for row in pairs}):
        group = [row for row in pairs if row[key] == value]
        record = {key: value}
        if extra_field:
            record[extra_field] = group[0][extra_field]
        if key == "fold":
            record["speakers"] = " ".join(sorted({row["speaker"] for row in group}))
        results.append({**record, **_paired_metrics(group)})
    return results


def validate_v1(data, train_dir, text_labels, feature_config, baseline_dir, output_dir, jobs=5):
    baseline = _baseline_path(train_dir, text_labels, baseline_dir, output_dir, jobs)
    validation = _validate(data, train_dir, output_dir, "validation", jobs)
    pairs = _pairs(baseline, output_dir / "validation_predictions.csv")
    tables = {
        "overall": [_paired_metrics(pairs)],
        "by_fold": _group_metrics(pairs, "fold"),
        "by_speaker": _group_metrics(pairs, "speaker", "fold"),
        "by_word": _group_metrics(pairs, "true_id", "true_label"),
    }
    for name, rows in tables.items():
        write_csv(output_dir / f"comparison_{name}.csv", rows)
    write_csv(output_dir / "comparison_by_file.csv", pairs)
    summary = {
        "seed": SEED, "feature_config": asdict(feature_config),
        "baseline_predictions": relpath(baseline, start=output_dir),
        "validation": validation, "comparison": tables["overall"][0],
        "folds": [row["speakers"].split() for row in tables["by_fold"]],
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return tables

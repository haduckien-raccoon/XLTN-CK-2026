"""Chạy Bài 4 từ dòng lệnh hoặc gọi từng bước từ train.ipynb."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from word_audio import (
    FeatureConfig, OUTPUT_DIR, TRAIN_DIR, extract_features, find_text_labels,
    read_text_labels, training_records,
)
from word_evaluation import export_em_history, export_evaluation, write_csv
from word_hmm import (
    N_FOLDS, N_MIXES, N_STATES, SEED, cross_validate, fit_recognizer, save_model,
)


def prepare(train_dir, text_labels, feature_config):
    labels = read_text_labels(text_labels)
    paths, speakers, word_ids = zip(*training_records(train_dir), strict=True)
    with threadpool_limits(limits=1):
        features = [extract_features(path, feature_config) for path in paths]
    print(f"{len(paths)} WAV · {len(set(speakers))} người nói · {len(labels)} từ · "
          f"{min(map(len, features))}–{max(map(len, features))} khung/tệp", flush=True)
    return paths, speakers, word_ids, labels, features


def validate(data, train_dir, output_dir, jobs=5):
    paths, speakers, word_ids, labels, features = data
    best, rows, predictions, fold_ids = cross_validate(features, word_ids, speakers, jobs=jobs)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "validation_grid.csv", rows)
    export_evaluation(
        output_dir, [p.relative_to(train_dir) for p in paths],
        list(zip(speakers, word_ids, strict=True)), predictions, labels, "validation", folds=fold_ids,
    )
    validation_speakers = [
        sorted({speaker for speaker, fold_id in zip(speakers, fold_ids, strict=True) if fold_id == fold})
        for fold in range(1, N_FOLDS + 1)
    ]
    summary = {"seed": SEED, "folds": validation_speakers, "best": rows[0]}
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return best, rows, summary


def refit(data, feature_config, best, output_dir):
    _, _, word_ids, labels, features = data
    recognizer = fit_recognizer(features, word_ids, best)
    export_em_history(output_dir, recognizer, labels)
    save_model(output_dir / "model.joblib", recognizer, labels, feature_config, best)
    print(f"Đã lưu 52 HMM tại {output_dir / 'model.joblib'} · {asdict(best)}", flush=True)
    return recognizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--text-labels", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--jobs", type=int, default=5, help="Số tiến trình chạy cấu hình validation.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs phải >= 1")
    print(f"Grid nStates={N_STATES} nMixes={N_MIXES} · {N_FOLDS} fold", flush=True)
    config = FeatureConfig()
    label_path = args.text_labels or find_text_labels(args.train_dir)
    data = prepare(args.train_dir, label_path, config)
    best, _, _ = validate(data, args.train_dir, args.output_dir, jobs=args.jobs)
    refit(data, config, best, args.output_dir)


if __name__ == "__main__":
    main()

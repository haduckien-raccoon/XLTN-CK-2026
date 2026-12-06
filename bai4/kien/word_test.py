"""Nạp mô hình Bài 4, dự đoán từng WAV và chấm theo tên tệp của giảng viên."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from word_audio import OUTPUT_DIR, TEST_DIR, extract_features, filename_label, wav_paths
from word_evaluation import export_evaluation
from word_hmm import load_model


def recognize(test_dir, model_path):
    paths = wav_paths(test_dir)
    recognizer, labels, config = load_model(model_path)
    with threadpool_limits(limits=1):
        if recognizer.normalization is None:
            features = [extract_features(path, config) for path in paths]
            predictions = recognizer.predict(features)
        else:
            from word_v11 import recognize_v11_features

            predictions = recognize_v11_features(paths, recognizer, config)
    return paths, predictions, labels


def evaluate(test_dir, output_dir, paths, predictions, labels):
    # Chỉ đọc mã từ trong tên sau khi dự đoán bằng chuỗi MFCC.
    reference = [filename_label(path) for path in paths]
    return export_evaluation(
        output_dir, [p.relative_to(test_dir) for p in paths], reference,
        predictions, labels, "test",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--model", type=Path, default=OUTPUT_DIR / "model.joblib")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    evaluate(args.test_dir, args.output_dir, *recognize(args.test_dir, args.model))


if __name__ == "__main__":
    main()

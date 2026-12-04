"""Kiểm thử mô hình đã lưu và xuất số liệu Bài 3."""

from csv import DictWriter, writer
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from vowel_audio import LABELS, extract_features, labeled_recordings, wav_paths


def evaluate(model_path: Path, test_dir: Path, output_dir: Path):
    bundle = joblib.load(model_path)
    recognizer = bundle["recognizer"]
    feature_config = bundle["feature_config"]
    paths = wav_paths(test_dir)
    predictions = [LABELS[recognizer.scores(extract_features(path, feature_config)).argmax()] for path in paths]

    # Nhãn từ tên tệp chỉ dùng để chấm sau khi đã tính dự đoán.
    records = labeled_recordings(test_dir, paths)
    speakers = {record.speaker for record in records}
    overlap = speakers.intersection(bundle["train_speakers"])
    if overlap:
        raise ValueError(f"Người nói trùng giữa train và test: {', '.join(sorted(overlap))}")

    rows = [
        {
            "tep": record.path.relative_to(test_dir).as_posix(),
            "nguoi_noi": record.speaker,
            "nhan_dung": record.label,
            "nhan_du_doan": predicted,
            "ket_qua": "Đúng" if predicted == record.label else "Sai",
        }
        for record, predicted in zip(records, predictions, strict=True)
    ]
    matrix = confusion_matrix([record.label for record in records], predictions, labels=LABELS)

    output_dir.mkdir(exist_ok=True)
    predictions_path = output_dir / "du_doan_hmm.csv"
    with predictions_path.open("w", encoding="utf-8-sig", newline="") as file:
        table = DictWriter(file, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    with (output_dir / "ma_tran_nham_lan_hmm.csv").open("w", encoding="utf-8-sig", newline="") as file:
        table = writer(file)
        table.writerow(["Nhãn đúng / Nhãn dự đoán", *LABELS])
        table.writerows([label, *row] for label, row in zip(LABELS, matrix, strict=True))

    config = recognizer.config
    print(f"{config.feature_dim} chiều MFCC · {config.n_states} trạng thái · {config.n_mixes} thành phần Gauss")
    print(f"{len(speakers)} người nói test · {matrix.trace()}/{len(paths)} tệp đúng "
          f"({100 * matrix.trace() / len(paths):.2f}%)")
    print(f"Dự đoán từng tệp: {predictions_path}")
    plot_confusion(matrix, output_dir)


def plot_confusion(matrix: np.ndarray, output_dir: Path):
    diagonal = matrix.diagonal()
    wrong_pairs = matrix.copy()
    np.fill_diagonal(wrong_pairs, 0)
    row_errors = wrong_pairs.sum(axis=1)
    top_correct = np.flatnonzero((diagonal == diagonal.max()) & (diagonal > 0))
    top_wrong = np.flatnonzero((row_errors == row_errors.max()) & (row_errors > 0))
    top_pairs = np.argwhere((wrong_pairs == wrong_pairs.max()) & (wrong_pairs > 0))

    fig, ax = plt.subplots(figsize=(6, 5.2), layout="constrained")
    ax.imshow(np.zeros_like(matrix), cmap="Greys", vmin=0, vmax=1)
    for i in top_correct:
        ax.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, color="#b7dfca"))
    for i, j in top_pairs:
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#f7d59d"))
    for i in top_wrong:
        ax.add_patch(plt.Rectangle((-.49, i - .48), 4.98, .96, fill=False, edgecolor="#ad4939", lw=2))
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="#172b43")

    labels = [f"/{label}/" for label in LABELS]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    grid_lines = np.arange(-.5, len(labels), 1)
    ax.set_xticks(grid_lines, minor=True)
    ax.set_yticks(grid_lines, minor=True)
    ax.grid(which="minor", color="#ccd5df")
    ax.tick_params(which="both", length=0)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set(xlabel="Nhãn dự đoán", ylabel="Nhãn đúng", title="Ma trận nhầm lẫn · GMM-HMM")
    fig.savefig(output_dir / "ma_tran_nham_lan_hmm.png", dpi=160)
    plt.show()
    plt.close(fig)

    for i in top_correct:
        print(f"Đúng nhiều nhất: {labels[i]} ({diagonal[i]}/{matrix[i].sum()} tệp).")
    for i in top_wrong:
        print(f"Sai nhiều nhất theo nhãn đúng: {labels[i]} ({row_errors[i]}/{matrix[i].sum()} tệp).")
    for i, j in top_pairs:
        print(f"Cặp nhầm nhiều nhất: {labels[i]} → {labels[j]} ({matrix[i, j]} lần).")

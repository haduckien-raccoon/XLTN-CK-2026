"""Xuất dự đoán, ma trận nhầm lẫn và diễn biến log-likelihood."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label_text(word_id, labels):
    return f"{word_id:02d} · {labels[word_id]}"


def export_evaluation(directory, paths, reference, predicted, labels, split, folds=None):
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (path, (speaker, truth), prediction) in enumerate(zip(paths, reference, predicted, strict=True)):
        row = {
            "file": str(path), "speaker": speaker,
            "true_id": f"{truth:02d}", "true_label": labels[truth],
            "predicted_id": f"{prediction:02d}", "predicted_label": labels[prediction],
            "correct": int(truth == prediction),
        }
        if folds is not None:
            row["fold"] = int(folds[i])
        rows.append(row)
    write_csv(directory / f"{split}_predictions.csv", rows)

    ordered_ids = list(labels)
    names = [label_text(word, labels) for word in ordered_ids]
    matrix = confusion_matrix([word for _, word in reference], predicted, labels=ordered_ids)
    write_csv(directory / f"{split}_confusion.csv", [
        {"true_label": name, **dict(zip(names, counts, strict=True))}
        for name, counts in zip(names, matrix, strict=True)
    ])
    _plot_confusion(directory / f"{split}_confusion.png", matrix, names, split)

    accuracy = 100 * np.trace(matrix) / matrix.sum()
    print(f"{split}: {accuracy:.2f}% ({np.trace(matrix)}/{matrix.sum()})")
    return matrix


def _plot_confusion(path, matrix, names, split):
    figure, axis = plt.subplots(figsize=(15, 14), layout="constrained")
    image = axis.imshow(matrix, cmap="Blues", vmin=0)
    indexes = np.arange(len(names))
    axis.set_xticks(indexes, names, rotation=90, fontsize=8)
    axis.set_yticks(indexes, names, fontsize=8)
    axis.set(xlabel="Nhãn dự đoán", ylabel="Nhãn đúng",
             title=f"{split.capitalize()} · Ma trận nhầm lẫn theo số lượt nhận dạng")
    figure.colorbar(image, ax=axis, shrink=0.65, label="Số tệp")
    diagonal_max = np.diag(matrix).max()
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    error_max = errors.max()
    for row, col in zip(*np.nonzero(matrix), strict=True):
        count = matrix[row, col]
        axis.text(col, row, str(count), ha="center", va="center", fontsize=7,
                  color="white" if count > matrix.max() * 0.55 else "#102537")
        if (row == col and count == diagonal_max) or (row != col and count == error_max):
            color = "#00865a" if row == col else "#ce5200"
            axis.add_patch(plt.Rectangle((col - .49, row - .49), .98, .98,
                                         fill=False, edgecolor=color, linewidth=1.1))
    figure.savefig(path, dpi=170)
    plt.close(figure)


def export_em_history(directory, recognizer, labels):
    figure, axes = plt.subplots(7, 8, figsize=(18, 14), layout="constrained")
    rows = []
    for axis, (word, model) in zip(axes.flat, recognizer.models.items()):
        history = list(model.monitor_.history)
        iterations = range(1, len(history) + 1)
        axis.plot(iterations, history, color="#196780", linewidth=1.4)
        axis.set_title(label_text(word, labels), fontsize=10)
        axis.tick_params(labelsize=8)
        axis.grid(alpha=0.25)
        for iteration, value in enumerate(history, 1):
            rows.append({"word_id": f"{word:02d}", "label": labels[word],
                         "iteration": iteration, "log_likelihood": value})
    for axis in list(axes.flat)[len(labels):]:
        axis.set_visible(False)
    figure.suptitle("Log-likelihood của 52 HMM khi huấn luyện lại trên 20 người nói")
    figure.supxlabel("Vòng lặp EM")
    figure.supylabel("Tổng log-likelihood trên các bản thu của từ")
    figure.savefig(directory / "em_log_likelihood.png", dpi=160)
    plt.close(figure)
    write_csv(directory / "em_log_likelihood.csv", rows)

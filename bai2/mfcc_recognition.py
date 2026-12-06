"""Các bước dùng chung cho train.ipynb và test.ipynb của Bài 2."""

import json
import os
from dataclasses import asdict
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from vowel_segmentation import SPLITS, VOWELS, VADConfig, crop, list_wavs, read_audio, segment_signal

N_MFCC = 13
K_VALUES = (2, 3, 4, 5)
CASES = (1, *K_VALUES)
SAMPLE_RATE = 16_000
FRAME_LENGTH = 400  # 25 ms
HOP_LENGTH = 160  # 10 ms
N_FFT = 512
N_MELS = 40
SEED = 42


def dataset_path(split):
    """Dùng bản đi kèm bai2 hoặc vị trí data/ theo cấu trúc dự án."""
    override = os.environ.get("VOWEL_DATA_DIR")
    if override:
        return Path(override)
    local = Path("Dataset_vowels")
    return local if (local / SPLITS[split]).is_dir() else Path("../data")


def pad_stable_region(stable):
    # Bù phần đệm FFT để cửa sổ Hamming bắt đầu ngay tại vùng ổn định.
    fft_pad = (N_FFT - FRAME_LENGTH) // 2
    short_pad = max(0, FRAME_LENGTH - stable.size)
    return np.pad(stable, (fft_pad, fft_pad + short_pad))


def extract_mfcc(stable, sr, n_mfcc=N_MFCC):
    return librosa.feature.mfcc(
        y=pad_stable_region(stable), sr=sr, n_mfcc=n_mfcc, n_mels=N_MELS, n_fft=N_FFT,
        win_length=FRAME_LENGTH, hop_length=HOP_LENGTH, window="hamming", center=False,
    ).T


def read_features(data_dir, split, vad_config):
    """Giữ cả MFCC từng khung và trung bình MFCC của mỗi tệp."""
    files = list_wavs(data_dir, splits={split: SPLITS[split]})
    if files.empty:
        raise ValueError(f"Không có tệp WAV trong {data_dir / SPLITS[split]}")
    if files["vowel"].isna().any():
        invalid = files.loc[files["vowel"].isna(), "path"].tolist()
        raise ValueError(f"Tên tệp thiếu nhãn nguyên âm hợp lệ: {invalid}")

    coefficients = []
    segments = []
    for file in files.itertuples(index=False):
        waveform, sr = read_audio(file.path)
        if sr != SAMPLE_RATE or waveform.size == 0:
            raise ValueError(f"Cần WAV có dữ liệu ở 16 kHz: {file.path}")

        segment = segment_signal(waveform, sr, vad_config)
        stable = crop(waveform, sr, segment["mid_start"], segment["mid_end"])
        if stable.size == 0:
            raise ValueError(f"Không có mẫu trong 1/3 giữa vùng nguyên âm: {file.path}")

        frames = extract_mfcc(stable, sr)
        coefficients.append(frames)
        segments.append({
            "duration_s": waveform.size / sr,
            "vowel_start_s": segment["t_start"],
            "vowel_end_s": segment["t_end"],
            "stable_start_s": segment["mid_start"],
            "stable_end_s": segment["mid_end"],
            "n_frames": len(frames),
            "segmentation_status": segment["status"],
        })

    files["file"] = [Path(path).relative_to(data_dir / SPLITS[split]).as_posix() for path in files["path"]]
    metadata = pd.concat([files, pd.DataFrame(segments)], axis=1)
    return metadata, coefficients, np.stack([frames.mean(axis=0) for frames in coefficients])


def fit_templates(frame_vectors, file_vectors, labels, *, seed=SEED, cases=CASES, weighted_frames=None):
    """Tạo mẫu trung bình theo người nói và tâm K-means theo khung."""
    labels = np.asarray(labels)
    centroids = {k: [] for k in cases}
    with threadpool_limits(limits=1):
        for vowel in VOWELS:
            indices = np.flatnonzero(labels == vowel)
            if 1 in centroids:
                centroids[1].append(file_vectors[indices].mean(axis=0, keepdims=True))
            if weighted_frames is None:
                frames = np.concatenate([frame_vectors[i] for i in indices], axis=0)
                weights = None
            else:
                frames, weights = weighted_frames[vowel]
            for k in cases:
                if k > 1:
                    kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed)
                    centroids[k].append(kmeans.fit(frames, sample_weight=weights).cluster_centers_)

    # Trục lần lượt là nguyên âm, mẫu (hoặc tâm cụm), hệ số MFCC.
    return {k: np.stack(centroids[k]) for k in cases}


def predict(file_vectors, centroids):
    """Tính từng khoảng cách Euclid và lấy nhãn của tâm gần nhất."""
    templates = centroids.reshape(-1, N_MFCC)
    delta = file_vectors[:, None, :] - templates[None, :, :]
    distances = np.sqrt(np.sum(delta ** 2, axis=2))
    nearest = distances.argmin(axis=1)
    return np.asarray(VOWELS)[nearest // centroids.shape[1]], distances[np.arange(len(nearest)), nearest]


def score_cases(metadata, file_vectors, templates):
    """Đối chiếu với nhãn trên tên tệp sau khi đã so khớp MFCC."""
    columns = ["file", "speaker", "vowel", "duration_s", "vowel_start_s", "vowel_end_s",
               "stable_start_s", "stable_end_s", "n_frames", "segmentation_status"]
    rows = metadata[columns].rename(columns={"vowel": "true_label"})
    results = []
    for k, centroids in templates.items():
        predictions, distances = predict(file_vectors, centroids)
        results.append(rows.assign(
            n_mfcc=N_MFCC,
            k=k,
            predicted_label=predictions,
            is_correct=predictions == rows["true_label"].to_numpy(),
            min_distance=distances,
        ))
    return pd.concat(results, ignore_index=True)


def save_model(path, templates, vad_config, training_speakers):
    np.savez_compressed(
        path, vowels=np.asarray(VOWELS),
        vad_config=json.dumps(asdict(vad_config)),
        training_speakers=np.asarray(sorted(training_speakers), dtype=str),
        **{f"k{k}": array for k, array in templates.items()},
    )


def load_model(path):
    if not path.is_file():
        raise FileNotFoundError(f"Chạy train.ipynb để tạo {path}.")
    with np.load(path, allow_pickle=False) as model:
        if tuple(model["vowels"]) != VOWELS:
            raise ValueError("Thứ tự nhãn của mô hình không khớp với bài.")
        templates = {k: model[f"k{k}"] for k in CASES}
        for k, template in templates.items():
            if template.shape != (len(VOWELS), k, N_MFCC):
                raise ValueError(f"Sai kích thước bộ mẫu với K={k}: {template.shape}")
        vad_config = VADConfig(**json.loads(model["vad_config"].item()))
        return templates, vad_config, set(model["training_speakers"])


def export_evaluation(results, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    results = results.sort_values(["k", "file"])
    results.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    summary = results.groupby(["n_mfcc", "k"], as_index=False).agg(
        correct_count=("is_correct", "sum"), total_files=("is_correct", "size"),
    )
    summary["accuracy_pct"] = 100 * summary["correct_count"] / summary["total_files"]
    summary.to_csv(output_dir / "accuracy.csv", index=False)

    ranked = summary[summary["k"].isin(K_VALUES)].sort_values(
        ["correct_count", "k"], ascending=[False, True],
    )
    best_k = int(ranked.iloc[0]["k"])
    best_rows = results[results["k"] == best_k]
    matrix = confusion_matrix(best_rows["true_label"], best_rows["predicted_label"], labels=VOWELS)
    table = pd.DataFrame(matrix, index=VOWELS, columns=VOWELS)
    table.to_csv(output_dir / "confusion_matrix.csv", index_label="true_label")
    return summary, best_k, matrix


def plot_templates(templates):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for vowel, (coefficients,) in zip(VOWELS, templates[1]):
        ax.plot(range(N_MFCC), coefficients, marker="o", markersize=4, label=f"/{vowel}/")
    ax.set(title="5 vector MFCC trung bình từ tập huấn luyện", xlabel="Chỉ số hệ số MFCC",
           ylabel="Giá trị hệ số", xticks=range(N_MFCC))
    ax.grid(alpha=0.25)
    ax.legend(ncols=len(VOWELS))
    return fig


def plot_confusion(matrix, title):
    fig, ax = plt.subplots(figsize=(6.5, 5.2), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Số tệp")
    names = [f"/{vowel}/" for vowel in VOWELS]
    diagonal = np.diag(matrix)
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    wrong_totals = errors.sum(axis=1)
    for (row, col), count in np.ndenumerate(matrix):
        ax.text(col, row, str(count), ha="center", va="center",
                color="white" if count > matrix.max() * 0.55 else "#14213d")
        if row == col and count == diagonal.max() and count > 0:
            ax.add_patch(Rectangle((col - 0.48, row - 0.48), 0.96, 0.96,
                                   fill=False, edgecolor="#12833a", lw=2.5))
        if row != col and count == errors.max() and count > 0:
            ax.add_patch(Rectangle((col - 0.48, row - 0.48), 0.96, 0.96,
                                   fill=False, edgecolor="#d12c28", lw=2.5))
    ax.set(title=title, xlabel="Nhãn dự đoán", ylabel="Nhãn đúng",
           xticks=range(len(names)), xticklabels=names, yticks=range(len(names)), yticklabels=names)
    for label, count in zip(ax.get_yticklabels(), wrong_totals):
        if count > 0 and count == wrong_totals.max():
            label.set(color="#d12c28", fontweight="bold")
    return fig


def describe_confusion(matrix):
    diagonal = np.diag(matrix)
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    correct = ", ".join(f"/{VOWELS[i]}/" for i in np.flatnonzero(diagonal == diagonal.max()))
    best = f"Viền xanh đánh dấu {correct}, nhận dạng đúng nhiều nhất với {diagonal.max()} tệp mỗi nhãn."
    if errors.max() == 0:
        return f"{best}\n\nMọi tệp đều được nhận dạng đúng."
    wrong_pairs = ", ".join(f"/{VOWELS[i]}/ → /{VOWELS[j]}/"
                            for i, j in zip(*np.where(errors == errors.max())))
    wrong_totals = errors.sum(axis=1)
    wrong_vowels = ", ".join(f"/{VOWELS[i]}/" for i in np.flatnonzero(wrong_totals == wrong_totals.max()))
    return (
        f"{best}\n\nViền đỏ đánh dấu cặp nhầm nhiều nhất {wrong_pairs} với {errors.max()} tệp mỗi cặp."
        f" Nhãn hàng màu đỏ {wrong_vowels} có tổng số lần nhận dạng sai cao nhất, "
        f"{wrong_totals.max()} tệp mỗi nhãn."
    )

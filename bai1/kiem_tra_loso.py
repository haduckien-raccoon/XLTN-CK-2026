"""Chạy trong thư mục bai1. Chỉ đọc train, không thay mô hình chính thức."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from fft_baseline import (
    LABELS, dataset_dir, wav_paths, recording_identity, load_signal,
    segment_vowel, frames, fft_magnitudes,
)


def features(signal, threshold):
    region = segment_vowel(signal, threshold)
    middle = signal[slice(*region.middle)]
    x = fft_magnitudes(frames(middle), 512).mean(axis=0)
    # Phổ hai phía tuần hoàn. Sigma 2 bin tương ứng 62,5 Hz.
    smooth = gaussian_filter1d(x, 2, mode="wrap")
    return np.stack([
        x, x / np.linalg.norm(x), smooth, smooth / np.linalg.norm(smooth),
        x / np.sqrt(np.mean(middle**2)),
    ])


def evaluate(x):
    # Một hàng gồm đủ 5 nguyên âm của một người.
    predicted = []
    for i, held_out in enumerate(x):
        templates = np.delete(x, i, axis=0).mean(axis=0)
        distances = np.linalg.norm(held_out[:, None, :] - templates, axis=-1)
        predicted.append(distances.argmin(axis=1))
    return np.asarray(predicted)


def main():
    paths = wav_paths(dataset_dir("NguyenAmHuanLuyen-16k"))
    audio = {recording_identity(p): load_signal(p) for p in paths}
    speakers = sorted({s for s, _ in audio})
    keys = [(s, label) for s in speakers for label in LABELS]
    if len(paths) != 140 or len(speakers) != 28 or set(keys) != set(audio):
        raise ValueError("Cần đúng một WAV cho mỗi cặp người nói và nguyên âm.")
    names = ["FFT", "L2 theo tệp", "Làm trơn", "Trơn rồi L2", "RMS vùng giữa"]
    print("Số đúng theo", LABELS, "và số người tăng/giảm so với FFT gốc −18 dB")
    for threshold in (-18, -21, -15):
        data = np.stack([features(audio[key], threshold) for key in keys])
        for j, name in enumerate(names):
            pred = evaluate(data[:, j].reshape(28, 5, 512))
            correct = pred == np.arange(5)
            if threshold == -18 and j == 0:
                reference = correct.sum(axis=1)
            delta = correct.sum(axis=1) - reference
            print(threshold, name, correct.sum(axis=0), correct.sum(),
                  f"{correct.mean():.2%}", (delta > 0).sum(), (delta < 0).sum())
            if threshold == -18:
                print(np.stack([np.bincount(row, minlength=5) for row in pred.T]))


if __name__ == "__main__":
    main()

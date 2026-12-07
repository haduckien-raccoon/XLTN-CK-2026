"""Đặc trưng V3 từ phổ FFT trung bình của vùng một phần ba giữa."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from fft_baseline import SAMPLE_RATE, VowelRegion, recording_vectors

GAUSSIAN_SIGMA_HZ = 62.5


def recording_vectors_v3(
    signal: np.ndarray, threshold_db: float
) -> tuple[VowelRegion, dict[int, np.ndarray]]:
    """Làm trơn phổ theo tần số rồi chia chuẩn L2 cho mỗi bản thu."""
    region, spectra = recording_vectors(signal, threshold_db)
    vectors = {}
    for n_fft, spectrum in spectra.items():
        sigma_bins = GAUSSIAN_SIGMA_HZ / (SAMPLE_RATE / n_fft)
        # Thứ tự bin FFT hai phía là tuần hoàn, kể cả hai bin liền kề DC.
        smooth = gaussian_filter1d(spectrum, sigma_bins, mode="wrap", truncate=4.0)
        norm = np.linalg.norm(smooth)
        if norm == 0:
            raise ValueError("Phổ vùng một phần ba giữa có chuẩn L2 bằng 0.")
        vectors[n_fft] = smooth / norm
    return region, vectors

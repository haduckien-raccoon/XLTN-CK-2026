"""Phép đo EDA dùng riêng cho tập huấn luyện, phục vụ eda.ipynb."""

from math import gcd

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter, resample_poly

from fft_baseline import FRAME_LENGTH, FRAME_MS, SAMPLE_RATE


def lpc_burg(frame, order=10):
    """Ước lượng đa thức dự đoán bằng sai số tiến và lùi của Burg."""
    forward = frame[1:].copy()
    backward = frame[:-1].copy()
    coefficients = np.array([1.0])
    for _ in range(order):
        energy = forward @ forward + backward @ backward
        if energy <= np.finfo(float).tiny:
            return None
        reflection = np.clip(-2 * (forward @ backward) / energy, -.999999, .999999)
        coefficients = np.r_[coefficients, 0] + reflection * np.r_[0, coefficients[::-1]]
        next_forward = forward + reflection * backward
        backward = (backward + reflection * forward)[:-1]
        forward = next_forward[1:]
    return coefficients


def formant_tracks(signal, starts, voiced, ceiling_hz):
    """Dò ba cộng hưởng đầu của LPC tại các vị trí khung gốc ở 16 kHz."""
    rate = 2 * ceiling_hz
    divisor = gcd(rate, SAMPLE_RATE)
    resampled = resample_poly(signal, rate // divisor, SAMPLE_RATE // divisor)
    alpha = np.exp(-2 * np.pi * 50 / rate)
    emphasized = lfilter([1, -alpha], [1], resampled)
    length = FRAME_MS * rate // 1_000
    window = np.hamming(length)
    windows = sliding_window_view(emphasized, length)
    frequencies = np.full((len(starts), 3), np.nan)
    bandwidths = np.full_like(frequencies, np.nan)
    for index in np.flatnonzero(voiced):
        offset = min(int(round(starts[index] * rate / SAMPLE_RATE)), len(windows) - 1)
        frame = windows[offset]
        coefficients = lpc_burg((frame - frame.mean()) * window)
        if coefficients is None:
            continue
        roots = np.roots(coefficients)
        roots = roots[roots.imag > 0]
        frequency = rate * np.angle(roots) / (2 * np.pi)
        bandwidth = -rate * np.log(np.abs(roots)) / np.pi
        possible = np.flatnonzero((frequency >= 90) & (frequency < ceiling_hz - 90))
        ordered = possible[np.argsort(frequency[possible])][:3]
        # Luôn xét các cộng hưởng theo tần số tăng dần. Cộng hưởng quá rộng
        # sẽ để trống ở vị trí đó, tránh đẩy cộng hưởng sau lên thay thế.
        for rank, candidate in enumerate(ordered):
            if 0 < bandwidth[candidate] <= 450:
                frequencies[index, rank] = frequency[candidate]
                bandwidths[index, rank] = bandwidth[candidate]
    return frequencies, bandwidths


def phase_frame_mask(starts, start, stop):
    """Mặt nạ khung nằm hoàn toàn trong một đoạn mẫu."""
    return (starts >= start) & (starts + FRAME_LENGTH <= stop)


def variance_components(values):
    """Phân rã tổng bình phương của ma trận người nói × nguyên âm."""
    grand_mean = values.mean(axis=(-2, -1), keepdims=True)
    speaker_mean = values.mean(axis=-1, keepdims=True)
    vowel_mean = values.mean(axis=-2, keepdims=True)
    speakers, vowels = values.shape[-2:]
    speaker_ss = vowels * np.sum((speaker_mean - grand_mean) ** 2, axis=(-2, -1))
    vowel_ss = speakers * np.sum((vowel_mean - grand_mean) ** 2, axis=(-2, -1))
    residual_ss = np.sum((values - speaker_mean - vowel_mean + grand_mean) ** 2, axis=(-2, -1))
    return speaker_ss, vowel_ss, residual_ss


def blocked_vowel_effect(values, rng, repetitions=3999):
    """Kiểm định hiệu ứng nguyên âm bằng hoán vị nhãn bên trong từng người."""
    speaker_ss, vowel_ss, residual_ss = variance_components(values)
    total = speaker_ss + vowel_ss + residual_ss
    if not total:
        return np.nan, np.nan, np.nan, np.nan
    # Tổng SS và SS người nói giữ nguyên khi hoán vị nhãn trong mỗi người.
    # F đo lặp tăng đơn điệu theo SS nguyên âm nên so sánh trực tiếp SS.
    permutations = rng.random((repetitions, *values.shape)).argsort(axis=-1)
    shuffles = np.take_along_axis(np.broadcast_to(values, permutations.shape), permutations, axis=-1)
    permuted_vowel_ss = variance_components(shuffles)[1]
    p_value = (1 + np.count_nonzero(permuted_vowel_ss >= vowel_ss - 1e-12)) / (repetitions + 1)
    return 100 * speaker_ss / total, 100 * vowel_ss / total, 100 * residual_ss / total, p_value


def holm_adjust(p_values):
    """Điều chỉnh Holm cho các kiểm định có p-value hữu hạn."""
    p_values = np.asarray(p_values, dtype=float)
    valid = np.flatnonzero(np.isfinite(p_values))
    ordered = valid[p_values[valid].argsort()]
    adjusted = np.full(p_values.shape, np.nan)
    adjusted[ordered] = np.minimum(
        1, np.maximum.accumulate(np.arange(ordered.size, 0, -1) * p_values[ordered])
    )
    return adjusted

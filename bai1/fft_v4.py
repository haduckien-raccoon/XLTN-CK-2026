"""FFT có trọng số, BLCC theo dải và phân tích mặt nạ cho bài 1 V4."""

from functools import lru_cache

import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly
from scipy.spatial.distance import pdist
from scipy.special import log_softmax

from fft_baseline import (
    FRAME_LENGTH, HOP_LENGTH, N_FFT_VALUES, RMS_EPSILON, SAMPLE_RATE, STE_THRESHOLD_DB,
    fft_magnitudes, frames, recording_vectors, short_time_energy_db,
)

BANDS = tuple((low, low + 600) for low in range(0, 3401, 200))
BOOSTS = (1.25, 1.5, 2.0)
REFERENCE_FFT = 512
# STE = mức RMS khung (dBFS) + 10 log10(số mẫu khung).
STE_OFFSET_DB = 10 * np.log10(FRAME_LENGTH)
ADAPTIVE_DROP_DB = 30.0
ADAPTIVE_FLOOR_DBFS = -45.0


def adaptive_threshold(ste_db):
    """Mục 5.2 Majkowski et al. 2026, đổi ngưỡng sang đơn vị STE."""
    return max(float(np.max(ste_db)) - ADAPTIVE_DROP_DB, ADAPTIVE_FLOOR_DBFS + STE_OFFSET_DB)


def band_mask(n_fft, band):
    frequencies = np.abs(np.fft.fftfreq(n_fft, d=1 / SAMPLE_RATE))
    lo, hi = band
    return (frequencies >= lo) & (frequencies < hi)


def bin_weights(n_fft, band, boost):
    """Trọng số trong bình phương khoảng cách, đối xứng hai phía."""
    return np.where(band_mask(n_fft, band), boost, 1.0)


def vowel_spectra(signal, *, adaptive=False):
    threshold = (
        adaptive_threshold(short_time_energy_db(frames(signal))) if adaptive else STE_THRESHOLD_DB
    )
    return recording_vectors(signal, threshold, normalize_rms=True)


def loo_templates(cube):
    """Một hàng là các mẫu chỉ tính từ những người còn lại."""
    return (cube.sum(axis=0) - cube) / (len(cube) - 1)


def loo_squared_differences(cube):
    return (cube[:, :, None, :] - loo_templates(cube)[:, None, :, :]) ** 2


def candidate_scores(cube):
    """Số nhãn đúng trong LOSO nội bộ cho mỗi trọng số đã định trước."""
    delta = loo_squared_differences(cube)
    full = delta.sum(axis=-1)
    truth = np.arange(cube.shape[1])
    scores = [((0, 600), 1.0, int((full.argmin(axis=-1) == truth).sum()))]
    for boost in BOOSTS:
        for band in BANDS:
            within = delta[..., band_mask(REFERENCE_FFT, band)].sum(axis=-1)
            correct = ((full + (boost - 1) * within).argmin(axis=-1) == truth).sum()
            scores.append((band, boost, int(correct)))
    return scores


def choose_weights(cube):
    # Giữ mốc đồng trọng số nếu đồng hạng, rồi ưu tiên tăng ít nhất.
    band, boost, _ = max(candidate_scores(cube), key=lambda row: row[2])
    return band, boost


def blcc_matrix(band, order=14):
    """Lambropoulos et al. 2024, phương trình (6a–d)."""
    w1, w2 = np.pi * np.asarray(band) / 4000
    width = (w2 - w1) / np.pi
    k = np.arange(1, order + 1)
    kw = k * width
    matrix = [(np.sin(k * w2) - np.sin(k * w1)) / (k * (w2 - w1))]
    for ell in range(1, round(order * width) + 1):
        regular = ~np.isclose(kw, ell, rtol=0, atol=1e-12)
        row = np.cos(k * w1)
        factor = 2 * kw[regular] / (np.pi * (ell**2 - kw[regular]**2))
        row[regular] = factor * (
            (-1) ** (ell + 1) * np.sin(k[regular] * w2) + np.sin(k[regular] * w1)
        )
        matrix.append(row)
    return np.stack(matrix)


@lru_cache(maxsize=1)
def lfcc_filterbank():
    """25 tam giác cách đều 0–4 kHz với 50% chồng lấn."""
    grid = np.fft.rfftfreq(512, d=1 / 8000)
    nodes = np.linspace(0, 4000, 27)
    return np.maximum(0, 1 - np.abs(grid - nodes[1:-1, None]) / (nodes[1] - nodes[0]))


def lfcc_middle_frames(signal, region):
    """Phân tích đối chiếu theo §3.1, dùng 3 khung giữa vùng nguyên âm."""
    vowel = resample_poly(signal[region.start:region.stop], 1, 2)
    # 25 ms và bước 5 ms ở 8 kHz.
    frame_len, hop = 200, 40
    if len(vowel) < frame_len + 2 * hop:
        vowel = np.pad(vowel, (0, frame_len + 2 * hop - len(vowel)))
    all_frames = np.lib.stride_tricks.sliding_window_view(vowel, frame_len)[::hop]
    start = (len(all_frames) - 3) // 2
    spectrum = np.fft.rfft(all_frames[start:start + 3] * np.hamming(frame_len), n=512)
    energies = (np.abs(spectrum) ** 2) @ lfcc_filterbank().T
    log_magnitudes = 0.5 * np.log(np.maximum(energies, np.finfo(float).tiny))
    # DCT-II không trực chuẩn chia số dải cho hệ số chuỗi cosine; bỏ C0.
    return dct(log_magnitudes, type=2, axis=-1)[:, 1:15].mean(axis=0) / energies.shape[-1]


def normalized_fft_frames(signal, region, n_fft):
    middle = signal[slice(*region.middle)]
    return fft_magnitudes(frames(middle / (np.sqrt(np.mean(middle**2)) + RMS_EPSILON)), n_fft)


def patch_saliency(frame_spectra, templates, weights, *, seed=2026, n_masks=1024):
    """KL và tổng hợp Eq. (3) SPES trên lưới thời gian × |tần số| của FFT."""
    n_frames, n_fft = frame_spectra.shape
    frequencies = np.abs(np.fft.fftfreq(n_fft, d=1 / SAMPLE_RATE))
    frame_groups = np.arange(n_frames) * min(n_frames, 3) // n_frames
    freq_groups = np.minimum((frequencies // 200).astype(int), 20)
    patches = frame_groups[:, None] * 21 + freq_groups[None, :]
    _, patch_index = np.unique(patches.ravel(), return_inverse=True)
    patch_index = patch_index.reshape(patches.shape)
    n_patches = int(patch_index.max()) + 1

    contributions = np.zeros((n_patches, n_fft))
    np.add.at(contributions, (patch_index, np.arange(n_fft)[None, :]), frame_spectra / n_frames)
    scale = np.sqrt(weights)
    model = templates * scale
    temperature = max(float(np.median(pdist(model, metric="sqeuclidean"))), 1e-12)
    kept = np.random.default_rng(seed).random((n_masks, n_patches)) >= 0.5
    dropped = ~kept

    def log_probs(spectra):
        values = spectra * scale
        # Các số hạng ||x||² chung cho 5 lớp triệt tiêu trong softmax.
        scores = (2 * values @ model.T - np.sum(model**2, axis=1)) / temperature
        return log_softmax(scores, axis=-1)

    reference = log_probs(frame_spectra.mean(axis=0))
    perturbed = log_probs(kept.astype(float) @ contributions)
    kl = np.maximum((np.exp(reference) * (reference - perturbed)).sum(axis=-1), 0)
    scores = np.divide(
        kl @ dropped, dropped.sum(axis=0), out=np.zeros(n_patches),
        where=dropped.sum(axis=0) > 0,
    )
    return scores[patch_index]

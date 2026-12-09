"""MFCC 39 chiều dùng chung cho WAV gốc, bản tăng cường và suy luận."""

from dataclasses import replace
from functools import lru_cache
import json

import librosa
import numpy as np
from scipy.ndimage import binary_closing, label
from sklearn.mixture import GaussianMixture

from si_common import BAI4, SEED
from word_audio import Segmentation, _apply_weighted_cmn, complete_mfcc, prepare_waveform
from word_feature_cache import normalize
from word_v5 import _prepare_spectrum, mel_bank


@lru_cache(maxsize=1)
def vad_settings():
    return json.loads((BAI4 / "eda_outputs" / "eda_summary.json").read_text(encoding="utf-8"))["vad_v2"]


def vad_v2(wave, config):
    """Trả biên mẫu theo VAD ở mục 6 của EDA."""
    settings = vad_settings()
    power = np.abs(librosa.stft(wave, n_fft=config.n_fft, hop_length=config.hop_length,
                               win_length=config.frame_length)) ** 2
    hz = librosa.fft_frequencies(sr=config.sample_rate, n_fft=config.n_fft)
    low, high = settings["band_hz"]
    energy = 10 * np.log10(power[(hz >= low) & (hz <= high)].sum(axis=0) + 1e-10)
    p10, p99 = np.percentile(energy, [10, 99])
    relative = (energy - p10) / (p99 - p10 + 1e-9)
    hop_ms = 1000 * config.hop_length / config.sample_rate
    gap = max(1, int(settings["gap_ms"] // hop_ms))
    mask = binary_closing(np.r_[False, relative > settings["lo"], False], np.ones(gap))[1:-1]
    components, n_components = label(mask)
    min_core = int(settings["min_core_ms"] // hop_ms)
    keep = [k for k in range(1, n_components + 1) if (relative[components == k] > settings["hi"]).sum() >= min_core]
    if not keep:
        return 0, len(wave), True
    main = components[np.argmax(np.where(np.isin(components, keep), energy, -np.inf))]
    indices = {k: np.flatnonzero(components == k) for k in keep}
    start, stop = indices[main][0], indices[main][-1] + 1
    join = int(settings["join_ms"] // hop_ms)
    for region in sorted(indices.values(), key=lambda ix: abs(ix[0] - start)):
        if 0 <= region[0] - stop <= join:
            stop = region[-1] + 1
        if 0 < start - region[-1] <= join:
            start = region[0]
    margin = int(settings["margin_ms"] // hop_ms)
    return max(0, start - margin) * config.hop_length, min(len(wave), (stop + margin) * config.hop_length), False


def prepare(wave, frontend, source="WAV"):
    audio = frontend.audio
    if frontend.vad == "adaptive":
        return prepare_waveform(wave, audio, source)
    wave = np.array(wave, dtype=np.float32, copy=True)
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError(f"WAV rỗng hoặc không hợp lệ: {source}")
    wave -= wave.mean()
    if not np.any(wave):
        raise ValueError(f"WAV im lặng: {source}")
    start, stop, fallback = vad_v2(wave, audio)
    normalized = wave[start:stop]
    peak = np.abs(normalized).max()
    if peak <= 0:
        raise ValueError(f"Vùng VAD im lặng: {source}")
    normalized /= peak
    signal = librosa.effects.preemphasis(normalized, coef=audio.pre_emphasis)
    pad = (0, max(0, audio.n_fft - len(signal)))
    segment = Segmentation(len(wave), start, stop, start, stop, fallback)
    return np.pad(signal, pad), np.pad(normalized, pad), segment


def spectrum(wave, frontend, source="WAV"):
    if frontend.vad == "adaptive":
        return _prepare_spectrum(wave, frontend.audio, source)
    signal, normalized, _ = prepare(wave, frontend, source)
    audio = frontend.audio
    power = np.abs(librosa.stft(signal, n_fft=audio.n_fft, hop_length=audio.hop_length,
                               win_length=audio.frame_length, window="hamming")) ** 2
    return power, normalized


@lru_cache(maxsize=128)
def mel_filters(sr, n_fft, n_mels, fmin, factor):
    if fmin == 0:
        return mel_bank(sr, n_fft, n_mels, factor)
    if factor == 1.0:
        return librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin)
    high = sr / 2
    lower = max(float(fmin), 100.0) * max(1.0, factor)
    upper = 0.9 * high * min(1.0, factor)
    nominal = librosa.mel_frequencies(n_mels=n_mels + 2, fmin=fmin, fmax=high)
    centers = np.interp(nominal, [0.0, lower, upper, high], [0.0, lower / factor, upper / factor, high])
    widths = np.diff(centers)
    hz = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    rising = (hz[None, :] - centers[:-2, None]) / widths[:-1, None]
    falling = (centers[2:, None] - hz[None, :]) / widths[1:, None]
    weights = np.maximum(0.0, np.minimum(rising, falling)).astype(np.float32)
    weights *= (2.0 / (centers[2:] - centers[:-2]))[:, None]
    return weights


def from_spectrum(power, normalized, frontend, factor=1.0, source="WAV"):
    audio = frontend.audio
    filters = mel_filters(audio.sample_rate, audio.n_fft, audio.n_mels, frontend.fmin_hz, factor)
    mel = np.einsum("ft,mf->mt", power, filters, optimize=True)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
    return complete_mfcc(mfcc, normalized, audio, source)


def extract(wave, frontend, source="WAV"):
    # V10 lưu MFCC trước khi áp weighted CMN. Dùng đúng phép tính của word_audio.
    signal, normalized, segment = prepare(wave, frontend, source)
    audio = frontend.audio
    mfcc = librosa.feature.mfcc(y=signal, sr=audio.sample_rate, n_mfcc=13, n_mels=audio.n_mels,
                               n_fft=audio.n_fft, hop_length=audio.hop_length,
                               win_length=audio.frame_length, window="hamming", fmin=frontend.fmin_hz)
    return complete_mfcc(mfcc, normalized, audio, source), segment


def raw_frontend(frontend):
    return replace(frontend, cmn=0.0, mean_target=False)


def _weighted_mean(sequence):
    static = sequence[:, 1:13].T.astype(np.float32)
    _apply_weighted_cmn(static, 1.0)
    return (sequence[:, 1:13] - static.T).mean(axis=0)


def fit_mean_target(sequences, speakers):
    means = np.stack([_weighted_mean(sequence) for sequence in sequences])
    speaker_means = np.stack([means[speakers == s].mean(axis=0) for s in sorted(set(speakers))])
    return GaussianMixture(2, covariance_type="diag", random_state=SEED, reg_covar=1.0).fit(speaker_means)


def apply_cmn(sequence, frontend, target=None):
    if target is not None:
        mean = _weighted_mean(sequence)
        posterior = target.predict_proba(mean[None, :])[0]
        centered = sequence.copy()
        centered[:, 1:13] -= mean - posterior @ target.means_
        return centered
    if frontend.cmn == 0.5:
        return normalize(sequence, "v4")
    if not frontend.cmn:
        return sequence
    centered = sequence.copy()
    static = centered[:, 1:13].T.astype(np.float32)
    _apply_weighted_cmn(static, frontend.cmn)
    centered[:, 1:13] = static.T
    return centered

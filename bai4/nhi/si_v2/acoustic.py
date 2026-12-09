"""MFCC lõi VAD, MFCC đoạn nới, VTLP cố định và hợp điểm từng WAV."""

from dataclasses import asdict
from functools import lru_cache

import joblib
import librosa
import numpy as np
from scipy.special import logsumexp

from si_common import digest, write_bundle
from si_frontend import apply_cmn, extract, from_spectrum, prepare, raw_frontend
from si_stack import _raw_scores
from word_v4 import _pack
from word_v5 import warped_features

ALPHA_TEST = (0.95, 1.0, 1.05)


def wide_spectrum(wave, front, pad_ms, source):
    """Giữ cách tiền xử lý V10, lấy biên VAD trước khi nới theo số mẫu."""
    audio = front.audio
    _, _, segment = prepare(wave, front, source)
    samples = np.array(wave, dtype=np.float32, copy=True)
    samples -= samples.mean()
    if pad_ms is None:
        start, stop = 0, len(samples)
    else:
        padding = round(pad_ms * audio.sample_rate / 1000)
        start = max(0, segment.start - padding)
        stop = min(len(samples), segment.stop + padding)
    peak = np.abs(samples[segment.start:segment.stop]).max()
    normalized = samples[start:stop] / peak
    signal = librosa.effects.preemphasis(normalized, coef=audio.pre_emphasis)
    padding = (0, max(0, audio.n_fft - len(signal)))
    normalized, signal = np.pad(normalized, padding), np.pad(signal, padding)
    power = np.abs(librosa.stft(signal, n_fft=audio.n_fft, hop_length=audio.hop_length,
                               win_length=audio.frame_length, window="hamming")) ** 2
    centers = start + np.arange(power.shape[1]) * audio.hop_length
    core = (centers >= segment.start) & (centers < segment.stop) & (centers < stop)
    if not core.any():
        core[np.argmin(abs(centers - (segment.start + segment.stop) / 2))] = True
    outside = ((centers < segment.start) | (centers >= segment.stop)) & (centers < stop)
    return power, normalized, core, outside


def wide_features(spec, front, alpha, source):
    power, normalized, core, outside = spec
    x = from_spectrum(power, normalized, raw_frontend(front), alpha, source)
    if front.cmn:
        static = x[core, 1:13].T.astype(np.float32)
        changes = np.linalg.norm(np.diff(static, axis=1, prepend=static[:, :1]), axis=0)
        magnitude = changes.max()
        weights = 1 + 2 * changes / magnitude if magnitude > 0 else np.ones_like(changes)
        x[:, 1:13] -= front.cmn * np.average(static, axis=1, weights=weights)
    return x, outside


def core_warp(wave, front, alpha, source):
    if alpha == 1.0:
        return extract(wave, raw_frontend(front), source)[0]
    if front.vad == "adaptive" and front.fmin_hz == 0:
        return warped_features(wave, front.audio, alpha, source)
    return from_spectrum(*wide_spectrum(wave, front, 0, source)[:2], raw_frontend(front), alpha, source)


@lru_cache(maxsize=12)
def _warp_cache(root, names, signature, cache_dir, frontend, alpha, module):
    from si_augment import _waves

    key = digest([signature, asdict(frontend), alpha, module])
    path = cache_dir / f"{key}.joblib"
    if not path.is_file():
        waves = _waves(root, names, signature, cache_dir.parent, frontend.audio.sample_rate)
        result = _pack([core_warp(waves[i], frontend, alpha, name) for i, name in enumerate(names)])
        write_bundle(path, result)
    return joblib.load(path, mmap_mode="r")


def warped_originals(data, drawn, expert):
    from si_v2.training import module_hash

    front = raw_frontend(expert.config.frontend)
    samples = []
    for alpha in expert.train_alphas:
        bank = _warp_cache(data.root, data.files, data.signature, data.cache / "vtlp",
                           front, alpha, module_hash("acoustic.py"))
        samples.extend(bank[i] for i in drawn)
    return samples, np.tile(data.truth[drawn], len(expert.train_alphas))


def fuse(scores, mode):
    scores = np.asarray(scores, dtype=float)
    if mode == "mean":
        return scores.mean(axis=0)
    if mode == "zmean":
        spread = scores.std(axis=-1, keepdims=True)
        return ((scores - scores.mean(axis=-1, keepdims=True)) / np.maximum(spread, 1e-10)).mean(axis=0)
    if mode == "lse":
        return logsumexp(scores, axis=0) - np.log(len(scores))
    raise ValueError(f"Cách hợp điểm không hợp lệ: {mode}")


class Utterance:
    """Memo chỉ trong một lần chấm một WAV."""

    def __init__(self, wave, source, raw=None):
        self.wave = wave
        self.source = source
        self.raw = raw
        self.spectra = {}
        self.features = {}

    def sequence(self, front, pad, alpha):
        key = front, pad, alpha
        if key not in self.features:
            if not pad:
                raw = self.raw if alpha == 1.0 and self.raw is not None else core_warp(self.wave, front, alpha, self.source)
                seq = apply_cmn(raw, front)
            else:
                if (front, pad) not in self.spectra:
                    self.spectra[front, pad] = wide_spectrum(self.wave, front, pad, self.source)
                seq, _ = wide_features(self.spectra[front, pad], front, alpha, self.source)
            self.features[key] = seq
        return self.features[key]


def score_variants(member, utterance, modes):
    """Tái dùng điểm của mỗi alpha giữa các luật hợp điểm VTLP."""
    from si_v2.silence import composite_scores

    e = member["expert"]
    front = e.config.frontend
    model = member["recognizer"]
    alphas = ALPHA_TEST if any(mode != "identity" for mode in modes) else (1.0,)
    scores = {}
    for alpha in alphas:
        x = model.scaler.transform(utterance.sequence(front, e.pad_ms, alpha))
        if member["sil"] is None:
            likelihood = _raw_scores(model, x)
        else:
            likelihood = composite_scores(model, x, member["sil"], e.stay)
            if not np.isfinite(likelihood).all():
                # Một WAV cực ngắn có thể chưa đi hết HMM ghép. Dùng điểm lõi
                # thống nhất cho cả 52 từ khi không thể so trên cùng topology.
                x = model.scaler.transform(utterance.sequence(front, 0, alpha))
                likelihood = _raw_scores(model, x)
        scores[alpha] = likelihood / len(x)
    return {mode: scores[1.0] if mode == "identity" else fuse([scores[a] for a in ALPHA_TEST], mode)
            for mode in modes}


def score_member(member, utterance):
    mode = member["expert"].inference
    return score_variants(member, utterance, (mode,))[mode]

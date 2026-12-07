"""Thử nghiệm chuẩn hoá và làm giàu khung MFCC cho Bài 2."""

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache

import librosa
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from mfcc_recognition import (
    CASES, FRAME_LENGTH, HOP_LENGTH, K_VALUES, N_FFT, N_MELS, N_MFCC, SAMPLE_RATE, SEED,
    VOWELS, extract_mfcc, fit_templates, pad_stable_region, predict,
)
from vowel_segmentation import crop, read_audio, segment_signal

SEEDS = (SEED, 7, 19, 73, 101)
ALPHAS = tuple(sorted(np.round(np.arange(0.80, 1.201, 0.02), 2), key=lambda a: (abs(a - 1), a)))
VTLP_SETS = {
    "vtlp_narrow": (0.93, 1.07),
    "vtlp_medium": (0.90, 1.10),
    "vtlp_wide": (0.80, 0.90, 1.10, 1.20),
}
SPEED_FACTORS = (0.90, 1.10)


@dataclass(frozen=True)
class Variant:
    name: str
    drop_c0: bool = False
    normalization: str = ""
    warp: str = ""
    perturbation: str = ""
    balance: bool = False
    gender_balance: bool = False
    aug_weight: float = 1.0


def experiment_variants():
    normalization = [
        Variant("B0"),
        Variant("B1", drop_c0=True),
        Variant("B2", normalization="cmn"),
        Variant("B3", normalization="cmvn"),
        Variant("B4_fixed", normalization="causal_fixed"),
        Variant("B4_random", normalization="causal_random"),
        Variant("B5", warp="file"),
        Variant("B5_shared", warp="speaker"),
        Variant("B6_c1_vtln", drop_c0=True, warp="file"),
        Variant("B6_c1_cmn_vtln", drop_c0=True, normalization="cmn", warp="speaker"),
    ]
    augmentation = [
        Variant("A1_" + kind, perturbation=kind) for kind in VTLP_SETS
    ] + [
        Variant("A2_speed", perturbation="speed"),
        Variant("A3_speaker", balance=True),
        Variant("A3_gender", balance=True, gender_balance=True),
    ]
    for kind in (*VTLP_SETS, "speed"):
        for weight in (0.25, 0.5, 1.0):
            for gender in (False, True):
                name = f"A4_{kind}_w{weight:g}" + ("_gender" if gender else "")
                augmentation.append(Variant(name, perturbation=kind, balance=True,
                                            gender_balance=gender, aug_weight=weight))
    return {v.name: v for v in (*normalization, *augmentation)}


def file_means(frames):
    return np.stack([file_frames.mean(axis=0) for file_frames in frames])


@lru_cache(maxsize=None)
def warped_mel_bank(alpha):
    """Ánh xạ Hz quan sát sang Hz chuẩn, giữ hai đầu 0 và Nyquist."""
    nyquist = SAMPLE_RATE / 2
    observed_break = 0.85 * nyquist * min(1.0, alpha)
    scale_break = observed_break / alpha
    observed = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=N_FFT)
    warped = np.interp(observed, [0, observed_break, nyquist], [0, scale_break, nyquist])
    edges = librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=0, fmax=nyquist)
    rise = (warped - edges[:-2, None]) / np.diff(edges)[:-1, None]
    fall = (edges[2:, None] - warped) / np.diff(edges)[1:, None]
    weights = np.maximum(0, np.minimum(rise, fall))
    return weights * (2 / (edges[2:] - edges[:-2]))[:, None]


class FeatureBank:
    """Chỉ tạo bản nhiễu khi tệp được đưa vào tập tạo mẫu của một lượt."""

    def __init__(self, metadata, frames, vad_config):
        self.metadata = metadata.reset_index(drop=True)
        self.frames = frames
        self.vad_config = vad_config
        self.regions = {}
        self.spectra = {}
        self.features = {}

    def stable(self, index):
        if index not in self.regions:
            row = self.metadata.iloc[index]
            signal, sr = read_audio(row.path)
            self.regions[index] = crop(signal, sr, row.stable_start_s, row.stable_end_s)
        return self.regions[index]

    def get(self, index, *, drop_c0=False, alpha=1.0, speed=1.0):
        if not drop_c0 and alpha == 1 and speed == 1:
            return self.frames[index]
        key = (index, drop_c0, alpha, speed)
        if key not in self.features:
            n_coefficients = N_MFCC + int(drop_c0)
            if speed != 1:
                waveform, sr = read_audio(self.metadata.iloc[index].path)
                ratio = Fraction(str(speed))
                waveform = resample_poly(waveform, ratio.denominator, ratio.numerator)
                region = segment_signal(waveform, sr, self.vad_config)
                stable = crop(waveform, sr, region["mid_start"], region["mid_end"])
                mfcc = extract_mfcc(stable, sr, n_coefficients)
            elif alpha == 1:
                mfcc = extract_mfcc(self.stable(index), SAMPLE_RATE, n_coefficients)
            else:
                if index not in self.spectra:
                    stft = librosa.stft(
                        pad_stable_region(self.stable(index)), n_fft=N_FFT, win_length=FRAME_LENGTH,
                        hop_length=HOP_LENGTH, window="hamming", center=False,
                    )
                    self.spectra[index] = np.abs(stft) ** 2
                mel = warped_mel_bank(alpha) @ self.spectra[index]
                mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=n_coefficients).T
            self.features[key] = mfcc[:, int(drop_c0):]
        return self.features[key]


def speaker_groups(speakers):
    speakers = np.asarray(speakers)
    return [np.flatnonzero(speakers == speaker) for speaker in np.unique(speakers)]


def normalize_frames(frames, groups, mode, order=None):
    if not mode:
        return frames

    normalized = list(frames)
    for group in groups:
        if order is not None:
            group = group[np.argsort(order[group], kind="stable")]
            total = np.zeros(N_MFCC)
            n_frames = 0
            for index in group:
                total += frames[index].sum(axis=0)
                n_frames += len(frames[index])
                normalized[index] = frames[index] - total / n_frames
        else:
            pooled = np.concatenate([frames[index] for index in group])
            mean = pooled.mean(axis=0)
            scale = np.maximum(pooled.std(axis=0), 1e-8) if mode == "cmvn" else 1.0
            for index in group:
                normalized[index] = (frames[index] - mean) / scale
    return normalized


def perturbation_for(variant):
    if variant.perturbation == "speed":
        return [{"speed": factor} for factor in SPEED_FACTORS]
    return [{"alpha": alpha} for alpha in VTLP_SETS.get(variant.perturbation, ())]


def augmented_frames(bank, indices, variant):
    """Tạo khung và trọng số trong từng nguyên âm của tập tạo mẫu."""
    if not variant.perturbation and not variant.balance:
        return None
    frames_by_vowel = {}
    for vowel in VOWELS:
        parts = []
        weights = []
        genders = []
        for index in indices:
            row = bank.metadata.iloc[index]
            if row.vowel != vowel:
                continue
            for transform in ({}, *perturbation_for(variant)):
                frames = bank.get(index, **transform)
                parts.append(frames)
                if variant.balance:
                    total = variant.aug_weight if transform else 1.0
                    weights.append(np.full(len(frames), total / len(frames)))
                    genders.extend([row.speaker[2]] * len(frames))

        weights = np.concatenate(weights) if variant.balance else None
        if variant.gender_balance:
            genders = np.asarray(genders)
            gender_totals = [weights[genders == gender].sum() for gender in ("M", "F")]
            if min(gender_totals) > 0:
                for gender, total in zip(("M", "F"), gender_totals):
                    weights[genders == gender] *= sum(gender_totals) / (2 * total)
        frames_by_vowel[vowel] = (np.concatenate(parts), weights)
    return frames_by_vowel


def alpha_frames(bank, indices, variant):
    return [[bank.get(i, drop_c0=variant.drop_c0, alpha=alpha) for i in indices]
            for alpha in ALPHAS]


def class_distances(vectors, centers):
    delta = vectors[:, :, None, None, :] - centers[None, None, :, :, :]
    return np.linalg.norm(delta, axis=-1).min(axis=-1)


def choose_training_alpha(vectors, centers, groups, labels):
    distances = class_distances(vectors, centers)
    distances = distances[:, np.arange(len(labels)), labels]
    choices = np.empty(len(labels), dtype=int)
    for group in groups:
        choices[group] = distances[:, group].sum(axis=1).argmin()
    return choices


def fit_variant(bank, indices, variant, seed, cases):
    metadata = bank.metadata.iloc[indices]
    labels = metadata.vowel.to_numpy()
    groups = speaker_groups(metadata.speaker)
    training_mode = "cmn" if variant.normalization.startswith("causal") else variant.normalization
    frames = [bank.get(i, drop_c0=variant.drop_c0) for i in indices]
    frames = normalize_frames(frames, groups, training_mode)
    templates = fit_templates(
        frames, file_means(frames), labels, seed=seed, cases=cases,
        weighted_frames=augmented_frames(bank, indices, variant),
    )
    if not variant.warp:
        return templates

    by_alpha = alpha_frames(bank, indices, variant)
    vectors = np.stack([file_means(normalize_frames(items, groups, training_mode)) for items in by_alpha])
    label_indices = np.array([VOWELS.index(label) for label in labels])
    # Hai lần chọn α theo nhãn đúng trong tập tạo mẫu rồi cập nhật tâm.
    for k, centers in templates.items():
        for _ in range(2):
            best = choose_training_alpha(vectors, centers, groups, label_indices)
            frames = [by_alpha[alpha_idx][i] for i, alpha_idx in enumerate(best)]
            frames = normalize_frames(frames, groups, training_mode)
            centers = fit_templates(frames, file_means(frames), labels, seed=seed, cases=(k,))[k]
        templates[k] = centers
    return templates


def inference_inputs(bank, indices, variant):
    # Chỉ dùng mã người nói và đặc trưng của các tệp cần dự đoán.
    groups = speaker_groups(bank.metadata.iloc[indices].speaker)
    if variant.warp:
        frames = alpha_frames(bank, indices, variant)
        vectors = np.stack([file_means(normalize_frames(items, groups, variant.normalization))
                            for items in frames])
        return groups, [(0, vectors)]
    frames = [bank.get(i, drop_c0=variant.drop_c0) for i in indices]
    if variant.normalization.startswith("causal"):
        # Thứ tự 0 là a,e,i,o,u do giao thức đưa tệp vào. Mười lượt xáo dùng seed cố định.
        orders = {0: np.arange(len(indices))} if variant.normalization == "causal_fixed" else {
            order: np.random.default_rng(4200 + order).permutation(len(indices)) for order in range(1, 11)
        }
        return groups, [(key, file_means(normalize_frames(frames, groups, "cmn", order)))
                        for key, order in orders.items()]
    return groups, [(0, file_means(normalize_frames(frames, groups, variant.normalization)))]


def predict_variant(vectors, centers, groups, variant):
    if not variant.warp:
        labels, distances = predict(vectors, centers)
        return labels, distances, np.ones(len(labels))
    distances = class_distances(vectors, centers)
    nearest = distances.min(axis=2)
    best = nearest.argmin(axis=0)
    if variant.warp == "speaker":
        for group in groups:
            best[group] = nearest[:, group].sum(axis=1).argmin()
    selected = distances[best, np.arange(len(best))]
    label_indices = selected.argmin(axis=1)
    return np.asarray(VOWELS)[label_indices], selected.min(axis=1), np.asarray(ALPHAS)[best]


def prediction_rows(metadata, vectors, centers, groups, variant, **case):
    labels, distances, alphas = predict_variant(vectors, centers, groups, variant)
    rows = metadata[["file", "speaker", "vowel"]].rename(columns={"vowel": "true_label"})
    return rows.assign(variant=variant.name, n_mfcc=N_MFCC, predicted_label=labels,
                       is_correct=labels == rows.true_label.to_numpy(), min_distance=distances,
                       alpha=alphas, **case)


def run_validation(bank, variants, n_folds=4):
    metadata = bank.metadata
    rows = []
    with threadpool_limits(limits=1):
        for fold, (fit_idx, val_idx) in enumerate(
            GroupKFold(n_splits=n_folds).split(metadata, groups=metadata.speaker), start=1
        ):
            held_out = metadata.iloc[val_idx]
            assert not set(metadata.iloc[fit_idx].speaker).intersection(held_out.speaker)
            fitted = {}
            for variant in variants.values():
                groups, inputs = inference_inputs(bank, val_idx, variant)
                training_variant = replace(
                    variant, name="", warp="speaker" if variant.warp else "",
                    normalization="cmn" if variant.normalization.startswith("causal") else variant.normalization,
                )
                for seed in SEEDS:
                    key = (training_variant, seed)
                    if key not in fitted:
                        fitted[key] = fit_variant(bank, fit_idx, training_variant, seed, K_VALUES)
                    templates = fitted[key]
                    for k, centers in templates.items():
                        for order, vectors in inputs:
                            rows.append(prediction_rows(
                                held_out, vectors, centers, groups, variant,
                                k=k, seed=seed, fold=fold, order=order,
                            ))
    return pd.concat(rows, ignore_index=True)


def train_selected(bank, variants, selections, directory, vad_config):
    from mfcc_recognition import save_model

    with threadpool_limits(limits=1):
        for study, name in selections.items():
            templates = fit_variant(bank, np.arange(len(bank.metadata)), variants[name], SEED, CASES)
            save_model(directory / f"model_{study}.npz", templates, vad_config, bank.metadata.speaker.unique())


def verify_selected(bank, variant, templates):
    indices = np.arange(len(bank.metadata))
    groups, inputs = inference_inputs(bank, indices, variant)
    return pd.concat([
        prediction_rows(bank.metadata, vectors, templates[k], groups, variant, k=k)
        for _, vectors in inputs for k in K_VALUES
    ], ignore_index=True)

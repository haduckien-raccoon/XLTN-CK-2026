"""Bù nhiễu phổ trên từng WAV trước khi trích 39 MFCC cho Bài 4."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import librosa
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from word_audio import (
    N_MFCC, complete_mfcc, prepare_waveform, read_waveform, wav_paths,
)
from word_evaluation import export_em_history, export_evaluation, write_csv
from word_hmm import N_FOLDS, SEED, fit_recognizer, load_model, save_model
from word_v4 import _augment_train, _pack
from word_v5 import _read_v4, mel_bank


@dataclass(frozen=True)
class DenoiseConfig:
    edge_ms: int = 200
    guard_ms: int = 40
    min_noise_frames: int = 6
    strength: float = 1.0
    power_floor: float = 0.40


def _power_spectrum(signal, feature_config, *, center):
    return np.abs(librosa.stft(
        signal, n_fft=feature_config.n_fft, hop_length=feature_config.hop_length,
        win_length=feature_config.frame_length, window="hamming", center=center,
    )) ** 2


def _edge_noise(wave, segmentation, config, denoise):
    """Lấy trung vị phổ của các khung nằm ngoài vùng nói của chính WAV."""
    if segmentation.used_fallback:
        return None, 0, "vad_fallback"

    guard = config.sample_rate * denoise.guard_ms // 1000
    edge_length = config.sample_rate * denoise.edge_ms // 1000
    left_stop = min(edge_length, max(0, segmentation.start - guard))
    right_start = max(len(wave) - edge_length, min(len(wave), segmentation.stop + guard))
    centered = wave - wave.mean()
    peak = np.max(np.abs(centered[segmentation.start:segmentation.stop]))
    spectra = []
    for edge in (centered[:left_stop], centered[right_start:]):
        if len(edge) >= config.n_fft:
            emphasized = librosa.effects.preemphasis(edge / peak, coef=config.pre_emphasis)
            spectra.append(_power_spectrum(emphasized, config, center=False))

    frames = sum(matrix.shape[1] for matrix in spectra)
    if frames < denoise.min_noise_frames:
        return None, frames, "short_edges"
    profile = np.median(np.concatenate(spectra, axis=1), axis=1)
    if not np.any(profile > 1e-12):
        return None, frames, "silent_edges"
    return profile, frames, "applied"


def extract_v6(wave, config, denoise: DenoiseConfig, source="WAV"):
    """Giữ nguyên biên V1 và giới hạn mức suy hao công suất trước Mel."""
    wave = np.asarray(wave, dtype=np.float32)
    signal, normalized, segment = prepare_waveform(wave, config, source)
    power = _power_spectrum(signal, config, center=True)
    profile, noise_frames, status = _edge_noise(wave, segment, config, denoise)
    power_reduction_db = 0.0
    if profile is not None:
        reduced = np.maximum(power - denoise.strength * profile[:, None], denoise.power_floor * power)
        if reduced.sum() > 0:
            power_reduction_db = float(10 * np.log10(power.sum() / reduced.sum()))
        power = reduced

    bank = mel_bank(config.sample_rate, config.n_fft, config.n_mels, 1.0)
    mel = np.einsum("ft,mf->mt", power, bank, optimize=True)
    coeff = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
    features = complete_mfcc(coeff, normalized, config, source)
    return features, {
        "status": status, "noise_frames": noise_frames, "power_reduction_db": power_reduction_db,
    }


def prepare_v6(data, recipe, denoise):
    features, diagnostics = [], []
    # Ước lượng độc lập từng WAV. Không có tham số nào học từ các WAV khác.
    with threadpool_limits(limits=1):
        for i, path in enumerate(data.files):
            sequence, info = extract_v6(data.audio[i], recipe.features, denoise, path)
            features.append(sequence)
            diagnostics.append({"file": path, "speaker": data.speakers[i], **info})
    return _pack(features), diagnostics


def _train_features(data, features, train, recipe, augmentation, denoise, fold):
    def from_augmented_wave(_index, wave, source):
        return extract_v6(wave, recipe.features, denoise, source)[0]

    return _augment_train(
        data, train, recipe, augmentation, fold,
        original_features=features, augmented_features=from_augmented_wave,
    )


def _fit_fold(data, features, train, validation, recipe, augmentation, denoise, fold):
    if set(data.speakers[train]) & set(data.speakers[validation]):
        raise ValueError("Người nói train và validation phải tách riêng.")
    sequences, labels, counts, audit = _train_features(
        data, features, train, recipe, augmentation, denoise, fold,
    )
    held_out = set(data.speakers[validation])
    if any(row["donor_speaker"] in held_out or row["train_speaker"] in held_out for row in audit):
        raise ValueError(f"Nguồn tăng cường lệch fold {fold}.")
    recognizer = fit_recognizer(sequences, labels, recipe.hmm, recipe.em)
    score_types = recognizer.predict_both([features[i] for i in validation])
    counts["validation_original"] = len(validation)
    return fold, score_types[int(recipe.final_state)], counts


def _metrics(truth, baseline, predicted, mask):
    before = (truth == baseline)[mask]
    after = (truth == predicted)[mask]
    return {
        "total": int(mask.sum()), "v4_correct": int(before.sum()), "correct": int(after.sum()),
        "v4_accuracy_pct": 100 * float(before.mean()), "accuracy_pct": 100 * float(after.mean()),
        "delta_pp": 100 * float(after.mean() - before.mean()),
        "fixed": int((~before & after).sum()), "regressed": int((before & ~after).sum()),
    }


def validate_v6(data, features, diagnostics, recipe, augmentation, denoise, v4_dir, output_dir, jobs=5):
    truth = data.truth
    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(truth, groups=data.speakers))
    fold_ids = np.zeros(len(truth), dtype=int)
    for fold, (_, validation) in enumerate(folds, 1):
        fold_ids[validation] = fold
    baseline = _read_v4(data, fold_ids, v4_dir)
    predicted = np.zeros(len(truth), dtype=int)
    sizes = []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs, return_as="generator_unordered")(
            delayed(_fit_fold)(data, features, train, validation, recipe, augmentation, denoise, fold)
            for fold, (train, validation) in enumerate(folds, 1)
        )
        for fold, labels, counts in results:
            validation = folds[fold - 1][1]
            predicted[validation] = labels
            sizes.append(counts)
            print(f"Fold {fold} · V6-A {sum(labels == truth[validation])}/{len(validation)} WAV.", flush=True)

    speakers = sorted(set(data.speakers))
    all_files = np.ones(len(truth), dtype=bool)
    tables = {
        "comparison": [
            {"mode": "V4-Both", **_metrics(truth, baseline, baseline, all_files)},
            {"mode": "V6-A", **_metrics(truth, baseline, predicted, all_files)},
        ],
        "by_fold": [
            {"fold": fold, "speakers": " ".join(sorted(set(data.speakers[fold_ids == fold]))),
             **_metrics(truth, baseline, predicted, fold_ids == fold)}
            for fold in range(1, N_FOLDS + 1)
        ],
        "by_speaker": [
            {"speaker": speaker, **_metrics(truth, baseline, predicted, data.speakers == speaker)}
            for speaker in speakers
        ],
        "by_word": [
            {"word_id": f"{word:02d}", "word": label,
             **_metrics(truth, baseline, predicted, truth == word)} for word, label in data.labels.items()
        ],
        "denoise_by_speaker": [
            {
                "speaker": speaker,
                "applied": sum(row["status"] == "applied" for row in diagnostics if row["speaker"] == speaker),
                "median_noise_frames": float(np.median([
                    row["noise_frames"] for row in diagnostics if row["speaker"] == speaker
                ])),
                "median_power_reduction_db": float(np.median([
                    row["power_reduction_db"] for row in diagnostics if row["speaker"] == speaker
                ])),
            }
            for speaker in speakers
        ],
        "training_counts": sorted(sizes, key=lambda row: row["fold"]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output_dir / f"validation_{name}.csv", rows)
    write_csv(output_dir / "validation_by_file.csv", [
        {
            **info, "fold": int(fold), "true_id": f"{word:02d}", "true_label": data.labels[word],
            "v4_prediction": data.labels[old], "v6_prediction": data.labels[new],
            "v4_correct": int(old == word), "v6_correct": int(new == word),
        }
        for info, fold, word, old, new in zip(diagnostics, fold_ids, truth, baseline, predicted, strict=True)
    ])
    export_evaluation(
        output_dir, [Path(name) for name in data.files],
        list(zip(data.speakers, truth, strict=True)), predicted, data.labels, "validation", folds=fold_ids,
    )
    summary = {"seed": SEED, "n_folds": N_FOLDS, "n_mfcc": N_MFCC, "recipe": asdict(recipe),
               "augmentation": augmentation, "denoise": asdict(denoise), "comparison": tables["comparison"]}
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return tables


def refit_v6(data, features, recipe, augmentation, denoise, output_dir, jobs=6):
    sequences, labels, counts, _ = _train_features(
        data, features, np.arange(len(data.truth)), recipe, augmentation, denoise, fold=0,
    )
    recognizer = fit_recognizer(sequences, labels, recipe.hmm, recipe.em, jobs=jobs)
    recognizer.require_final_state = recipe.final_state
    save_model(output_dir / "model.joblib", recognizer, data.labels, recipe.features, recipe.hmm, em=recipe.em)
    export_em_history(output_dir, recognizer, data.labels)
    rows = []
    for word, model in recognizer.models.items():
        history = list(model.monitor_.history)
        rows.append({
            "word_id": f"{word:02d}", "word": data.labels[word], "iterations": len(history),
            "first_ll": history[0], "last_ll": history[-1], "ll_gain": history[-1] - history[0],
        })
    write_csv(output_dir / "em_summary.csv", rows)
    write_csv(output_dir / "refit_counts.csv", [counts])
    (output_dir / "denoise.json").write_text(
        json.dumps(asdict(denoise), indent=2) + "\n", encoding="utf-8",
    )
    return counts, rows


def recognize_v6(test_dir, model_dir):
    paths = wav_paths(test_dir)
    recognizer, labels, config = load_model(model_dir / "model.joblib")
    denoise = DenoiseConfig(**json.loads((model_dir / "denoise.json").read_text(encoding="utf-8")))
    with threadpool_limits(limits=1):
        extracted = [extract_v6(read_waveform(path, config), config, denoise, path) for path in paths]
        features, diagnostics = zip(*extracted, strict=True)
        predicted = recognizer.predict(features)
    return paths, predicted, labels, diagnostics

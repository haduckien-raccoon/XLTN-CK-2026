"""VTLN theo từng WAV cho Bài 4, dùng cấu hình huấn luyện đã chọn ở V4."""

import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import librosa
import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from word_audio import (
    FeatureConfig, N_MFCC, complete_mfcc, prepare_waveform, read_waveform, wav_paths,
)
from word_evaluation import export_em_history, export_evaluation, write_csv
from word_hmm import EMConfig, HMMConfig, N_FOLDS, SEED, fit_recognizer, load_model, save_model
from word_test import recognize
from word_v4 import Recipe, _augment_train

PILOT_EM = EMConfig(30, 0.05)
VTLN_MODES = ("V4", "V5-VTLN", "V5-Mix")


@dataclass(frozen=True)
class WarpConfig:
    factors: tuple[float, ...] = (1.0, 0.95, 1.05, 0.90, 1.10)
    top_labels: int = 3
    identity_penalty: float = 0.15
    warped_weight: float = 0.5


def load_v4_recipe(v4_dir):
    summary = json.loads((v4_dir / "validation_summary.json").read_text(encoding="utf-8"))
    spec = summary["recipe"]
    return Recipe(
        FeatureConfig(**spec["features"]), HMMConfig(**spec["hmm"]), EMConfig(**spec["em"]),
        spec["final_state"],
    ), summary["selected"]


@lru_cache(maxsize=64)
def mel_bank(sr: int, n_fft: int, n_mels: int, factor: float) -> np.ndarray:
    """Dời các điểm gãy tam giác bằng phép uốn tần số tuyến tính từng đoạn."""
    if factor == 1.0:
        return librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)
    high = sr / 2
    lower_knot = 100.0 * max(1.0, factor)
    upper_knot = (0.9 * high) * min(1.0, factor)
    knots = [0, lower_knot, upper_knot, high]
    mapped = [0, lower_knot / factor, upper_knot / factor, high]
    nominal = librosa.mel_frequencies(n_mels=n_mels + 2, fmin=0, fmax=high)
    centers = np.interp(nominal, knots, mapped)
    widths = np.diff(centers)
    frequencies = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    rising = (frequencies[None, :] - centers[:-2, None]) / widths[:-1, None]
    falling = (centers[2:, None] - frequencies[None, :]) / widths[1:, None]
    weights = np.maximum(0.0, np.minimum(rising, falling)).astype(np.float32)
    weights *= (2.0 / (centers[2:] - centers[:-2]))[:, None]
    return weights


def _prepare_spectrum(wave, config, source):
    signal, normalized, _ = prepare_waveform(wave, config, source)
    power = np.abs(librosa.stft(
        signal, n_fft=config.n_fft, hop_length=config.hop_length,
        win_length=config.frame_length, window="hamming",
    )) ** 2
    return power, normalized


def _features_at_factor(power, normalized, config, factor, source):
    bank = mel_bank(config.sample_rate, config.n_fft, config.n_mels, factor)
    mel = np.einsum("ft,mf->mt", power, bank, optimize=True)
    coeff = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
    return complete_mfcc(coeff, normalized, config, source)


def warped_features(wave, config, factor, source="WAV"):
    power, normalized = _prepare_spectrum(wave, config, source)
    return _features_at_factor(power, normalized, config, factor, source)


def _choose_warp(wave, source, pilot, config, warp, hypotheses, identity):
    """Ước lượng alpha dựa trên likelihood và prior yếu quanh 1."""
    power, normalized = _prepare_spectrum(wave, config, source)
    winner, selected, best = 1.0, identity, -np.inf
    for factor in warp.factors:
        seq = (identity if factor == 1.0 else
               _features_at_factor(power, normalized, config, factor, source))
        standardized = pilot.scaler.transform(seq)
        log_score = max(pilot.models[word].score(standardized) for word in hypotheses) / len(seq)
        regularized = log_score - warp.identity_penalty * ((factor - 1) / 0.05) ** 2
        if regularized > best:
            winner, selected, best = factor, seq, regularized
    return winner, selected


def _fit_pair(data, train, recipe, mode, warp, fold, jobs=1):
    # HMM tham chiếu gọn hơn, chỉ huấn luyện với WAV gốc của cùng tập train.
    pilot_hmm = HMMConfig(recipe.hmm.n_states, 1)
    pilot = fit_recognizer([data.features[i] for i in train], data.truth[train], pilot_hmm, PILOT_EM, jobs=jobs)
    factors, warped_originals = {}, {}
    for i in train:
        factors[i], warped_originals[i] = _choose_warp(
            data.audio[i], data.files[i], pilot, recipe.features, warp,
            (int(data.truth[i]),), data.features[i],
        )

    def extract_augmented(index, waveform, source):
        return warped_features(waveform, recipe.features, factors[index], source)

    sequences, labels, counts, _ = _augment_train(
        data, train, recipe, mode, fold,
        original_features=warped_originals, augmented_features=extract_augmented,
    )
    recognizer = fit_recognizer(sequences, labels, recipe.hmm, recipe.em, jobs=jobs)
    recognizer.require_final_state = recipe.final_state
    return pilot, recognizer, factors, counts


def _select_warps(waves, sources, identity, pilot, config, warp):
    word_ids = np.array(list(pilot.models))
    pilot_scores = pilot.score_both(identity)[0]
    factors, warped = [], []
    for i, (wave, source, seq) in enumerate(zip(waves, sources, identity, strict=True)):
        order = np.argsort(-pilot_scores[i], kind="stable")[:warp.top_labels]
        alpha, features = _choose_warp(wave, source, pilot, config, warp, word_ids[order], seq)
        factors.append(alpha)
        warped.append(features)
    return factors, warped


def _predict_warped(waves, sources, identity, pilot, recognizer, config, warp):
    factors, warped = _select_warps(waves, sources, identity, pilot, config, warp)
    final_ids = np.array(list(recognizer.models))
    score_type = int(recognizer.require_final_state)
    warped_scores = recognizer.score_both(warped)[score_type]
    identity_scores = recognizer.score_both(identity)[score_type]
    mixed = warp.warped_weight * warped_scores + (1.0 - warp.warped_weight) * identity_scores
    return factors, final_ids[warped_scores.argmax(axis=1)], final_ids[mixed.argmax(axis=1)]


def _evaluate_fold(data, train, validation, recipe, mode, warp, fold):
    if set(data.speakers[train]) & set(data.speakers[validation]):
        raise ValueError("Người nói trong hai phần của một fold phải khác nhau.")
    pilot, recognizer, train_factors, counts = _fit_pair(data, train, recipe, mode, warp, fold)
    factors, warped, mixed = _predict_warped(
        [data.audio[i] for i in validation], [data.files[i] for i in validation],
        [data.features[i] for i in validation], pilot, recognizer, recipe.features, warp,
    )
    counts["validation_original"] = len(validation)
    counts["pilot_original"] = len(train)
    counts["warped_train_original"] = sum(alpha != 1.0 for alpha in train_factors.values())
    return fold, factors, warped, mixed, counts


def _read_v4(data, fold_ids, v4_dir):
    path = v4_dir / "validation_predictions.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    by_file = {row["file"].replace("\\", "/"): row for row in rows}
    if len(rows) != len(by_file) or set(by_file) != set(data.files):
        raise ValueError("Danh sách tệp V4 và V5 phải khớp để so sánh.")
    labels = []
    for path, speaker, truth, fold in zip(data.files, data.speakers, data.truth, fold_ids, strict=True):
        row = by_file[path]
        if (row["speaker"] != speaker or int(row["true_id"]) != truth
                or row["true_label"] != data.labels[truth] or int(row["fold"]) != fold):
            raise ValueError(f"Dự đoán V4 lệch nhãn hoặc fold tại {path}.")
        labels.append(int(row["predicted_id"]))
    summary = json.loads((v4_dir / "validation_summary.json").read_text(encoding="utf-8"))
    expected = next(row["correct"] for row in summary["candidates"] if row["mode"] == summary["selected"])
    if sum(label == truth for label, truth in zip(labels, data.truth, strict=True)) != expected:
        raise ValueError("Tổng dự đoán đúng của V4 lệch báo cáo.")
    return np.asarray(labels)


def _metrics(truth, baseline, predicted, mask):
    old, new = (truth == baseline)[mask], (truth == predicted)[mask]
    return {
        "total": int(mask.sum()), "v4_correct": int(old.sum()), "correct": int(new.sum()),
        "v4_accuracy_pct": 100 * float(old.mean()), "accuracy_pct": 100 * float(new.mean()),
        "delta_pp": 100 * float(new.mean() - old.mean()),
        "fixed": int((~old & new).sum()), "regressed": int((old & ~new).sum()),
    }


def validate_v5(data, recipe, augmentation, warp, v4_dir, output_dir, jobs=5):
    truth = data.truth
    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(truth, groups=data.speakers))
    fold_ids = np.zeros(len(truth), dtype=int)
    for fold, (_, validation) in enumerate(folds, 1):
        fold_ids[validation] = fold
    baseline = _read_v4(data, fold_ids, v4_dir)
    all_alphas = np.ones(len(truth))
    predictions = {"V4": baseline, **{mode: np.zeros(len(truth), dtype=int) for mode in VTLN_MODES[1:]}}
    sizes = []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        completed = Parallel(n_jobs=jobs, return_as="generator_unordered")(
            delayed(_evaluate_fold)(data, train, validation, recipe, augmentation, warp, fold)
            for fold, (train, validation) in enumerate(folds, 1)
        )
        for fold, factors, warped, mixed, counts in completed:
            validation = folds[fold - 1][1]
            all_alphas[validation] = factors
            predictions["V5-VTLN"][validation] = warped
            predictions["V5-Mix"][validation] = mixed
            sizes.append(counts)
            print(f"Fold {fold} · V5-VTLN {sum(warped == truth[validation])}/208 · "
                  f"V5-Mix {sum(mixed == truth[validation])}/208", flush=True)
    winner = max(VTLN_MODES, key=lambda mode: int((predictions[mode] == truth).sum()))
    candidate = max(VTLN_MODES[1:], key=lambda mode: int((predictions[mode] == truth).sum()))
    validation_pred = predictions[winner]
    tables = {
        "candidates": [
            {"mode": mode, **_metrics(truth, baseline, predictions[mode], np.ones(len(truth), dtype=bool))}
            for mode in VTLN_MODES
        ],
        "by_fold": [
            {"fold": fold, "speakers": " ".join(sorted(set(data.speakers[fold_ids == fold]))),
             **{mode: 100 * float((predictions[mode] == truth)[fold_ids == fold].mean()) for mode in VTLN_MODES}}
            for fold in range(1, N_FOLDS + 1)
        ],
        "by_speaker": [
            {"speaker": speaker, **_metrics(truth, baseline, validation_pred, data.speakers == speaker)}
            for speaker in sorted(set(data.speakers))
        ],
        "by_word": [
            {"word_id": f"{word:02d}", "word": label,
             **_metrics(truth, baseline, validation_pred, truth == word)} for word, label in data.labels.items()
        ],
        "training_counts": sorted(sizes, key=lambda row: row["fold"]),
        "warp_histogram": [
            {"alpha": alpha, "validation_wavs": int((all_alphas == alpha).sum())}
            for alpha in sorted(warp.factors)
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output_dir / f"validation_{name}.csv", rows)
    export_evaluation(
        output_dir, [Path(name) for name in data.files],
        list(zip(data.speakers, truth, strict=True)), validation_pred, data.labels, "validation", folds=fold_ids,
    )
    write_csv(output_dir / "validation_all_predictions.csv", [
        {"file": name, "speaker": speaker, "fold": int(fold), "alpha": float(alpha),
         "true_id": f"{word:02d}", "true_label": data.labels[word],
         **{mode: data.labels[predictions[mode][i]] for mode in VTLN_MODES}}
        for i, (name, speaker, fold, alpha, word) in enumerate(zip(
            data.files, data.speakers, fold_ids, all_alphas, truth, strict=True,
        ))
    ])
    summary = {
        "seed": SEED, "n_folds": N_FOLDS, "n_mfcc": N_MFCC, "recipe": asdict(recipe),
        "augmentation": augmentation, "warp": asdict(warp), "selected": winner,
        "best_vtln": candidate, "candidates": tables["candidates"],
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return winner, candidate, tables


def _copy_model(source, destination):
    with NamedTemporaryFile(dir=destination.parent, prefix=".model-", delete=False) as temp:
        staged = Path(temp.name)
    try:
        shutil.copyfile(source, staged)
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def refit_v5(data, recipe, augmentation, warp, winner, candidate, v4_dir, output_dir, jobs=6):
    pilot, recognizer, factors, counts = _fit_pair(
        data, np.arange(len(data.truth)), recipe, augmentation, warp, fold=0, jobs=jobs,
    )
    save_model(output_dir / "pilot.joblib", pilot, data.labels, recipe.features,
               HMMConfig(recipe.hmm.n_states, 1), em=PILOT_EM)
    candidate_name = "vtln_candidate.joblib" if winner == "V4" else "model.joblib"
    save_model(output_dir / candidate_name, recognizer, data.labels, recipe.features, recipe.hmm, em=recipe.em)
    if winner == "V4":
        _copy_model(v4_dir / "model.joblib", output_dir / "model.joblib")
    manifest = {"selected": winner, "candidate_mode": candidate, "candidate_file": candidate_name,
                "warp": asdict(warp)}
    (output_dir / "deployment.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    counts["warped_train_original"] = sum(alpha != 1.0 for alpha in factors.values())
    write_csv(output_dir / "refit_counts.csv", [counts])
    write_csv(output_dir / "refit_warps.csv", [
        {"file": data.files[i], "speaker": data.speakers[i], "alpha": alpha}
        for i, alpha in factors.items()
    ])
    export_em_history(output_dir, recognizer, data.labels)
    em_rows = []
    for word, model in recognizer.models.items():
        history = list(model.monitor_.history)
        em_rows.append({
            "word_id": f"{word:02d}", "word": data.labels[word], "iterations": len(history),
            "first_ll": history[0], "last_ll": history[-1], "ll_gain": history[-1] - history[0],
        })
    write_csv(output_dir / "em_summary.csv", em_rows)
    return counts, em_rows


def recognize_v5(test_dir, model_dir, *, use_vtln_candidate=False):
    manifest = json.loads((model_dir / "deployment.json").read_text(encoding="utf-8"))
    selected = manifest["candidate_mode"] if use_vtln_candidate else manifest["selected"]
    model_name = manifest["candidate_file"] if use_vtln_candidate else "model.joblib"
    if selected == "V4":
        paths, predictions, labels = recognize(test_dir, model_dir / model_name)
        return paths, predictions, labels, [1.0] * len(paths), selected
    recognizer, labels, config = load_model(model_dir / model_name)
    paths = wav_paths(test_dir)
    with threadpool_limits(limits=1):
        waves = [read_waveform(path, config) for path in paths]
        identity = [warped_features(wave, config, 1.0, path)
                    for wave, path in zip(waves, paths, strict=True)]
        warp = WarpConfig(**manifest["warp"])
        pilot, _, _ = load_model(model_dir / "pilot.joblib")
        factors, warped, mixed = _predict_warped(waves, paths, identity, pilot, recognizer, config, warp)
    predictions = warped if selected == "V5-VTLN" else mixed
    return paths, predictions, labels, factors, selected

"""Thích nghi fMLLR chỉ dịch C1–C12 từ dự đoán lượt đầu GMM–HMM."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from word_audio import N_MFCC, extract_features, wav_paths
from word_evaluation import export_evaluation, write_csv
from word_hmm import N_FOLDS, SEED, fit_recognizer, load_model
from word_v4 import _augment_train
from word_v5 import _copy_model, _read_v4

STATIC = slice(1, 13)
BASELINE = "V4-Both"
MODES = (BASELINE, "V7-Top1", "V7-Top3", "V7-Top3-Gated")


@dataclass(frozen=True)
class AdaptConfig:
    prior_frames: float = 48.0
    max_shift_std: float = 0.40
    top3_temperature: float = 0.50
    gate_scale: float = 0.60


def _joint_posteriors(model, standardized):
    """P(trạng thái, thành phần Gauss | chuỗi, HMM của một từ)."""
    _, state_posteriors = model.score_samples(standardized)
    variances = model.covars_
    if model.covariance_type != "diag" or not np.all(variances > 0):
        raise ValueError("V7 cần GMM có phương sai đường chéo dương.")
    residual = standardized[:, None, None, :] - model.means_[None, :, :, :]
    log_normal = -0.5 * (
        np.sum(residual**2 / variances, axis=-1) + np.log(2 * np.pi * variances).sum(axis=-1)
    )
    with np.errstate(divide="ignore"):
        log_components = log_normal + np.log(model.weights_)
    return state_posteriors[:, :, None] * softmax(log_components, axis=2)


def _offset_stats(model, standardized):
    gamma = _joint_posteriors(model, standardized)
    precision = 1.0 / model.covars_[:, :, STATIC]
    weighted = gamma[:, :, :, None] * precision
    target = model.means_[None, :, :, STATIC] - standardized[:, None, None, STATIC]
    return (weighted * target).sum(axis=(0, 1, 2)), weighted.sum(axis=(0, 1, 2))


def _regularized_offset(numerator, precision, frames, config, gate=1.0):
    # Mức co theo số khung tương đương prior zero-mean theo precision trung bình.
    raw = numerator / (precision * (1.0 + config.prior_frames / frames))
    return np.clip(raw * gate, -config.max_shift_std, config.max_shift_std)


def _apply_offset(sequence, offset, scale):
    # Ước lượng b trong hệ tọa độ StandardScaler, đổi lại đơn vị đầu vào trước khi chấm.
    shifted = sequence.copy()
    shifted[:, STATIC] += offset * scale[STATIC]
    return shifted


def compare_v7(recognizer, sequences, config):
    """Dự đoán V4 và ba cách thích nghi. Hàm chỉ nhận đặc trưng của từng WAV."""
    word_ids = np.asarray(list(recognizer.models))
    score_type = int(recognizer.require_final_state)
    first = recognizer.score_both(sequences)[score_type]
    predictions = {BASELINE: word_ids[first.argmax(axis=1)]}
    transformed = {mode: [] for mode in MODES[1:]}
    diagnostics = []
    for sequence, scores in zip(sequences, first, strict=True):
        ranked = np.argsort(-scores, kind="stable")
        top = ranked[np.isfinite(scores[ranked])][:3]
        words = word_ids[top]
        frames = len(sequence)
        standardized = recognizer.scaler.transform(sequence)
        stats = [_offset_stats(recognizer.models[word], standardized) for word in words]
        numerator, precision = (np.stack(block) for block in zip(*stats, strict=True))
        per_frame = (scores[top] - scores[top[0]]) / frames
        weights = softmax(per_frame / config.top3_temperature)
        top3_numerator, top3_precision = weights @ numerator, weights @ precision
        margin = float(-per_frame[1]) if len(top) > 1 else 0.0
        gate = float(np.tanh(margin / config.gate_scale))
        offsets = {
            "V7-Top1": _regularized_offset(numerator[0], precision[0], frames, config),
            "V7-Top3": _regularized_offset(top3_numerator, top3_precision, frames, config),
            "V7-Top3-Gated": _regularized_offset(top3_numerator, top3_precision, frames, config, gate),
        }
        diagnostics.append({
            "frames": frames, "hypotheses": [int(word) for word in words],
            "margin_per_frame": margin, "gate": gate, "offsets": offsets,
        })
        for mode, offset in offsets.items():
            transformed[mode].append(_apply_offset(sequence, offset, recognizer.scaler.scale_))

    for mode, features in transformed.items():
        scores = recognizer.score_both(features)[score_type]
        predictions[mode] = word_ids[scores.argmax(axis=1)]
    return predictions, diagnostics


def _fit_fold(data, train, validation, recipe, augmentation, config, fold):
    held_out = set(data.speakers[validation])
    if held_out & set(data.speakers[train]):
        raise ValueError(f"Người nói train và validation trùng trong fold {fold}.")
    features, labels, counts, audit = _augment_train(data, train, recipe, augmentation, fold)
    if any(row["donor_speaker"] in held_out or row["train_speaker"] in held_out for row in audit):
        raise ValueError(f"Nguồn tăng cường lệch fold {fold}.")
    recognizer = fit_recognizer(features, labels, recipe.hmm, recipe.em)
    recognizer.require_final_state = recipe.final_state
    predictions, diagnostics = compare_v7(recognizer, [data.features[i] for i in validation], config)
    counts["validation_original"] = len(validation)
    return fold, predictions, diagnostics, counts


def _metrics(truth, baseline, predicted, mask):
    before, after = (truth == baseline)[mask], (truth == predicted)[mask]
    return {
        "total": int(mask.sum()), "v4_correct": int(before.sum()), "correct": int(after.sum()),
        "v4_accuracy_pct": 100 * float(before.mean()), "accuracy_pct": 100 * float(after.mean()),
        "delta_pp": 100 * float(after.mean() - before.mean()),
        "fixed": int((~before & after).sum()), "regressed": int((before & ~after).sum()),
    }


def _diagnostic_row(info, mode, labels):
    offset = info["offsets"][mode]
    return {
        "frames": info["frames"], "first_pass_top3": " / ".join(labels[word] for word in info["hypotheses"]),
        "margin_per_frame": info["margin_per_frame"], "gate": info["gate"],
        "offset_rms_std": float(np.sqrt(np.mean(offset**2))),
        **{f"shift_c{i:02d}_std": float(value) for i, value in enumerate(offset, 1)},
    }


def validate_v7(data, recipe, augmentation, config, v4_dir, output_dir, jobs=5):
    truth = data.truth
    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(truth, groups=data.speakers))
    fold_ids = np.zeros(len(truth), dtype=int)
    for fold, (_, validation) in enumerate(folds, 1):
        fold_ids[validation] = fold
    cached = _read_v4(data, fold_ids, v4_dir)

    predictions = {mode: np.zeros(len(truth), dtype=int) for mode in MODES}
    diagnostics = {}
    sizes = []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs, return_as="generator_unordered")(
            delayed(_fit_fold)(data, train, validation, recipe, augmentation, config, fold)
            for fold, (train, validation) in enumerate(folds, 1)
        )
        for fold, outputs, info, counts in results:
            validation = folds[fold - 1][1]
            sizes.append(counts)
            diagnostics.update(zip(validation, info, strict=True))
            for mode in MODES:
                predictions[mode][validation] = outputs[mode]
            print(f"Fold {fold} · " + " · ".join(
                f"{mode} {sum(outputs[mode] == truth[validation])}/{len(validation)}"
                for mode in MODES
            ), flush=True)

    baseline = predictions[BASELINE]
    mismatch = int((baseline != cached).sum())
    best_v7 = max(MODES[1:], key=lambda mode: int((predictions[mode] == truth).sum()))
    winner = max(MODES, key=lambda mode: int((predictions[mode] == truth).sum()))
    selected = predictions[best_v7]
    speakers = sorted(set(data.speakers))
    tables = {
        "comparison": [
            {"mode": mode, **_metrics(truth, baseline, predictions[mode], np.ones(len(truth), dtype=bool))}
            for mode in MODES
        ],
        "by_fold": [
            {"fold": fold, "speakers": " ".join(sorted(set(data.speakers[fold_ids == fold]))),
             **{mode: 100 * float((predictions[mode] == truth)[fold_ids == fold].mean()) for mode in MODES}}
            for fold in range(1, N_FOLDS + 1)
        ],
        "by_speaker": [
            {"speaker": speaker, **_metrics(truth, baseline, selected, data.speakers == speaker)}
            for speaker in speakers
        ],
        "by_word": [
            {"word_id": f"{word:02d}", "word": label, **_metrics(truth, baseline, selected, truth == word)}
            for word, label in data.labels.items()
        ],
        "training_counts": sorted(sizes, key=lambda row: row["fold"]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output_dir / f"validation_{name}.csv", rows)
    write_csv(output_dir / "validation_by_file.csv", [
        {
            "file": filename, "speaker": speaker, "fold": int(fold),
            "true_id": f"{word:02d}", "true_label": data.labels[word],
            **{mode: data.labels[predictions[mode][i]] for mode in MODES},
            **_diagnostic_row(diagnostics[i], best_v7, data.labels),
        }
        for i, (filename, speaker, fold, word) in enumerate(
            zip(data.files, data.speakers, fold_ids, truth, strict=True)
        )
    ])
    export_evaluation(
        output_dir, [Path(filename) for filename in data.files],
        list(zip(data.speakers, truth, strict=True)), selected, data.labels, "validation", folds=fold_ids,
    )
    summary = {
        "seed": SEED, "n_folds": N_FOLDS, "n_mfcc": N_MFCC,
        "recipe": asdict(recipe), "augmentation": augmentation, "adaptation": asdict(config),
        "baseline_mismatch": mismatch, "best_v7": best_v7, "best_overall": winner,
        "comparison": tables["comparison"],
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return tables, summary


def export_v7(v4_dir, output_dir, summary):
    """Dùng lại 52 HMM đã refit trên A–T và lưu tham số thích nghi riêng."""
    _copy_model(v4_dir / "model.joblib", output_dir / "model.joblib")
    deployment = {"mode": summary["best_v7"], "adaptation": summary["adaptation"]}
    (output_dir / "deployment.json").write_text(
        json.dumps(deployment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return deployment


def recognize_v7(test_dir, model_dir, *, use_v4_baseline=False):
    recognizer, labels, config = load_model(model_dir / "model.joblib")
    deployment = json.loads((model_dir / "deployment.json").read_text(encoding="utf-8"))
    mode = BASELINE if use_v4_baseline else deployment["mode"]
    paths = wav_paths(test_dir)
    with threadpool_limits(limits=1):
        sequences = [extract_features(path, config) for path in paths]
        if mode == BASELINE:
            return paths, recognizer.predict(sequences), labels, None, mode
        predictions, diagnostics = compare_v7(recognizer, sequences, AdaptConfig(**deployment["adaptation"]))
    return paths, predictions[mode], labels, [
        _diagnostic_row(row, mode, labels) for row in diagnostics
    ], mode

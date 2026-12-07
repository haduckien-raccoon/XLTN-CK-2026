"""Kết hợp log-likelihood theo khung của hai bộ GMM–HMM V4 và V5."""

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from word_audio import N_MFCC, WORD_IDS, extract_waveform_features, read_waveform, wav_paths
from word_evaluation import export_evaluation, write_csv
from word_hmm import N_FOLDS, SEED, fit_recognizer, load_model
from word_v4 import _augment_train
from word_v5 import WarpConfig, _copy_model, _fit_pair, _metrics, _read_v4, _select_warps

WEIGHTS = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 1.00)
FIXED_WEIGHT = 0.20


@dataclass
class ScoreBatch:
    log_likelihood: np.ndarray
    frames: np.ndarray

    @property
    def per_frame(self):
        return self.log_likelihood / self.frames[:, None]


def _score(recognizer, sequences):
    columns = [list(recognizer.models).index(word) for word in WORD_IDS]
    raw = recognizer.score_both(sequences)[int(recognizer.require_final_state)][:, columns]
    if not np.isfinite(raw).all():
        raise ValueError("V8 cần log-likelihood hữu hạn cho cả 52 từ.")
    return ScoreBatch(raw, np.asarray([len(sequence) for sequence in sequences]))


def _fuse(v4, v5, weight):
    if not 0 <= weight <= 1:
        raise ValueError("Trọng số V5 phải nằm trong [0, 1].")
    return (1.0 - weight) * v4.per_frame + weight * v5.per_frame


def _word_predictions(scores):
    return np.asarray(WORD_IDS)[scores.argmax(axis=1)]


def _name(weight):
    return {0: "V4-Both", 1: "V5-VTLN"}.get(weight, f"V8-{weight:.2f}")


def _fit_v4_fold(data, train, validation, recipe, augmentation, fold):
    features, labels, counts, _ = _augment_train(data, train, recipe, augmentation, fold)
    model = fit_recognizer(features, labels, recipe.hmm, recipe.em)
    model.require_final_state = recipe.final_state
    return "v4", fold, _score(model, [data.features[i] for i in validation]), counts, None


def _fit_v5_fold(data, train, validation, recipe, augmentation, fold, warp):
    pilot, model, _, counts = _fit_pair(data, train, recipe, augmentation, warp, fold)
    alpha, warped = _select_warps(
        [data.audio[i] for i in validation], [data.files[i] for i in validation],
        [data.features[i] for i in validation], pilot, recipe.features, warp,
    )
    return "v5", fold, _score(model, warped), counts, alpha


def _check_v5(data, v5_dir, groups, factors, predictions):
    path = v5_dir / "validation_all_predictions.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    by_file = {row["file"]: row for row in rows}
    if len(rows) != len(by_file) or set(by_file) != set(data.files):
        raise ValueError("Danh sách WAV V5–V8 lệch nhau.")
    mismatch = 0
    for i, name in enumerate(data.files):
        row = by_file[name]
        if (int(row["fold"]) != groups[i] or int(row["true_id"]) != data.truth[i]
                or row["speaker"] != data.speakers[i]):
            raise ValueError(f"Fold hoặc nhãn V5 khác tại {name}.")
        mismatch += (float(row["alpha"]) != factors[i]
                     or row["V5-VTLN"] != data.labels[predictions[i]])
    return int(mismatch)


def export_scores(path, files, labels, batches, alpha, weight, *, folds=None):
    v4, v5 = batches
    normal4, normal5 = v4.per_frame, v5.per_frame
    fused = _fuse(v4, v5, weight)
    write_csv(path, [
        {
            "file": str(name), **({"fold": int(folds[i])} if folds is not None else {}),
            "word_id": f"{word:02d}", "word": labels[word],
            "alpha": float(alpha[i]), "frames_v4": int(v4.frames[i]), "frames_v5": int(v5.frames[i]),
            "v4_log_likelihood": float(v4.log_likelihood[i, col]),
            "v5_log_likelihood": float(v5.log_likelihood[i, col]),
            "v4_per_frame": float(normal4[i, col]), "v5_per_frame": float(normal5[i, col]),
            "v5_weight": weight, "fused_score": float(fused[i, col]),
        }
        for i, name in enumerate(files)
        for col, word in enumerate(WORD_IDS)
    ])


def _train_folds(data, recipe, augmentation, warp, jobs):
    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(data.truth, groups=data.speakers))
    groups = np.zeros(len(data.truth), dtype=int)
    for fold, (train, validation) in enumerate(folds, 1):
        if set(data.speakers[train]) & set(data.speakers[validation]):
            raise ValueError(f"Người nói train và validation trùng trong fold {fold}.")
        groups[validation] = fold

    batches = {stream: ScoreBatch(np.empty((len(groups), len(WORD_IDS))), np.zeros(len(groups), dtype=int))
               for stream in ("v4", "v5")}
    factors = np.empty(len(groups))
    sizes = {}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs, return_as="generator_unordered")([
            *(delayed(_fit_v5_fold)(data, train, valid, recipe, augmentation, fold, warp)
              for fold, (train, valid) in enumerate(folds, 1)),
            *(delayed(_fit_v4_fold)(data, train, valid, recipe, augmentation, fold)
              for fold, (train, valid) in enumerate(folds, 1)),
        ])
        for stream, fold, batch, counts, alpha in results:
            validation = folds[fold - 1][1]
            batches[stream].log_likelihood[validation] = batch.log_likelihood
            batches[stream].frames[validation] = batch.frames
            sizes[fold, stream] = counts
            if stream == "v5":
                factors[validation] = alpha
            correct = sum(_word_predictions(batch.per_frame) == data.truth[validation])
            print(f"Fold {fold} · {stream.upper()} {correct}/{len(validation)}", flush=True)
    if any((batch.frames <= 0).any() for batch in batches.values()):
        raise ValueError("Thiếu kết quả chấm điểm validation.")
    sizes = [
        {"fold": fold, "validation_original": int((groups == fold).sum()),
         "train_original": sizes[fold, "v4"]["train_original"],
         "v4_train_total": sizes[fold, "v4"]["train_total"],
         "v5_train_total": sizes[fold, "v5"]["train_total"],
         "v5_pilot_original": sizes[fold, "v5"]["train_original"]}
        for fold in range(1, N_FOLDS + 1)
    ]
    return groups, (batches["v4"], batches["v5"]), factors, sizes


def validate_v8(data, recipe, augmentation, warp, v4_dir, v5_dir, output_dir, jobs=8):
    truth = data.truth
    groups, batches, factors, sizes = _train_folds(data, recipe, augmentation, warp, jobs)
    predictions = {weight: _word_predictions(_fuse(*batches, weight)) for weight in WEIGHTS}
    v4, v5 = predictions[0.0], predictions[1.0]
    mismatch4 = int((v4 != _read_v4(data, groups, v4_dir)).sum())
    mismatch5 = _check_v5(data, v5_dir, groups, factors, v5)
    if mismatch4 or mismatch5:
        raise ValueError(f"Không tái lập được mốc đối chiếu. V4 lệch {mismatch4} WAV, V5 lệch {mismatch5} WAV.")

    best = max(WEIGHTS[1:-1], key=lambda weight: int((predictions[weight] == truth).sum()))
    selected = predictions[best]
    all_wavs = np.ones(len(truth), dtype=bool)
    tables = {
        "comparison": [
            {"mode": _name(weight), "v5_weight": weight, **_metrics(truth, v4, guess, all_wavs)}
            for weight, guess in predictions.items()
        ],
        "by_fold": [
            {"fold": fold, "speakers": " ".join(sorted(set(data.speakers[groups == fold]))),
             **{_name(weight): 100 * float((guess == truth)[groups == fold].mean())
                for weight, guess in predictions.items()}}
            for fold in range(1, N_FOLDS + 1)
        ],
        "by_speaker": [
            {"speaker": speaker, **_metrics(truth, v4, selected, data.speakers == speaker)}
            for speaker in sorted(set(data.speakers))
        ],
        "by_word": [
            {"word_id": f"{word:02d}", "word": label, **_metrics(truth, v4, selected, truth == word)}
            for word, label in data.labels.items()
        ],
        "training_counts": sizes,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        write_csv(output_dir / f"validation_{key}.csv", rows)
    export_scores(output_dir / "validation_scores.csv", data.files, data.labels, batches, factors, best, folds=groups)
    write_csv(output_dir / "validation_by_file.csv", [
        {
            "file": filename, "speaker": speaker, "fold": int(fold), "true_id": f"{word:02d}",
            "true_label": data.labels[word], "alpha": float(factors[i]),
            **{_name(weight): data.labels[guess[i]] for weight, guess in predictions.items()},
        }
        for i, (filename, speaker, fold, word) in enumerate(zip(data.files, data.speakers, groups, truth, strict=True))
    ])
    export_evaluation(
        output_dir, [Path(name) for name in data.files], list(zip(data.speakers, truth, strict=True)),
        selected, data.labels, "validation", folds=groups,
    )
    winner = max(WEIGHTS, key=lambda weight: int((predictions[weight] == truth).sum()))
    summary = {
        "seed": SEED, "n_folds": N_FOLDS, "n_mfcc": N_MFCC, "recipe": asdict(recipe),
        "augmentation": augmentation, "warp": asdict(warp), "fixed_v5_weight": FIXED_WEIGHT,
        "selected_v5_weight": best, "best_v8": _name(best), "best_overall": _name(winner),
        "reproduction_mismatch": {"v4": mismatch4, "v5": mismatch5},
        "v4_v5_disagreements": int((v4 != v5).sum()),
        "oracle_correct": int(((v4 == truth) | (v5 == truth)).sum()),
        "comparison": tables["comparison"],
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return tables, summary


def export_v8(v4_dir, v5_dir, output_dir, summary):
    v5 = json.loads((v5_dir / "deployment.json").read_text(encoding="utf-8"))
    for source, name in (
        (v4_dir / "model.joblib", "v4.joblib"),
        (v5_dir / v5["candidate_file"], "v5.joblib"),
        (v5_dir / "pilot.joblib", "pilot.joblib"),
    ):
        _copy_model(source, output_dir / name)
    config = {"weight": summary["selected_v5_weight"], "warp": summary["warp"]}
    (output_dir / "deployment.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return config


def recognize_v8(test_dir, model_dir):
    settings = json.loads((model_dir / "deployment.json").read_text(encoding="utf-8"))
    weight = settings["weight"]
    v4_model, labels, config = load_model(model_dir / "v4.joblib")
    v5_model, v5_labels, v5_config = load_model(model_dir / "v5.joblib")
    pilot, pilot_labels, pilot_config = load_model(model_dir / "pilot.joblib")
    if v5_config != config or v5_labels != labels or pilot_config != config or pilot_labels != labels:
        raise ValueError("Hai hệ HMM và pilot phải dùng cùng cấu hình MFCC và 52 nhãn.")
    paths = wav_paths(test_dir)
    with threadpool_limits(limits=1):
        waves = [read_waveform(path, config) for path in paths]
        identity = [extract_waveform_features(wave, config, path)[0]
                    for wave, path in zip(waves, paths, strict=True)]
        factors, warped = _select_warps(waves, paths, identity, pilot, config, WarpConfig(**settings["warp"]))
        batches = (_score(v4_model, identity), _score(v5_model, warped))
        predictions = _word_predictions(_fuse(*batches, weight))
    return paths, predictions, labels, batches, factors, weight

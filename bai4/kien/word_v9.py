"""Maximum mutual information cho 52 GMM–HMM của Bài 4."""

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from hmmlearn import _hmmc
from joblib import Parallel, delayed, parallel_config
import numpy as np
from scipy.special import logsumexp
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from word_audio import N_MFCC
from word_evaluation import export_evaluation, write_csv
from word_hmm import N_FOLDS, SEED, fit_recognizer, load_model, save_model
from word_v4 import _augment_train
from word_v5 import _metrics, _read_v4

BASELINE = "V4-Both"
CORPORA = ("Orig", "Speed")
CHECKPOINTS = (1, 2, 4)
TARGET_PAIRS = (("Kế", "Tiếp"), ("Tới", "Tươi"))


@dataclass(frozen=True)
class MMIConfig:
    acoustic_scale: float = 0.10
    smoothing: float = 200.0
    den_multiplier: float = 2.0
    min_posterior: float = 1e-12


@dataclass
class TrainingBatch:
    frames: np.ndarray
    square: np.ndarray
    boundaries: np.ndarray
    labels: np.ndarray

    @classmethod
    def from_sequences(cls, recognizer, features, labels):
        frames = recognizer.scaler.transform(np.concatenate(features))
        boundaries = np.r_[0, np.cumsum([len(sequence) for sequence in features])]
        return cls(frames, frames**2, boundaries, np.asarray(labels))

    def span(self, index):
        return slice(self.boundaries[index], self.boundaries[index + 1])


def _emissions(model, batch):
    shape = model.means_.shape
    means = model.means_.reshape(-1, shape[-1])
    variances = model.covars_.reshape(means.shape)
    inv = 1.0 / variances
    with np.errstate(divide="ignore"):
        constant = np.log(model.weights_.ravel()) - 0.5 * (
            (np.log(2.0 * np.pi * variances) + means**2 * inv).sum(axis=1)
        )
    components = (batch.frames @ (means * inv).T - 0.5 * (batch.square @ inv.T) + constant)
    components = components.reshape(-1, *shape[:2])
    return components, logsumexp(components, axis=2)


def _training_scores(models, batch):
    scores = np.empty((len(batch.labels), len(models)))
    for col, model in enumerate(models.values()):
        _, emission = _emissions(model, batch)
        for i in range(len(batch.labels)):
            scores[i, col], _ = _hmmc.forward_log(model.startprob_, model.transmat_, emission[batch.span(i)])
    return scores


def _posteriors(scores, true_columns, scale):
    logits = scale * scores
    logp = logits - logsumexp(logits, axis=1, keepdims=True)
    return np.exp(logp), logp[np.arange(len(true_columns)), true_columns]


def _statistics(model, batch, coefficient, minimum):
    components, emission = _emissions(model, batch)
    n_components = model.means_.shape[0] * model.means_.shape[1]
    signed_gamma = np.zeros((len(batch.frames), n_components))
    negative_mass = np.zeros(n_components)
    for i in np.flatnonzero(abs(coefficient) > minimum):
        region = batch.span(i)
        likelihood, forward = _hmmc.forward_log(model.startprob_, model.transmat_, emission[region])
        backward = _hmmc.backward_log(model.startprob_, model.transmat_, emission[region])
        state_log = forward + backward - likelihood
        mix_log = components[region] - emission[region, :, None]
        gamma = np.exp(state_log[:, :, None] + mix_log).reshape(-1, n_components)
        weighted = coefficient[i] * gamma
        signed_gamma[region] = weighted
        if coefficient[i] < 0:
            negative_mass -= weighted.sum(axis=0)
    return (
        signed_gamma.sum(axis=0), signed_gamma.T @ batch.frames,
        signed_gamma.T @ batch.square, negative_mass,
    )


def _ebw_parameters(model, stats, config, variance_floor):
    count, first, second, negative = stats
    shape = model.means_.shape
    old_mean = model.means_.reshape(first.shape)
    old_var = model.covars_.reshape(first.shape)
    prior_second = old_var + old_mean**2
    damping = config.smoothing + config.den_multiplier * negative
    # Thống kê có dấu có thể tạo phương sai ứng viên không hợp lệ.
    # Tăng D riêng cho những thành phần đó.
    for _ in range(20):
        total = count + damping
        mean = (first + damping[:, None] * old_mean) / total[:, None]
        var = (second + damping[:, None] * prior_second) / total[:, None] - mean**2
        valid = (total > 0) & np.isfinite(mean).all(axis=1) & np.isfinite(var).all(axis=1) & (var > 0).all(axis=1)
        if valid.all():
            return mean.reshape(shape), np.maximum(var, variance_floor).reshape(shape)
        damping[~valid] *= 2.0
    raise FloatingPointError("Không tìm được bước EBW cho phương sai dương.")


def _fit_mmi(initial, features, labels, config, floor, checkpoints):
    """Trả các checkpoint và log P(từ đúng | WAV) trung bình trên train."""
    model = deepcopy(initial)
    if model.require_final_state:
        raise ValueError("V9 dùng forward biên tự do theo cấu hình V4-Both hiện tại.")
    batch = TrainingBatch.from_sequences(model, features, labels)
    word_ids = np.asarray(list(model.models))
    columns = np.searchsorted(word_ids, batch.labels)
    if not np.array_equal(word_ids[columns], batch.labels):
        raise ValueError("Mã từ huấn luyện phải khớp thứ tự các HMM.")
    scores = _training_scores(model.models, batch)
    saved, history = {}, []
    for iteration in range(max(checkpoints) + 1):
        posterior, log_true = _posteriors(scores, columns, config.acoustic_scale)
        history.append({
            "iteration": iteration,
            "mean_log_p_true": float(log_true.mean()),
            "train_accuracy_pct": 100.0 * float((scores.argmax(axis=1) == columns).mean()),
        })
        if iteration in checkpoints:
            saved[iteration] = deepcopy(model)
        if iteration == max(checkpoints):
            break
        for col, hmm in enumerate(model.models.values()):
            # Tử số (nhãn thật) trừ mẫu số (trọng số hậu nghiệm của HMM).
            coefficient = (columns == col).astype(float) - posterior[:, col]
            stats = _statistics(hmm, batch, coefficient, config.min_posterior)
            hmm.means_, hmm.covars_ = _ebw_parameters(hmm, stats, config, floor)
        scores = _training_scores(model.models, batch)
    return saved, history


def _mode(corpus, iteration):
    return f"V9-{corpus}-{iteration}"


def _mmi_training_data(data, train, recipe, corpus, fold):
    if corpus == "Orig":
        return [data.features[i] for i in train], data.truth[train]
    features, labels, _, _ = _augment_train(data, train, recipe, "V4-Speed", fold)
    return features, labels


def _fit_fold(data, train, validation, recipe, augmentation, config, fold):
    held_out = set(data.speakers[validation])
    if held_out & set(data.speakers[train]):
        raise ValueError(f"Người nói train trùng validation ở fold {fold}.")
    features, labels, counts, audit = _augment_train(data, train, recipe, augmentation, fold)
    if any(row["donor_speaker"] in held_out or row["train_speaker"] in held_out for row in audit):
        raise ValueError(f"Rò rỉ nguồn tăng cường trong fold {fold}.")
    initial = fit_recognizer(features, labels, recipe.hmm, recipe.em)
    initial.require_final_state = recipe.final_state
    held_features = [data.features[i] for i in validation]
    outputs = {BASELINE: np.asarray(initial.predict(held_features))}
    histories = []
    counts["validation_original"] = len(validation)
    for corpus in CORPORA:
        mmi_features, mmi_labels = _mmi_training_data(data, train, recipe, corpus, fold)
        counts[f"mmi_{corpus.lower()}"] = len(mmi_features)
        checkpoints, history = _fit_mmi(initial, mmi_features, mmi_labels, config, recipe.em.variance_floor, CHECKPOINTS)
        histories.extend({"fold": fold, "corpus": corpus, **row} for row in history)
        for iteration, model in checkpoints.items():
            outputs[_mode(corpus, iteration)] = np.asarray(model.predict(held_features))
        print(f"Fold {fold} · MMI {corpus} · log P trung bình {history[0]['mean_log_p_true']:.3f} → "
              f"{history[-1]['mean_log_p_true']:.3f}", flush=True)
    return fold, outputs, counts, histories


def _pair_rows(labels, truth, outputs):
    named = {label.casefold(): idx for idx, label in labels.items()}
    rows = []
    for left, right in TARGET_PAIRS:
        source, target = named[left.casefold()], named[right.casefold()]
        rows.append({
            "from": labels[source], "to": labels[target], "source_total": int((truth == source).sum()),
            **{mode: int(((truth == source) & (guess == target)).sum()) for mode, guess in outputs.items()},
        })
    return rows


def validate_v9(data, recipe, augmentation, config, v4_dir, output_dir, *, jobs=5):
    truth = data.truth
    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(truth, groups=data.speakers))
    fold_ids = np.zeros(len(truth), dtype=int)
    for fold, (_, validation) in enumerate(folds, 1):
        fold_ids[validation] = fold

    modes = (BASELINE, *(_mode(corpus, iteration) for iteration in CHECKPOINTS for corpus in CORPORA))
    outputs = {mode: np.zeros(len(truth), dtype=int) for mode in modes}
    counts, histories = [], []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs, return_as="generator_unordered")(
            delayed(_fit_fold)(data, train, validation, recipe, augmentation, config, fold)
            for fold, (train, validation) in enumerate(folds, 1)
        )
        for fold, fold_outputs, sizes, progress in results:
            validation = folds[fold - 1][1]
            counts.append(sizes)
            histories.extend(progress)
            for mode in modes:
                outputs[mode][validation] = fold_outputs[mode]
            print(f"Fold {fold} · " + " · ".join(
                f"{mode} {sum(fold_outputs[mode] == truth[validation])}/{len(validation)}" for mode in modes
            ), flush=True)

    baseline = outputs[BASELINE]
    mismatch = int((baseline != _read_v4(data, fold_ids, v4_dir)).sum())
    if mismatch:
        raise ValueError(f"V4 tái lập lệch {mismatch} dự đoán.")
    best = max(modes[1:], key=lambda mode: int((outputs[mode] == truth).sum()))
    winner = max(modes, key=lambda mode: int((outputs[mode] == truth).sum()))
    selected = outputs[best]
    tables = {
        "comparison": [
            {"mode": mode, **_metrics(truth, baseline, guess, np.ones(len(truth), dtype=bool))}
            for mode, guess in outputs.items()
        ],
        "by_fold": [
            {"fold": fold, "speakers": " ".join(sorted(set(data.speakers[fold_ids == fold]))),
             **{mode: 100 * float((guess == truth)[fold_ids == fold].mean()) for mode, guess in outputs.items()}}
            for fold in range(1, N_FOLDS + 1)
        ],
        "by_speaker": [
            {"speaker": speaker, **_metrics(truth, baseline, selected, data.speakers == speaker)}
            for speaker in sorted(set(data.speakers))
        ],
        "by_word": [
            {"word_id": f"{word:02d}", "word": label, **_metrics(truth, baseline, selected, truth == word)}
            for word, label in data.labels.items()
        ],
        "target_pairs": _pair_rows(data.labels, truth, outputs),
        "training_counts": sorted(counts, key=lambda row: row["fold"]),
        "mmi_history": sorted(histories, key=lambda row: (row["fold"], row["corpus"], row["iteration"])),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output_dir / f"validation_{name}.csv", rows)
    write_csv(output_dir / "validation_by_file.csv", [
        {"file": filename, "speaker": speaker, "fold": int(fold), "true_id": f"{word:02d}",
         "true_label": data.labels[word], **{mode: data.labels[guess[i]] for mode, guess in outputs.items()}}
        for i, (filename, speaker, fold, word) in enumerate(zip(data.files, data.speakers, fold_ids, truth, strict=True))
    ])
    export_evaluation(
        output_dir, [Path(name) for name in data.files], list(zip(data.speakers, truth, strict=True)),
        selected, data.labels, "validation", folds=fold_ids,
    )
    _, corpus, iteration = best.split("-")
    summary = {
        "seed": SEED, "n_folds": N_FOLDS, "n_mfcc": N_MFCC, "recipe": asdict(recipe),
        "augmentation": augmentation, "config": asdict(config), "best_v9": best,
        "corpus": corpus, "iterations": int(iteration), "best_overall": winner,
        "baseline_mismatch": mismatch, "comparison": tables["comparison"],
        "target_pairs": tables["target_pairs"],
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return tables, summary


def refit_v9(data, recipe, config, v4_dir, output_dir, summary):
    initial, labels, features = load_model(v4_dir / "model.joblib")
    if features != recipe.features or labels != data.labels or initial.require_final_state != recipe.final_state:
        raise ValueError("Gói V4 phải khớp cấu hình và nhãn của validation.")
    corpus, iteration = summary["corpus"], summary["iterations"]
    sequences, words = _mmi_training_data(data, np.arange(len(data.truth)), recipe, corpus, fold=0)
    with threadpool_limits(limits=1):
        checkpoints, history = _fit_mmi(initial, sequences, words, config, recipe.em.variance_floor, (iteration,))
    save_model(output_dir / "model.joblib", checkpoints[iteration], labels, features, recipe.hmm, em=recipe.em)
    write_csv(output_dir / "refit_history.csv", history)
    metadata = {"mode": summary["best_v9"], "mmi_train_total": len(sequences),
                "iterations": iteration, "corpus": corpus, "config": asdict(config)}
    (output_dir / "deployment.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return metadata, history

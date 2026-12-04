"""Huấn luyện và chọn GMM-HMM cho năm nguyên âm."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from hmmlearn.hmm import GMMHMM
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from vowel_audio import FEATURE_DIMS, LABELS

N_STATES = (3, 4, 5)
N_MIXES = (1, 2, 3)
RANDOM_SEED = 42
MAX_EM_ITERATIONS = 60
EM_TOLERANCE = 0.1


@dataclass(frozen=True, order=True)
class HMMConfig:
    feature_dim: int
    n_states: int
    n_mixes: int


@dataclass
class VowelRecognizer:
    config: HMMConfig
    scaler: StandardScaler
    models: dict[str, GMMHMM]

    def scores(self, sequence: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(sequence[:, :self.config.feature_dim])
        scores = np.array([self.models[label].score(scaled) for label in LABELS])
        if not np.isfinite(scores).all():
            raise ValueError("Có log-likelihood dự đoán không hữu hạn.")
        return scores


def fit_hmm(sequences: list[np.ndarray], config: HMMConfig) -> GMMHMM:
    n_states, n_mixes = config.n_states, config.n_mixes
    lengths = [len(sequence) for sequence in sequences]
    if min(lengths) < n_states:
        raise ValueError(f"Mỗi bản thu cần ít nhất {n_states} khung MFCC để khởi tạo HMM.")

    model = GMMHMM(
        n_components=n_states, n_mix=n_mixes, covariance_type="diag",
        transmat_prior=1.1, weights_prior=1.1, means_weight=0.01,
        covars_prior=0.0, covars_weight=0.1,
        n_iter=MAX_EM_ITERATIONS, tol=EM_TOLERANCE, random_state=RANDOM_SEED,
        init_params="", params="tmcw",
    )
    # Bắt đầu ở trạng thái đầu. Mỗi bước giữ trạng thái hoặc tiến một trạng thái.
    model.startprob_ = np.zeros(n_states)
    model.startprob_[0] = 1.0
    model.transmat_ = np.diag(np.full(n_states, 0.8)) + np.diag(np.full(n_states - 1, 0.2), 1)
    model.transmat_[-1, -1] = 1.0

    # Khởi tạo theo thứ tự thời gian trong từng bản thu trước khi ghép các khung.
    segments = [np.array_split(sequence, n_states) for sequence in sequences]
    state_frames = [np.concatenate(parts) for parts in zip(*segments, strict=True)]
    means = []
    variances = []
    for frames in state_frames:
        if n_mixes == 1:
            centers = frames.mean(axis=0, keepdims=True)
        else:
            centers = KMeans(n_clusters=n_mixes, n_init=3, random_state=RANDOM_SEED).fit(frames).cluster_centers_
        means.append(centers)
        variances.append(np.repeat(np.maximum(frames.var(axis=0), 0.01)[None, :], n_mixes, axis=0))

    model.means_ = np.stack(means)
    model.covars_ = np.stack(variances)
    model.weights_ = np.full((n_states, n_mixes), 1 / n_mixes)
    model.fit(np.concatenate(sequences), lengths)
    if not np.isfinite(model.monitor_.history).all():
        raise ValueError(f"EM có log-likelihood không hữu hạn với cấu hình {config}.")
    return model


def train_recognizer(sequences: list[np.ndarray], labels, config: HMMConfig) -> VowelRecognizer:
    features = [sequence[:, :config.feature_dim] for sequence in sequences]
    scaler = StandardScaler().fit(np.concatenate(features))
    by_label = {label: [] for label in LABELS}
    for sequence, label in zip(features, labels, strict=True):
        by_label[label].append(scaler.transform(sequence))
    # Các ma trận nhỏ và nhiều lần gọi nên một luồng BLAS là đủ.
    with threadpool_limits(limits=1):
        models = {label: fit_hmm(by_label[label], config) for label in LABELS}
    return VowelRecognizer(config, scaler, models)


def cross_validate(sequences: list[np.ndarray], labels, speakers, n_splits: int) -> list[dict]:
    folds = list(GroupKFold(n_splits=n_splits).split(sequences, labels, groups=speakers))
    results = []
    for feature_dim, n_states, n_mixes in product(FEATURE_DIMS, N_STATES, N_MIXES):
        config = HMMConfig(feature_dim, n_states, n_mixes)
        correct_counts = []
        validation_counts = []
        for train, validation in folds:
            recognizer = train_recognizer(
                [sequences[i] for i in train], [labels[i] for i in train], config,
            )
            predictions = [LABELS[recognizer.scores(sequences[i]).argmax()] for i in validation]
            correct_counts.append(sum(
                prediction == labels[i] for i, prediction in zip(validation, predictions, strict=True)
            ))
            validation_counts.append(len(validation))
        results.append({
            "config": config,
            "correct": sum(correct_counts),
            "total": sum(validation_counts),
            "fold_accuracy_pct": [
                100 * correct / total for correct, total in zip(correct_counts, validation_counts)
            ],
        })
    return sorted(results, key=lambda result: (-result["correct"], result["config"]))

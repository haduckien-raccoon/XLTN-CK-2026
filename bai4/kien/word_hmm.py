"""Huấn luyện và đánh giá GMM–HMM theo người nói cho Bài 4."""

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

from hmmlearn import _hmmc
from hmmlearn.hmm import GMMHMM
from joblib import Parallel, delayed, dump, load, parallel_config
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from word_audio import FeatureConfig, N_MFCC, WORD_IDS

N_STATES = (3, 5, 7)
N_MIXES = (1, 2, 3)
N_FOLDS = 5
SEED = 42


@dataclass(frozen=True, order=True)
class HMMConfig:
    n_states: int
    n_mixes: int


@dataclass(frozen=True)
class EMConfig:
    max_iterations: int = 30
    variance_floor: float = 0.0


class FlooredGMMHMM(GMMHMM):
    """Áp sàn phương sai cho GMM đường chéo sau mỗi bước M."""

    variance_floor = 0.0

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        np.maximum(self.covars_, self.variance_floor, out=self.covars_)


@dataclass
class WordRecognizer:
    scaler: StandardScaler
    models: dict[int, GMMHMM]
    require_final_state: bool = False
    normalization: dict | None = None

    def predict(self, features: list[np.ndarray]) -> list[int]:
        if self.require_final_state:
            return self.predict_both(features)[1].tolist()
        word_ids = list(self.models)
        predictions = []
        for sequence in features:
            scaled = self.scaler.transform(sequence)
            scores = np.array([self.models[word].score(scaled) for word in word_ids])
            if not np.isfinite(scores).all():
                raise ValueError("Có log-likelihood dự đoán không hữu hạn.")
            predictions.append(word_ids[int(scores.argmax())])
        return predictions

    def score_both(self, features: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Tính điểm forward thường và forward có điều kiện kết thúc."""
        word_ids = np.asarray(list(self.models))
        boundaries = np.r_[0, np.cumsum([len(sequence) for sequence in features])]
        frames = self.scaler.transform(np.concatenate(features))
        marginal = np.empty((len(features), len(word_ids)))
        final = np.empty_like(marginal)
        for col, word in enumerate(word_ids):
            model = self.models[word]
            # hmmlearn 0.3.3 trả về cả bảng forward từ cùng phép tính như score().
            emissions = model._compute_log_likelihood(frames)
            for row, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
                marginal[row, col], lattice = _hmmc.forward_log(
                    model.startprob_, model.transmat_, emissions[start:stop],
                )
                final[row, col] = lattice[-1, -1]
        if not np.isfinite(marginal).all() or np.isnan(final).any() or np.isposinf(final).any():
            raise ValueError("Có log-likelihood dự đoán không hợp lệ.")
        # File ngắn hơn số trạng thái không thể đi hết HMM.
        unreachable = ~np.isfinite(final).any(axis=1)
        final[unreachable] = marginal[unreachable]
        return marginal, final

    def predict_both(self, features: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        word_ids = np.asarray(list(self.models))
        marginal, final = self.score_both(features)
        return word_ids[marginal.argmax(axis=1)], word_ids[final.argmax(axis=1)]


def fit_hmm(sequences: list[np.ndarray], config: HMMConfig, em: EMConfig = EMConfig(),
            *, transition_by_length=False, mix_init="kmeans") -> GMMHMM:
    n_states, n_mixes = config.n_states, config.n_mixes
    lengths = [len(sequence) for sequence in sequences]
    if min(lengths) < n_states:
        raise ValueError(f"Mỗi tệp huấn luyện cần ít nhất {n_states} khung MFCC.")

    model_type = FlooredGMMHMM if em.variance_floor else GMMHMM
    model = model_type(
        n_components=n_states, n_mix=n_mixes, covariance_type="diag",
        transmat_prior=1.1, weights_prior=1.1, means_weight=0.01,
        covars_prior=0.0, covars_weight=0.1,
        n_iter=em.max_iterations, tol=0.1, random_state=SEED,
        init_params="", params="tmcw", implementation="log",
    )
    if em.variance_floor:
        model.variance_floor = em.variance_floor
    # Bắt đầu ở trạng thái 1. Giữ nguyên trạng thái hoặc tiến sang trạng thái kế tiếp.
    model.startprob_ = np.zeros(n_states)
    model.startprob_[0] = 1.0
    stay = float(np.clip(1 - n_states / np.median(lengths), 0.5, 0.95)) if transition_by_length else 0.8
    advance = 1 - stay if transition_by_length else 0.2
    model.transmat_ = np.diag(np.full(n_states, stay)) + np.diag(np.full(n_states - 1, advance), 1)
    model.transmat_[-1, -1] = 1.0

    segments = [np.array_split(sequence, n_states) for sequence in sequences]
    means, variances = [], []
    for parts in zip(*segments, strict=True):
        frames = np.concatenate(parts)
        variance = np.maximum(frames.var(axis=0), max(0.01, em.variance_floor))
        if n_mixes == 1:
            centers = frames.mean(axis=0, keepdims=True)
        elif mix_init == "split":
            offsets = np.linspace(-1.0, 1.0, n_mixes)[:, None]
            centers = frames.mean(axis=0) + offsets * 0.2 * frames.std(axis=0)
        else:
            centers = KMeans(n_clusters=n_mixes, n_init=3, random_state=SEED).fit(frames).cluster_centers_
        means.append(centers)
        variances.append(np.tile(variance, (n_mixes, 1)))

    model.means_ = np.stack(means)
    model.covars_ = np.stack(variances)
    model.weights_ = np.full((n_states, n_mixes), 1 / n_mixes)
    model.fit(np.concatenate(sequences), lengths)
    if not np.isfinite(model.monitor_.history).all() or not np.isfinite(model.covars_).all():
        raise ValueError(f"EM có giá trị không hữu hạn với {config}.")
    return model


def fit_recognizer(features, word_ids, config: HMMConfig, em: EMConfig = EMConfig(),
                   *, jobs=1, states_by_word: dict[int, int] | None = None,
                   transition_by_length=False, mix_init="kmeans", normalization=None) -> WordRecognizer:
    if mix_init not in ("kmeans", "split"):
        raise ValueError(f"Cách khởi tạo Gaussian không hợp lệ: {mix_init}")
    configs = dict.fromkeys(WORD_IDS, config)
    if states_by_word is not None:
        if set(states_by_word) != set(WORD_IDS):
            raise ValueError("Cần số trạng thái cho cả 52 từ.")
        configs = {word: HMMConfig(states_by_word[word], config.n_mixes) for word in WORD_IDS}
    scaler = StandardScaler().fit(np.concatenate(features))
    by_word = {word: [] for word in WORD_IDS}
    for sequence, word in zip(features, word_ids, strict=True):
        by_word[word].append(scaler.transform(sequence))

    if any(not sequences for sequences in by_word.values()):
        raise ValueError("Tập huấn luyện phải có mẫu cho cả 52 từ.")
    options = {"transition_by_length": transition_by_length, "mix_init": mix_init}
    with threadpool_limits(limits=1):
        if jobs == 1:
            models = {word: fit_hmm(sequences, configs[word], em, **options)
                      for word, sequences in by_word.items()}
        else:
            with parallel_config(backend="loky", inner_max_num_threads=1):
                fitted = Parallel(n_jobs=jobs)(
                    delayed(fit_hmm)(sequences, configs[word], em, **options)
                    for word, sequences in by_word.items()
                )
            models = dict(zip(by_word, fitted, strict=True))
    return WordRecognizer(scaler, models, normalization=normalization)


def _evaluate_config(frames, boundaries, word_ids, folds, config):
    # Dùng mảng khung liên tục để joblib có thể chia sẻ qua memmap giữa các worker.
    sequences = [frames[start:stop] for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)]
    predicted = np.zeros(len(word_ids), dtype=int)
    fold_ids = np.zeros(len(word_ids), dtype=int)
    for number, (train, validation) in enumerate(folds, 1):
        recognizer = fit_recognizer([sequences[i] for i in train], word_ids[train], config)
        predicted[validation] = recognizer.predict([sequences[i] for i in validation])
        fold_ids[validation] = number
    return config, predicted, fold_ids


def _evaluate_single_fold(frames, boundaries, word_ids, train, validation, config):
    _, predictions, _ = _evaluate_config(
        frames, boundaries, word_ids, [(train, validation)], config,
    )
    return predictions[validation]


def _evaluate_fixed_config(frames, boundaries, word_ids, folds, config, jobs):
    """Chạy song song theo fold khi chỉ có một cấu hình HMM."""
    fold_predictions = Parallel(n_jobs=jobs)(
        delayed(_evaluate_single_fold)(frames, boundaries, word_ids, train, validation, config)
        for train, validation in folds
    )
    predicted = np.zeros(len(word_ids), dtype=int)
    fold_ids = np.zeros(len(word_ids), dtype=int)
    for number, ((_, validation), predictions) in enumerate(zip(folds, fold_predictions, strict=True), 1):
        predicted[validation] = predictions
        fold_ids[validation] = number
    return config, predicted, fold_ids


def cross_validate(features, word_ids, speakers, n_states=N_STATES, n_mixes=N_MIXES,
                   n_splits=N_FOLDS, jobs=5):
    word_ids = np.asarray(word_ids)
    folds = list(GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
                 .split(features, word_ids, groups=speakers))
    boundaries = np.r_[0, np.cumsum([len(sequence) for sequence in features])]
    frames = np.concatenate(features)
    configs = [HMMConfig(states, mixes) for states, mixes in product(n_states, n_mixes)]
    rows = []
    best, best_predicted, best_folds = None, None, None
    with parallel_config(backend="loky", inner_max_num_threads=1):
        if len(configs) == 1:
            runs = [_evaluate_fixed_config(frames, boundaries, word_ids, folds, configs[0], jobs)]
        else:
            runs = Parallel(n_jobs=jobs, return_as="generator_unordered")(
                delayed(_evaluate_config)(frames, boundaries, word_ids, folds, config)
                for config in configs
            )
        for config, predicted, fold_ids in runs:
            correct = predicted == word_ids
            row = {
                "n_mfcc": N_MFCC, **asdict(config),
                "correct": int(correct.sum()), "total": len(word_ids),
                "accuracy_pct": 100 * correct.mean(),
            }
            for fold in range(1, n_splits + 1):
                row[f"fold_{fold}_pct"] = 100 * correct[fold_ids == fold].mean()
            rows.append(row)
            rank = (-row["correct"], config)
            if best is None or rank < best:
                best, best_predicted, best_folds = rank, predicted, fold_ids
            print(f"nStates={config.n_states} nMixes={config.n_mixes} "
                  f"accuracy={row['accuracy_pct']:.2f}% ({row['correct']}/{row['total']})", flush=True)

    rows.sort(key=lambda row: (-row["correct"], row["n_states"], row["n_mixes"]))
    return best[1], rows, best_predicted, best_folds


def save_model(path: Path, recognizer, labels, features, config, *, em=None) -> None:
    """Lưu các đối tượng thư viện và cấu hình dưới dạng từ điển để dùng chung hai notebook."""
    bundle = {
        "version": 1, "labels": labels, "features": asdict(features),
        "hmm": asdict(config), "scaler": recognizer.scaler, "models": recognizer.models,
    }
    if recognizer.normalization is not None:
        bundle.update(version=2, normalization=recognizer.normalization)
    layout = {word: model.n_components for word, model in recognizer.models.items()}
    if any(n_states != config.n_states for n_states in layout.values()):
        bundle["states_by_word"] = layout
    if em is not None:
        bundle["em"] = asdict(em)
        bundle["require_final_state"] = recognizer.require_final_state
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".model-", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        dump(bundle, temp_path, compress=3)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_model(path: Path) -> tuple[WordRecognizer, dict[int, str], FeatureConfig]:
    # Chỉ mở gói joblib do nhóm tự tạo.
    bundle = load(path)
    version = bundle.get("version")
    normalization = bundle.get("normalization") if version == 2 else None
    if (version not in (1, 2)
            or tuple(bundle["labels"]) != WORD_IDS
            or tuple(bundle["models"]) != WORD_IDS
            or bundle["scaler"].n_features_in_ != N_MFCC
            or (version == 2 and not isinstance(normalization, dict))):
        raise ValueError(f"Gói mô hình Bài 4 không đúng định dạng: {path}")
    recognizer = WordRecognizer(
        bundle["scaler"], bundle["models"], bundle.get("require_final_state", False), normalization,
    )
    return recognizer, bundle["labels"], FeatureConfig(**bundle["features"])

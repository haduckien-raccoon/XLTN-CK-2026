"""Tăng tốc E-step GMM–HMM đường chéo trong các phép quét CV v14."""

from hmmlearn.base import BaseHMM
from joblib import Parallel, delayed, parallel_config
import numpy as np
from numba import njit
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from si_common import EM, SEED, TRIAL, WORD_IDS
from word_hmm import FlooredGMMHMM, HMMConfig, WordRecognizer


@njit(cache=True)
def _forward_scaled(prob, start, stop, stay, advance, forward, norm):
    n_states = len(stay)
    forward[start, :] = 0.0
    norm[start] = prob[start, 0]
    if norm[start] < 1e-250:
        return -np.inf
    forward[start, 0] = 1.0
    likelihood = np.log(norm[start])
    for t in range(start + 1, stop):
        forward[t, 0] = forward[t - 1, 0] * stay[0] * prob[t, 0]
        total = forward[t, 0]
        for s in range(1, n_states):
            value = forward[t - 1, s] * stay[s] + forward[t - 1, s - 1] * advance[s - 1]
            forward[t, s] = value * prob[t, s]
            total += forward[t, s]
        if total < 1e-250:
            return -np.inf
        norm[t] = total
        likelihood += np.log(total)
        for s in range(n_states):
            forward[t, s] /= total
    return likelihood


@njit(cache=True)
def forward_backward(prob, limits, stay, advance):
    """Posterior và xi tổng cho topology self-loop hoặc tiến một bước."""
    rows, states = prob.shape
    forward = np.empty_like(prob)
    gamma = np.empty_like(prob)
    norm = np.empty(rows)
    transitions = np.zeros((states, 2))
    backward = np.empty(states)
    likelihood = 0.0
    for i in range(len(limits) - 1):
        start, stop = limits[i], limits[i + 1]
        score = _forward_scaled(prob, start, stop, stay, advance, forward, norm)
        if not np.isfinite(score):
            return gamma, transitions, score
        likelihood += score
        backward[:] = 1.0
        gamma[stop - 1, :] = forward[stop - 1, :]
        for t in range(stop - 2, start - 1, -1):
            for s in range(states):
                self_step = stay[s] * prob[t + 1, s] * backward[s] / norm[t + 1]
                next_step = 0.0
                if s + 1 < states:
                    next_step = advance[s] * prob[t + 1, s + 1] * backward[s + 1] / norm[t + 1]
                transitions[s, 0] += forward[t, s] * self_step
                transitions[s, 1] += forward[t, s] * next_step
                backward[s] = self_step + next_step
                if not np.isfinite(backward[s]):
                    return gamma, transitions, -np.inf
                gamma[t, s] = forward[t, s] * backward[s]
    return gamma, transitions, likelihood


@njit(cache=True)
def forward_words(emissions, bounds, stay, advance):
    """Điểm forward log của mỗi chuỗi trạng thái trên cùng một WAV."""
    scores = np.empty(len(bounds) - 1)
    for i in range(len(scores)):
        start, stop = bounds[i], bounds[i + 1]
        lattice = np.full(stop - start, -np.inf)
        lattice[0] = emissions[0, start]
        for t in range(1, len(emissions)):
            for s in range(min(t, len(lattice) - 1), 0, -1):
                stay_score = lattice[s] + stay[start + s]
                move_score = lattice[s - 1] + advance[start + s - 1]
                lattice[s] = np.logaddexp(stay_score, move_score) + emissions[t, start + s]
            lattice[0] += stay[start] + emissions[t, start]
        total = lattice[0]
        for s in range(1, len(lattice)):
            total = np.logaddexp(total, lattice[s])
        scores[i] = total
    return scores


class FastGMMHMM(FlooredGMMHMM):
    def _init(self, x, lengths=None):
        # Mọi tham số đã được gán. GMMHMM._init vẫn chạy KMeans dù init_params
        # rỗng. Chỉ cần chuẩn bị số chiều, các prior được GMMHMM._check xử lý.
        BaseHMM._init(self, x, lengths=lengths)

    def _do_estep(self, x, lengths):
        # Tính log Gaussian và moment trên toàn bộ train của một từ. Forward,
        # backward và thống kê chuyển trạng thái vẫn có biên riêng từng WAV.
        shape = self.means_.shape
        means = self.means_.reshape(-1, x.shape[1])
        variance = self.covars_.reshape(means.shape)
        precision = 1.0 / variance
        x2 = x**2
        with np.errstate(divide="ignore"):
            constant = np.log(self.weights_.ravel()) - 0.5 * (
                np.log(2 * np.pi * variance) + means**2 * precision).sum(axis=1)
        component = (x @ (means * precision).T - 0.5 * (x2 @ precision.T) + constant)
        component = component.reshape(len(x), *shape[:2])
        if self.n_mix == 2:
            emission = np.logaddexp(component[:, :, 0], component[:, :, 1])
        else:
            emission = logsumexp(component, axis=-1)
        max_emission = emission.max(axis=1)
        scaled = np.exp(emission - max_emission[:, None])
        mix_posterior = np.exp(component - emission[:, :, None])
        limits = np.r_[0, np.cumsum(lengths)]
        stay = self.transmat_.diagonal().copy()
        advance = self.transmat_.diagonal(offset=1).copy()
        state_posterior, transitions, logp = forward_backward(scaled, limits, stay, advance)
        if not np.isfinite(logp) or not np.isfinite(state_posterior).all() or not np.isfinite(transitions).all():
            return super()._do_estep(x, lengths)
        stats = self._initialize_sufficient_statistics()
        likelihood = float(max_emission.sum() + logp)
        stats["trans"] = np.diag(transitions[:, 0]) + np.diag(transitions[:-1, 1], 1)
        joint = (state_posterior[:, :, None] * mix_posterior).reshape(len(x), -1)
        occupancy = joint.sum(axis=0)
        first = joint.T @ x
        second = joint.T @ x2
        stats["nobs"] = len(lengths)
        stats["post_sum"] = state_posterior.sum(axis=0)
        stats["post_mix_sum"] = occupancy.reshape(shape[:2])
        stats["m_n"] = first.reshape(shape)
        stats["c_n"] = np.maximum(second - 2 * means * first + means**2 * occupancy[:, None], 0).reshape(shape)
        return stats, likelihood


def _fit_one(sequences, state_count):
    config = HMMConfig(state_count, TRIAL.n_mixes)
    # Khởi tạo chia đều theo thời gian và split Gaussian như word_hmm.fit_hmm.
    model = FastGMMHMM(
        n_components=state_count, n_mix=config.n_mixes, covariance_type="diag",
        transmat_prior=1.1, weights_prior=1.1, means_weight=0.01,
        covars_prior=0.0, covars_weight=0.1, n_iter=EM.max_iterations,
        tol=0.1, random_state=SEED, init_params="", params="tmcw", implementation="log",
    )
    model.variance_floor = EM.variance_floor
    model.startprob_ = np.zeros(state_count)
    model.startprob_[0] = 1.0
    model.transmat_ = np.diag(np.full(state_count, 0.8)) + np.diag(np.full(state_count - 1, 0.2), 1)
    model.transmat_[-1, -1] = 1.0
    segments = [np.array_split(sequence, state_count) for sequence in sequences]
    means, variances = [], []
    offsets = np.linspace(-1.0, 1.0, config.n_mixes)[:, None]
    for parts in zip(*segments, strict=True):
        frames = np.concatenate(parts)
        means.append(frames.mean(axis=0) + offsets * 0.2 * frames.std(axis=0))
        variance = np.maximum(frames.var(axis=0), EM.variance_floor)
        variances.append(np.tile(variance, (config.n_mixes, 1)))
    model.means_ = np.stack(means)
    model.covars_ = np.stack(variances)
    model.weights_ = np.full((state_count, config.n_mixes), 1 / config.n_mixes)
    model.fit(np.concatenate(sequences), [len(seq) for seq in sequences])
    if not np.isfinite(model.monitor_.history).all() or not np.isfinite(model.covars_).all():
        raise FloatingPointError(f"EM không hữu hạn với {config}.")
    return model


def fit_recognizer_fast(features, words, layout, *, jobs=1):
    scaler = StandardScaler().fit(np.concatenate(features))
    by_word = {word: [] for word in WORD_IDS}
    for sequence, word in zip(features, words, strict=True):
        by_word[word].append(scaler.transform(sequence))
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        fitted = Parallel(n_jobs=jobs)(delayed(_fit_one)(by_word[word], layout[word]["n_states"]) for word in WORD_IDS)
    return WordRecognizer(scaler, dict(zip(WORD_IDS, fitted, strict=True)))

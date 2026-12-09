"""Mô hình sil–từ–sil, forward kết thúc có điều kiện và EM đóng băng sil."""

from copy import deepcopy
from dataclasses import asdict, replace
from functools import lru_cache
from types import SimpleNamespace

import joblib
from numba import njit
import numpy as np
from sklearn.mixture import GaussianMixture

from si_common import EM, SEED, WORD_IDS, write_bundle
from si_stack import _bank_parameters
from si_v2.acoustic import wide_features, wide_spectrum
from si_v2.training import bag_indices, cache_path, module_hash
from word_v4 import _augment_train


@njit(cache=True)
def _forward(log_emission, stay, advance):
    frames, n = log_emission.shape
    a = np.full((frames, n), -np.inf)
    a[0, 0] = log_emission[0, 0]
    for t in range(1, frames):
        a[t, 0] = a[t-1, 0] + stay[0] + log_emission[t, 0]
        for s in range(1, min(n, t + 1)):
            a[t, s] = log_emission[t, s] + np.logaddexp(
                a[t-1, s] + stay[s], a[t-1, s-1] + advance[s-1])
    return a, np.logaddexp(a[-1, -2], a[-1, -1])


@njit(cache=True)
def _all_scores(emission, silence, bounds, stay, advance, sil_stay, sil_exit):
    results = np.empty(len(bounds) - 1)
    for word in range(len(results)):
        left, right = bounds[word], bounds[word + 1]
        n = right - left + 2
        prev = np.full(n, -np.inf)
        prev[0] = silence[0]
        for t in range(1, len(silence)):
            # Cập nhật từ phải sang trái để dùng đích t−1 trong cùng mảng.
            if t >= n - 1:
                prev[-1] = silence[t] + np.logaddexp(prev[-1], prev[-2] + sil_exit)
            for j in range(min(n - 2, t), 0, -1):
                same = sil_stay if j == n - 2 else stay[left+j-1]
                jump = sil_exit if j == 1 else advance[left+j-2]
                prev[j] = emission[t, left+j-1] + np.logaddexp(prev[j] + same, prev[j-1] + jump)
            prev[0] += sil_stay + silence[t]
        results[word] = np.logaddexp(prev[-2], prev[-1])
    return results


def composite_scores(model, x, sil, stay_probability):
    models = tuple(model.models[w] for w in WORD_IDS)
    first, second, constant, bounds, stay, advance = _bank_parameters(models)
    components = x @ first + x**2 @ second + constant
    emission = np.logaddexp(components[:, ::2], components[:, 1::2])
    return _all_scores(emission, sil.score_samples(x), bounds, stay, advance,
                       np.log(stay_probability), np.log1p(-stay_probability))


@njit(cache=True)
def _conditional_stats(emission, limits, stay, advance):
    gamma = np.zeros_like(emission)
    transitions = np.zeros((emission.shape[1], 2))
    likelihood = 0.0
    for i in range(len(limits)-1):
        begin, end = limits[i], limits[i+1]
        logged = emission[begin:end]
        n = logged.shape[1]
        a, score = _forward(logged, stay, advance)
        if not np.isfinite(score):
            return gamma, transitions, score
        likelihood += score
        b = np.full(n, -np.inf)
        b[-2:] = 0.0
        gamma[end-1] = np.exp(a[-1]+b-score)
        for t in range(len(logged)-2, -1, -1):
            for s in range(n):
                same = stay[s] + logged[t+1, s] + b[s]
                move = -np.inf
                if s+1 < n:
                    move = advance[s] + logged[t+1, s+1] + b[s+1]
                transitions[s, 0] += np.exp(a[t, s]+same-score)
                transitions[s, 1] += np.exp(a[t, s]+move-score)
                b[s] = np.logaddexp(same, move)
                gamma[begin+t, s] = np.exp(a[t, s]+b[s]-score)
    return gamma, transitions, likelihood


def _corpus(data, front):
    waves = data.waves(front.audio)
    features, segments = data.originals(front)
    return SimpleNamespace(files=data.files, truth=data.truth, speakers=data.speakers,
                           segments=segments, features=features, audio=waves)


def _sil_samples(data, fold, expert):
    front = expert.config.frontend
    corpus = _corpus(data, front)
    unique, _ = bag_indices(data, fold.train_indices, expert.bag)

    def region(wave, source):
        x, outside = wide_features(wide_spectrum(wave, front, None, source), front, 1.0, source)
        return x[outside]

    originals = {i: region(corpus.audio[i], data.files[i]) for i in unique}

    def augment(_, wave, source):
        return region(wave, source)

    result, _, _, audit = _augment_train(corpus, unique, SimpleNamespace(features=front.audio),
                                         "V4-Noise", fold.seed_id,
                                         original_features=originals, augmented_features=augment)
    if {row["donor_speaker"] for row in audit} - set(data.speakers[unique]):
        raise RuntimeError("Nguồn nhiễu của GMM khoảng lặng nằm ngoài split fit.")
    return np.concatenate(result)


def fit_silence(data, directory, fold, expert, model):
    core = replace(expert, pad_ms=0, stay=0.9, refine=False, inference="identity")
    path = cache_path(directory, data, "sil", module_hash("training.py"), module_hash("silence.py"),
                      module_hash("acoustic.py"), fold.fit, fold.seed_id, asdict(core))
    if path.is_file():
        return joblib.load(path)
    frames = _sil_samples(data, fold, expert)
    standardized = model.scaler.transform(frames)
    sil = GaussianMixture(n_components=2, covariance_type="diag", reg_covar=EM.variance_floor,
                          random_state=SEED).fit(standardized)
    write_bundle(path, sil)
    return sil


def _refine_inputs(data, fold, expert):
    front = expert.config.frontend
    corpus = _corpus(data, front)
    unique, drawn = bag_indices(data, fold.train_indices, expert.bag)

    def region(wave, source, alpha=1.0):
        return wide_features(wide_spectrum(wave, front, expert.pad_ms, source), front, alpha, source)[0]

    original = {i: region(corpus.audio[i], data.files[i]) for i in unique}
    copied = []

    def augment(i, wave, source):
        copied.append(i)
        return region(wave, source)

    sequences, labels, _, audit = _augment_train(corpus, unique, SimpleNamespace(features=front.audio),
                                                 "V4-Both", fold.seed_id,
                                                 original_features=original, augmented_features=augment)
    if {row["donor_speaker"] for row in audit} - set(data.speakers[unique]):
        raise RuntimeError("Nguồn nhiễu của F1b nằm ngoài split fit.")
    origin = np.r_[unique, copied]
    copies = dict(zip(unique, [np.count_nonzero(drawn == i) for i in unique], strict=True))
    sampled = np.repeat(np.arange(len(origin)), [copies[i] for i in origin])
    features = [sequences[i] for i in sampled]
    words = list(np.asarray(labels)[sampled])
    for alpha in expert.train_alphas:
        features.extend(region(corpus.audio[i], data.files[i], alpha) for i in drawn)
        words.extend(data.truth[drawn])
    return features, np.asarray(words)


def _refine_word(model, sequences, sil, probability):
    """M-step chỉ cập nhật HMM từ, xác suất kết thúc cho phép hai trạng thái."""
    x = np.concatenate(sequences)
    x2 = x**2
    limits = np.r_[0, np.cumsum([len(seq) for seq in sequences])]
    sil_score = sil.score_samples(x)
    n = model.n_components
    stay_sil = np.log(probability)
    exit_sil = np.log1p(-probability)
    emissions = np.empty((len(x), n + 2))
    emissions[:, 0] = emissions[:, -1] = sil_score
    history = []
    for _ in range(10):
        means = model.means_.reshape(-1, x.shape[1])
        var = model.covars_.reshape(means.shape)
        inv = 1.0 / var
        constant = np.log(model.weights_.ravel()) - 0.5 * (np.log(2*np.pi*var) + means**2*inv).sum(axis=1)
        ll = x @ (means*inv).T - 0.5 * (x2 @ inv.T) + constant
        emissions[:, 1:-1] = np.logaddexp(ll[:, ::2], ll[:, 1::2])
        with np.errstate(divide="ignore"):
            stay = np.r_[stay_sil, np.log(model.transmat_.diagonal()[:-1]), stay_sil, 0.0]
            advance = np.r_[exit_sil, np.log(model.transmat_.diagonal(offset=1)), exit_sil, -np.inf]
        gamma, xi, score = _conditional_stats(emissions, limits, stay, advance)
        if not np.isfinite(score):
            raise FloatingPointError("F1b gặp chuỗi train không thể đi qua trạng thái từ cuối.")
        history.append(float(score))
        mix = np.exp(ll.reshape(len(x), n, 2) - emissions[:, 1:-1, None])
        joint = (gamma[:, 1:-1, None] * mix).reshape(len(x), -1)
        occupancy = joint.sum(axis=0)
        first = joint.T @ x
        second = joint.T @ x2
        stats = model._initialize_sufficient_statistics()
        stats["nobs"] = len(sequences)
        stats["trans"] = np.diag(xi[1:-1, 0]) + np.diag(xi[1:-2, 1], 1)
        stats["post_sum"] = gamma[:, 1:-1].sum(axis=0)
        stats["post_mix_sum"] = occupancy.reshape(n, 2)
        stats["m_n"] = first.reshape(model.means_.shape)
        stats["c_n"] = np.maximum(second - 2 * means * first + means**2 * occupancy[:, None], 0).reshape(model.means_.shape)
        model._do_mstep(stats)
    return history


def refine(data, fold, expert, recognizer, sil):
    features, words = _refine_inputs(data, fold, expert)
    updated = deepcopy(recognizer)
    histories = {}
    for word, model in updated.models.items():
        sequences = [updated.scaler.transform(features[i]) for i in np.flatnonzero(words == word)]
        histories[word] = _refine_word(model, sequences, sil, expert.stay)
    return updated, histories

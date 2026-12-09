"""SAT trên người nói train và MAP bias cho từng WAV độc lập."""

import numpy as np
from sklearn.mixture import GaussianMixture

from si_common import SEED
from si_hmm import forward_backward
from word_v7 import _joint_posteriors

STATIC = slice(0, 13)


def center_training(sequences, speakers, kinds):
    shifts = {}
    centered = [None] * len(sequences)
    for speaker in sorted(set(speakers)):
        for kind in sorted(set(kinds[speakers == speaker])):
            indices = np.flatnonzero((speakers == speaker) & (kinds == kind))
            mu = np.concatenate([sequences[i][:, STATIC] for i in indices]).mean(axis=0)
            shifts[speaker, kind] = mu
            for i in indices:
                seq = sequences[i].copy()
                seq[:, STATIC] -= mu
                centered[i] = seq
    return centered, shifts


def fit_prior(shifts, scaler):
    means = np.stack([mu / scaler.scale_[STATIC] for (_, kind), mu in shifts.items() if kind == "orig"])
    prior = GaussianMixture(2, covariance_type="diag", random_state=SEED, reg_covar=1e-3).fit(means)
    return prior.means_, prior.covariances_, np.log(prior.weights_)


def map_penalty(bias, mean, variance, log_weight, tau):
    return float(log_weight - 0.5 * np.sum(np.log(2 * np.pi * variance / tau) + tau * (bias - mean)**2 / variance))


def subtract_bias(sequence, bias):
    shifted = sequence.copy()
    shifted[:, STATIC] -= bias
    return shifted


def bias_terms(model, standardized):
    residual = standardized[:, None, None, :] - model.means_
    precision = 1.0 / model.covars_
    log_components = -0.5 * (
        (residual**2 * precision).sum(axis=3) + np.log(2 * np.pi * model.covars_).sum(axis=2)
    )
    with np.errstate(divide="ignore"):
        log_components += np.log(model.weights_)
    return (log_components, residual[:, :, :, STATIC] * precision[:, :, STATIC],
            precision[:, :, STATIC], model.transmat_.diagonal().copy(),
            model.transmat_.diagonal(offset=1).copy(), np.array([0, len(standardized)]))


def _shifted_posterior(model, standardized, bias, terms, *, posterior=True):
    component, target_precision, precision, stay, advance, limits = terms
    adjusted = component + target_precision @ bias - 0.5 * (precision @ bias**2)
    log_emission = np.logaddexp(adjusted[:, :, 0], adjusted[:, :, 1])
    maximum = log_emission.max(axis=1)
    scaled = np.exp(log_emission - maximum[:, None])
    if posterior:
        states, _, score = forward_backward(scaled, limits, stay, advance)
        if np.isfinite(score) and np.isfinite(states).all():
            return score + maximum.sum(), states[:, :, None] * np.exp(adjusted - log_emission[:, :, None])
        shifted = subtract_bias(standardized, bias)
        return model.score(shifted), _joint_posteriors(model, shifted)
    # Chỉ vòng cuối cần điểm, dùng đường forward sẵn có của hmmlearn.
    from hmmlearn import _hmmc

    return _hmmc.forward_log(model.startprob_, model.transmat_, log_emission)[0], None


def map_trace(model, standardized, mean, variance, log_weight, tau, iterations, terms=None):
    """Từng vòng E/M cho bias tĩnh, giữ tham số HMM cố định."""
    if terms is None:
        terms = bias_terms(model, standardized)
    _, target_precision, precision, _, _, _ = terms
    bias = mean.copy()
    prior_precision = tau / variance
    _, gamma = _shifted_posterior(model, standardized, bias, terms)
    result = []
    for i in range(iterations):
        occupancy = gamma.sum(axis=0)
        denominator = np.einsum("sk,skd->d", occupancy, precision) + prior_precision
        numerator = np.einsum("tsk,tskd->d", gamma, target_precision) + prior_precision * mean
        bias = numerator / denominator
        score, gamma = _shifted_posterior(model, standardized, bias, terms, posterior=i + 1 < iterations)
        result.append(score + map_penalty(bias, mean, variance, log_weight, tau))
    return result

"""Train-only duration models and Viterbi likelihood-ratio corrections."""

from dataclasses import dataclass

from hmmlearn import _hmmc
import numpy as np
from scipy.stats import gamma, norm
from threadpoolctl import threadpool_limits

from r02_states import Clustering, memberships, moments, squared_wasserstein


WORD_METHODS = ("D1", "D2", "D3")
STATE_METHODS = ("S1", "S2", "S3")
WEIGHTS = (0., .05, .1, .25, .5, 1.)


@dataclass(frozen=True)
class Hazard:
    log_survival: np.ndarray  # entry at index a is log P(D >= a + 1)
    log_stay: float  # geometric tail after all training exposures

    def survival(self, age):
        """Interpolate in cumulative hazard to rescale discrete durations."""
        index = np.arange(len(self.log_survival))
        return np.interp(age, index, self.log_survival) + np.maximum(age - index[-1], 0) * self.log_stay


def word_priors(train):
    widths = np.diff(train["features"].boundaries)
    keep = train["copy_type"] == "orig"
    lengths = widths[keep]
    grouped = np.stack([lengths[train["word_id"][keep] == w] for w in range(1, 53)])
    logs = np.log(grouped)
    mean, var = logs.mean(1), logs.var(1)
    raw_mean, raw_var = grouped.mean(1), grouped.var(1)
    alpha = grouped.shape[1] / (grouped.shape[1] + 8.)
    global_mean, global_var = logs.mean(), logs.var()
    shrunk_mean = alpha * mean + (1 - alpha) * global_mean
    shrunk_var = alpha * var + (1 - alpha) * global_var + alpha * (1 - alpha) * (mean - global_mean)**2
    return {"log_mean": mean, "log_std": np.sqrt(np.maximum(var, .05**2)),
            "gamma_shape": raw_mean**2 / np.maximum(raw_var, 1.), "gamma_scale": np.maximum(raw_var, 1.) / raw_mean,
            "pooled_mean": shrunk_mean, "pooled_std": np.sqrt(shrunk_var), "median": np.median(grouped, axis=1)}


def word_correction(length, priors):
    value = np.asarray(length)[:, None]
    log = np.log(value)
    return {"D1": norm.logpdf(log, priors["log_mean"], priors["log_std"]) - log,
            "D2": gamma.logpdf(value, priors["gamma_shape"], scale=priors["gamma_scale"]),
            "D3": norm.logpdf(log, priors["pooled_mean"], priors["pooled_std"]) - log}


def train_runs(path, train, offsets):
    runs = []
    with np.load(path, allow_pickle=False) as data:
        for cached, key in (("filenames", "file"), ("copy_type", "copy_type"), ("speaker", "speaker"), ("word_id", "word_id")):
            if not np.array_equal(data[cached], train[key]):
                raise ValueError(f"Training alignment inventory differs at {key}.")
        bounds, paths, n_states = data["offsets"], data["alignment"], data["n_states"]
        if not np.array_equal(bounds, train["features"].boundaries):
            raise ValueError("Training alignment frame offsets differ from MFCC.")
    for row in np.flatnonzero(train["copy_type"] == "orig"):
        word = int(train["word_id"][row]) - 1
        a, b = bounds[row:row + 2]
        state = paths[a:b]
        start, stop = offsets[word:word + 2]
        if state[0] != 0 or not np.isin(np.diff(state), (0, 1)).all() or state[-1] >= stop - start or n_states[row] != stop - start:
            raise ValueError("Not a valid training Viterbi path for V12.")
        width = np.bincount(state)
        for phase, duration in enumerate(width):
            if start + phase < stop - 1:
                runs.append((word, start + phase, int(duration), int(b - a), phase < len(width) - 1))
    return runs


def event_counts(runs, size, median=None):
    observed = [(j, max(1, round(d / length * median[w])) if median is not None else d, completed)
                for w, j, d, length, completed in runs]
    width = max(x[1] for x in observed)
    event, risk = np.zeros((size, width)), np.zeros((size, width))
    for state, duration, completed in observed:
        risk[state, :duration - (not completed)] += 1
        if completed:
            event[state, duration - 1] += 1
    return event, risk


def fit_hazards(states, runs, median):
    q = states.advance
    absolute, risk = event_counts(runs, len(q))
    relative, relative_risk = event_counts(runs, len(q), median)
    mean, var = moments(states)
    distance = np.sqrt(squared_wasserstein(mean, np.sqrt(var), mean, np.sqrt(var)))
    groups = memberships(states, {"D4": distance}, Clustering("C2", "D4", .50))
    others = groups @ groups.T - np.eye(len(q))
    other_risk = others @ risk
    borrowed = np.minimum(other_risk, 8.)
    group_rate = (others @ absolute + 2 * q[:, None]) / (other_risk + 2)
    estimates = {"S1": (absolute, risk), "S2": (relative, relative_risk),
                 "S3": (absolute + borrowed * group_rate, risk + borrowed)}
    result = {}
    for name, (events, exposed) in estimates.items():
        profile = (events + 2 * q[:, None]) / (exposed + 2)
        result[name] = tuple(Hazard(np.r_[0., np.cumsum(np.log1p(-p))], np.log1p(-base))
                             for p, base in zip(profile, q, strict=True))
    return result, {"events": int(absolute.sum()), "censored": sum(not r[4] for r in runs),
                    "unobserved_nonabsorbing_states": int(((q > 0) & (risk.sum(1) == 0)).sum()),
                    "clusters": groups.shape[1]}


def alignment(sequences, model, names):
    """All-label alignment only uses the acoustic features and model parameters."""
    length = np.asarray([len(x) for x in sequences])
    bounds = np.r_[0, np.cumsum(length)]
    frames = np.concatenate(sequences)
    width = max(hmm.n_components for name in names for hmm in model[name].values())
    output = np.zeros((len(length), len(names), 52, width), dtype=np.int16)
    likelihood = np.empty(output.shape[:-1])
    with threadpool_limits(limits=1):
        for j, name in enumerate(names):
            for word, hmm in model[name].items():
                emission = hmm._compute_log_likelihood(frames)
                for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
                    logp = emission[a:b]
                    _, states = _hmmc.viterbi(hmm.startprob_, hmm.transmat_, logp)
                    likelihood[i, j, word - 1], _ = _hmmc.forward_log(hmm.startprob_, hmm.transmat_, logp)
                    run = np.bincount(states)
                    output[i, j, word - 1, :len(run)] = run
    if not np.array_equal(output.sum(axis=3), np.broadcast_to(length[:, None, None], output.shape[:-1])):
        raise ValueError("Viterbi durations do not cover the entire WAV.")
    return output, likelihood


def state_correction(lengths, aligned, states, distributions, median):
    result = {}
    for method, profiles in distributions.items():
        value = np.zeros(aligned.shape[:-1])
        for w, (start, end) in enumerate(zip(states.offsets[:-1], states.offsets[1:], strict=True)):
            scale = median[w] / lengths[:, None] if method == "S2" else 1.
            for phase, j in enumerate(range(start, end - 1)):
                d = aligned[:, :, w, phase]
                age = np.maximum(d - 1, 0)
                completed = aligned[:, :, w, phase + 1] > 0
                profile, q = profiles[j], states.advance[j]
                observed = profile.survival(age * scale)
                tail = profile.survival((age + 1) * scale)
                survival_delta = observed - age * np.log1p(-q)
                exit_delta = np.log(-np.expm1(tail - observed)) - np.log(q)
                value[:, :, w] += np.where(d > 0, survival_delta + np.where(completed, exit_delta, 0.), 0.)
        result[method] = value / lengths[:, None, None]
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError("Nonfinite duration likelihood ratio.")
    return result

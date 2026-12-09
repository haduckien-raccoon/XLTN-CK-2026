"""R02 covariance sharing, new fMLLR features, and recalibrated R03 experts."""

from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
from threadpoolctl import threadpool_limits

import r02_sharing as share
import r02_states as states
import r03
from r03_experts import evidence, reference
from r03_features import acoustics, basic_features, candidate_summaries, emission_matrix, hmm_arrays
from r01_prototypes import score_packed
import v12
from word_v11 import Norm, _normalize_train
from word_audio import WORD_IDS
from word_v4 import _pack


S1_OPTIONS = {"method": "C2", "metric": "D4", "fraction": .50, "alpha": .50}
EXPERT_B3_QUANTILE = .40


def covariance_share(model, train, protocol):
    # Same component matching and occupancy-weighted templates as R02, with a
    # fixed S1 recipe so every cross-fit block can be built without held labels.
    mean, cov, mixture, offsets, stay, step = hmm_arrays(model)
    normalized, _ = _normalize_train(train, Norm(**protocol["baseline"]["normalization"]))
    occupancy = np.zeros(offsets[-1])
    common = model["common"]
    with threadpool_limits(limits=1):
        for w, x in zip(train["word_id"], normalized, strict=True):
            first, stop = offsets[w - 1:w + 1]
            _, posterior = common.models[w].score_samples(common.scaler.transform(x))
            occupancy[first:stop] += posterior.sum(0)
    n = np.diff(offsets)
    acoustic = states.States(np.repeat(WORD_IDS, n), np.concatenate([np.arange(k) for k in n]), offsets,
                             mean, cov, np.exp(mixture), np.exp(stay), np.exp(step), occupancy)
    mean, var = states.moments(acoustic)
    distance = np.sqrt(states.squared_wasserstein(mean, np.sqrt(var), mean, np.sqrt(var)))
    config = {k: v for k, v in S1_OPTIONS.items() if k != "alpha"}
    memberships = states.memberships(acoustic, {"D4": distance}, states.Clustering(**config))
    covariance = share.apply(acoustic, share.templates(acoustic, memberships), "S1", S1_OPTIONS["alpha"]).covars
    updated = deepcopy(model)
    for group in v12.banks(updated).values():
        for word, hmm in group.items():
            first, stop = offsets[word - 1:word + 1]
            hmm.covars_ = covariance[first:stop].copy()
    return updated


def alignment_features(parameters, sequences, best):
    means, covar, mixture, offsets, stay, step = parameters
    bounds = np.r_[0, np.cumsum([len(x) for x in sequences])]
    x = np.concatenate(sequences)
    inverse = 1 / covar.reshape(-1, x.shape[1])
    variance = x**2 @ (-.5 * inverse.T)
    constant = -.5 * np.log(2 * np.pi * covar.reshape(inverse.shape)).sum(1)
    emissions = []
    for bank in means:
        mu = bank.reshape(inverse.shape)
        slopes = mu * inverse
        gaussian = x @ slopes.T + variance + (constant - .5 * (mu * slopes).sum(1))
        emissions.append(emission_matrix(gaussian, mixture))
    return candidate_summaries(np.stack(emissions), best, bounds, offsets, stay, step)


def features(model, sequences, points, remaining):
    """Recompute likelihood and alignment features after fMLLR, retaining raw F5/F6."""
    parameters = hmm_arrays(model)
    best, scores = points.argmax(1), points.max(1)
    frames = np.asarray([len(x) for x in sequences])
    blocks = [alignment_features(parameters, sequences[i:i + 24], best[i:i + 24])
              for i in range(0, len(sequences), 24)]
    f2, f3, f4 = (np.concatenate(values) for values in zip(*blocks, strict=True))
    return {**remaining, "scores": scores, "frames": frames, "winner": best.astype(np.uint8),
            "F1": basic_features(scores, frames), "F2": f2, "F3": f3, "F4": f4}


def raw_features(raw, medoids):
    query = _pack([medoids["scaler"].transform(x) for x in raw])
    references = _pack(medoids["sequences"])
    dtw = score_packed(query.samples, query.boundaries, references.samples, references.boundaries,
                      0, np.zeros(len(raw)), np.zeros(len(WORD_IDS)))
    return {"F5": dtw[:, :, None], "F6": np.stack([acoustics(x) for x in raw])}


def fit_expert(template, training, selection=None):
    choice = {**template, **(selection or {})}
    expert, rule = r03.setup_model(choice, training)
    scale = r03.scale(training)
    if rule.quantile is not None:
        rule = replace(rule, threshold=float(np.quantile(reference(training)[2], rule.quantile)))
    return {"model": expert, "rule": asdict(rule), "scale": scale}


def tune_expert(template, training, validation):
    expert = fit_expert(template, training)
    ref = reference(validation)
    responses = evidence(expert["model"], validation, ref[0])
    baseline = ref[0][:, 0] + 1
    candidates = []
    for rule in r03.rules("D4", reference(training)[2]):
        predicted = r03.decision(rule, ref, responses, expert["scale"])[0]
        result = r03.counts(predicted, validation["truth"], baseline, validation["speaker"])
        candidates.append((rule, result))
    selected, _ = max(candidates, key=lambda pair: (pair[1]["correct"], -pair[1]["broken"], -pair[1]["changes"],
                                                   pair[0].alpha, pair[0].minimum))
    expert["rule"] = asdict(selected)
    return expert, [{**asdict(rule), **stats} for rule, stats in candidates]


def expert_score(fitted, data):
    ref = reference(data)
    answers = evidence(fitted["model"], data, ref[0])
    labels = r03.decision(r03.Rule(**fitted["rule"]), ref, answers, fitted["scale"])[0] - 1
    points = data["scores"].copy()
    row, winners = np.arange(len(points)), ref[0][:, 0]
    points[row, winners], points[row, labels] = points[row, labels].copy(), points[row, winners].copy()
    return points

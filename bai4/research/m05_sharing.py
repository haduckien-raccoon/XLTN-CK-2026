"""Apply frozen R02-S1 shrinkage to word-state covariances in Nhi's pipelines."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np

from r02_sharing import apply, templates
from r02_states import Clustering, States, memberships, moments, squared_wasserstein
from si_common import WORD_IDS
from si_frontend import apply_cmn
from si_stack import _training, choose_warp, fit_spec
from si_v2.acoustic import warped_originals
from si_v2.silence import _conditional_stats, _refine_inputs
from si_v2.training import Expert, augmented_data


# Reuse the M02 configuration selected for its fifth fold before M05 existed.
CLUSTERING = Clustering("C2", "D4", .75)
ALPHA = .75
SETTING = {**asdict(CLUSTERING), "alpha": ALPHA, "family": "S1"}


def occupancy(recognizer, features, labels, *, sil=None, stay=None):
    """Accumulate state gamma over the parent's actual training sequences."""
    output = []
    for word in WORD_IDS:
        model = recognizer.models[word]
        x = [recognizer.scaler.transform(features[i]) for i in np.flatnonzero(labels == word)]
        lengths = [len(seq) for seq in x]
        frames = np.concatenate(x)
        if sil is None:
            objective, gamma = model.score_samples(frames, lengths)
        else:
            word_emission = model._compute_log_likelihood(frames)
            silence = sil.score_samples(frames)
            emission = np.column_stack((silence, word_emission, silence))
            with np.errstate(divide="ignore"):
                loop = np.r_[np.log(stay), np.log(model.transmat_.diagonal()[:-1]), np.log(stay), 0.0]
                advance = np.r_[np.log1p(-stay), np.log(model.transmat_.diagonal(1)), np.log1p(-stay), -np.inf]
            gamma, _, objective = _conditional_stats(emission, np.r_[0, np.cumsum(lengths)], loop, advance)
        if not np.isfinite(objective) or not np.isfinite(gamma).all() or not np.allclose(gamma.sum(1), 1):
            raise ValueError(f"Invalid training-state posterior for word {word}.")
        output.append((gamma if sil is None else gamma[:, 1:-1]).sum(0))
    return np.concatenate(output)


def shared_bank(recognizers, counts):
    """Keep cluster-bank means and transitions, changing covariance only."""
    models = tuple(tuple(r.models[w] for w in WORD_IDS) for r in recognizers)
    anchor = models[-1]
    sizes = [m.n_components for m in anchor]
    offsets = np.r_[0, np.cumsum(sizes)]
    if any(m.n_mix != 2 or m.covariance_type != "diag" for bank in models for m in bank):
        raise ValueError("R02 S1 requires two diagonal Gaussian components per state.")
    covariance = np.concatenate([m.covars_ for m in anchor])
    for bank in models:
        for gmm, original in zip(bank, anchor, strict=True):
            if not all(np.array_equal(getattr(gmm, param), getattr(original, param))
                       for param in ("covars_", "weights_", "transmat_", "startprob_")):
                raise ValueError("Expected MAP banks to inherit covariance, weights and topology.")
    state = States(np.repeat(WORD_IDS, sizes), np.concatenate([np.arange(n) for n in sizes]), offsets,
                   np.stack([np.concatenate([m.means_ for m in bank]) for bank in models]), covariance,
                   np.concatenate([m.weights_ for m in anchor]), np.concatenate([m.transmat_.diagonal() for m in anchor]),
                   np.concatenate([np.r_[m.transmat_.diagonal(1), 0.] for m in anchor]), counts)
    mean, var = moments(state)
    std = np.sqrt(var)
    distance = {"D4": np.sqrt(squared_wasserstein(mean, std, mean, std))}
    matrix = memberships(state, distance, CLUSTERING)
    estimate = apply(state, templates(state, matrix), "S1", ALPHA).covars
    if not np.isfinite(estimate).all() or (estimate < .05).any():
        raise ValueError("Invalid shared covariance.")
    covars = np.split(estimate, offsets[1:-1])
    fitted = deepcopy(recognizers)
    fixed = ("means_", "weights_", "transmat_", "startprob_")
    for old, new in zip(recognizers, fitted, strict=True):
        for w, value in zip(WORD_IDS, covars, strict=True):
            new.models[w].covars_ = value.copy()
            if not all(np.array_equal(getattr(old.models[w], p), getattr(new.models[w], p)) for p in fixed):
                raise ValueError("S1 changed a parameter outside covariance.")
    summary = {"states": len(covariance), "clusters": matrix.shape[1],
               "changed_states": int(np.count_nonzero((estimate != covariance).any(axis=(1, 2))))}
    return fitted, summary


def shared_branch(data, fold, config, branch, factors=None):
    _, features, words, _, _, _ = _training(data, fold.train_indices, fit_spec(config), fold.seed_id, 1,
                                             factors=factors, common=branch)
    anchor = branch["banks"][0][0]
    banks = branch["banks"][config.bank_tau]
    members = (*[r for r in banks if r is not anchor], anchor)
    updated, summary = shared_bank(members, occupancy(anchor, features, words))
    result = {0: [updated[-1]]}
    if config.bank_tau:
        result[config.bank_tau] = [updated[-1], *updated[:-1]]
    return {**branch, "banks": result}, summary


def shared_member(data, fold, member):
    expert = member["expert"]
    if expert.refine:
        features, labels = _refine_inputs(data, fold, expert)
        counts = occupancy(member["recognizer"], features, labels, sil=member["sil"], stay=expert.stay)
    elif expert.fit_spec() == Expert(config=expert.config):
        common = {"banks": {0: [member["recognizer"]]}}
        _, features, labels, _, _, _ = _training(data, fold.train_indices, expert.config, fold.seed_id, 1, common=common)
        counts = occupancy(member["recognizer"], features, labels)
    else:
        _, drawn, samples, order = augmented_data(data, fold, expert)
        raw = [samples.features[i] for i in order]
        labels = data.truth[samples.indices[order]]
        if expert.train_alphas:
            more, words = warped_originals(data, drawn, expert)
            raw.extend(more)
            labels = np.r_[labels, words]
        features = [apply_cmn(seq, expert.config.frontend) for seq in raw]
        counts = occupancy(member["recognizer"], features, labels)
    (model,), summary = shared_bank((member["recognizer"],), counts)
    return {**member, "recognizer": model}, summary


def share_bundle(data, fold, parent):
    """Reuse the bank routing, VTLN and F2 fusion of the original predictor."""
    if parent.get("plan_version") == 2:
        values = [shared_member(data, fold, member) for member in parent["members"]]
        return {**parent, "members": [m for m, _ in values], "m05": SETTING}, [s for _, s in values]
    config = parent["config"]
    base, summary = shared_branch(data, fold, config, parent["base"])
    warped = None
    details = [summary]
    if parent["warped"] is not None:
        wave = data.waves(config.frontend.audio)
        original = data.originals(config.frontend)[0]
        spec = fit_spec(config)
        factors = {i: choose_warp(wave[i], original[i], parent["base"], spec, [int(data.truth[i]) - 1], data.files[i])[0]
                   for i in fold.train_indices}
        for key, value in parent["warped"]["train_alpha_counts"].items():
            if sum(factor == float(key) for factor in factors.values()) != value:
                raise ValueError("Warped occupancy would use a different training alpha inventory.")
        warped, summary = shared_branch(data, fold, config, parent["warped"], factors)
        details.append(summary)
    return {**parent, "base": base, "warped": warped, "m05": SETTING}, details

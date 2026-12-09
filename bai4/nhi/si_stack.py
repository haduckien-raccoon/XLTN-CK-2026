"""Fit các bank và suy luận một WAV từ gói mô hình đã đóng băng."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from si_augment import augmented
from si_banks import cluster_speakers, map_banks
from si_common import BASELINE, EM, TRIAL, WORD_IDS, digest, source_manifest
from si_frontend import apply_cmn, extract, fit_mean_target, from_spectrum, spectrum
from si_hmm import fit_recognizer_fast, forward_words
from si_sat import bias_terms, center_training, fit_prior, map_penalty, map_trace, subtract_bias
from word_audio import N_MFCC, read_waveform
from word_v9 import MMIConfig, _fit_mmi
from word_v10 import state_counts

FACTORS = (1.0, 0.98, 1.02, 0.96, 1.04, 0.94, 1.06, 0.92, 1.08, 0.90, 1.10, 0.88, 1.12)
SCHEMA = 14


def fit_spec(config):
    """Các lựa chọn chỉ đổi cách chấm dùng chung một lần fit."""
    return replace(config, sat="lite" if config.sat != "off" else "off",
                   tau=1.0, top_k=3, map_iterations=1, bank_tau=0, vtln_weight=0.0)


def _training(data, indices, config, seed_id, jobs, factors=None, common=None):
    samples = augmented(data, indices, config.frontend, config.augment, seed_id, factors=factors)
    speakers = data.speakers[samples.indices]
    words = data.truth[samples.indices]
    mask = samples.kinds == "orig"
    raw_sequences = [samples.features[i] for i in range(len(words))]
    target = fit_mean_target(raw_sequences[:len(indices)], speakers[mask]) if config.frontend.mean_target else None
    sequences = [apply_cmn(seq, config.frontend, target) for seq in raw_sequences]
    if config.sat != "off":
        sequences, shifts = center_training(sequences, speakers, samples.kinds)
    if common is not None:
        return {**common, "banks": {0: common["banks"][0]}}, sequences, words, speakers, mask, raw_sequences
    layout = state_counts({"features": samples.features, "word_id": words}, TRIAL.rule)
    recognizer = fit_recognizer_fast(sequences, words, layout, jobs=jobs)
    prior = fit_prior(shifts, recognizer.scaler) if config.sat != "off" else None
    mmi_history = None
    if config.mmi:
        checkpoints, mmi_history = _fit_mmi(recognizer, [x for x, orig in zip(sequences, mask, strict=True) if orig],
                                            words[mask], MMIConfig(), EM.variance_floor, (4,))
        recognizer = checkpoints[4]
    branch = {"banks": {0: [recognizer]}, "prior": prior, "mean_target": target,
              "layout": layout, "mmi_history": mmi_history,
              "noise_donors": sorted(set(samples.noise_donors)), "copies": len(words)}
    return branch, sequences, words, speakers, mask, raw_sequences


def _fit_branch(data, indices, config, seed_id, jobs, taus, factors=None, common=None):
    branch, sequences, words, speakers, original, raw = _training(data, indices, config, seed_id, jobs, factors, common)
    if taus:
        # Dùng MFCC trước SAT và CMN để giữ thông tin phân cụm người nói.
        memberships, details = cluster_speakers(raw[:len(indices)], speakers[original])
        assignments = np.asarray([memberships[s] for s in speakers])
        branch["banks"].update(map_banks(branch["banks"][0][0], sequences, words, assignments, taus))
        branch["clusters"] = details
    return branch


def fit_family(data, indices, config, seed_id, *, jobs=1, taus=(), vtln=False, base=None, common=None):
    base = base or _fit_branch(data, indices, config, seed_id, jobs, taus, common=common)
    warped = None
    if vtln:
        waves = data.waves(config.frontend.audio)
        originals = data.originals(config.frontend)[0]
        factors = {}
        for i in indices:
            source = data.files[i]
            factors[i], _ = choose_warp(waves[i], originals[i], base, config, [int(data.truth[i]) - 1], source)
        warped = _fit_branch(data, indices, config, seed_id, jobs, taus, factors=factors)
        warped["train_alpha_counts"] = {str(a): sum(value == a for value in factors.values()) for a in FACTORS}
    return base, warped


@lru_cache(maxsize=32)
def _bank_parameters(models):
    """Chuẩn bị hằng số acoustic đã đóng băng để chấm toàn bộ từ cùng một WAV."""
    means = np.concatenate([model.means_.reshape(-1, N_MFCC) for model in models], axis=0)
    variances = np.concatenate([model.covars_.reshape(-1, N_MFCC) for model in models], axis=0)
    precision = 1.0 / variances
    weights = np.concatenate([model.weights_.ravel() for model in models])
    boundaries = np.r_[0, np.cumsum([model.n_components for model in models])]
    stay = np.concatenate([model.transmat_.diagonal() for model in models])
    advance = np.concatenate([np.r_[model.transmat_.diagonal(offset=1), 0.0] for model in models])
    with np.errstate(divide="ignore"):
        constant = np.log(weights) - 0.5 * (np.log(2 * np.pi * variances) + means**2 * precision).sum(axis=1)
        return ((means * precision).T.copy(), (-0.5 * precision).T.copy(), constant, boundaries,
                np.log(stay), np.log(advance))


def _raw_scores(recognizer, standardized, columns=None):
    selected = WORD_IDS if columns is None else (WORD_IDS[col] for col in columns)
    models = tuple(recognizer.models[w] for w in selected)
    first, second, constant, bounds, stay, advance = _bank_parameters(models)
    components = standardized @ first + standardized**2 @ second + constant
    emissions = np.logaddexp(components[:, ::2], components[:, 1::2])
    return forward_words(emissions, bounds, stay, advance)


def _first_pass(recognizer, standardized, prior, columns=None):
    means, _, _ = prior
    return np.stack([_raw_scores(recognizer, subtract_bias(standardized, m), columns) for m in means])


def choose_warp(wave, identity, base, config, columns, source="WAV"):
    """Chọn alpha theo Top-3 của chính WAV và prior yếu quanh alpha = 1 như V8."""
    front = config.frontend
    recognizer = base["banks"][0][0]
    prior = base["prior"]
    power, normalized = spectrum(wave, front, source)
    best = -np.inf
    chosen = (1.0, identity)
    for factor in FACTORS:
        raw = identity if factor == 1.0 else from_spectrum(power, normalized, front, factor, source)
        x = recognizer.scaler.transform(apply_cmn(raw, front, base["mean_target"]))
        if prior is None:
            score = _raw_scores(recognizer, x, columns).max()
        else:
            score = _first_pass(recognizer, x, prior, columns).max()
        value = score / len(raw) - 0.15 * ((factor - 1.0) / 0.05)**2
        if value > best:
            best, chosen = value, (factor, raw)
    return chosen


def _bank_variants(recognizer, sequence, prior, configs):
    standardized = recognizer.scaler.transform(sequence)
    if prior is None:
        return {config: _raw_scores(recognizer, standardized) for config in configs}
    means, variances, weights = prior
    likelihoods = _first_pass(recognizer, standardized, prior)
    order = np.argsort(-likelihoods, axis=1, kind="stable")
    by_tau = {}
    for config in configs:
        by_tau.setdefault(config.tau, []).append(config)
    results = {}
    shortlists = {k: _shortlist(order, k) for k in {c.top_k for c in configs if c.sat == "map"}}
    terms = {col: bias_terms(recognizer.models[WORD_IDS[col]], standardized)
             for col in shortlists[max(shortlists)]} if shortlists else {}
    for tau, group in by_tau.items():
        initial = likelihoods + np.array([map_penalty(m, m, v, w, tau)
                                           for m, v, w in zip(*prior, strict=True)])[:, None]
        search = [c for c in group if c.sat == "map"]
        traces = {}
        needed_by_word = {}
        for c in search:
            for col in shortlists[c.top_k]:
                needed_by_word[col] = max(needed_by_word.get(col, 0), c.map_iterations)
        for col, needed in needed_by_word.items():
            traces[col] = np.asarray([
                map_trace(recognizer.models[WORD_IDS[col]], standardized, m, v, w, tau, needed, terms[col])
                for m, v, w in zip(means, variances, weights, strict=True)
            ])
        for config in group:
            if config.sat == "lite":
                results[config] = likelihoods.max(axis=0)
            else:
                scores = initial.max(axis=0)
                for col in shortlists[config.top_k]:
                    scores[col] = traces[col][:, config.map_iterations - 1].max()
                results[config] = scores
    return results


def _shortlist(order, k):
    return np.unique(order[:, :k])


def _score_branch(raw, branch, configs):
    results = {}
    by_bank = {}
    for config in configs:
        by_bank.setdefault(config.bank_tau, []).append(config)
    first = configs[0]
    sequence = apply_cmn(raw, first.frontend, branch["mean_target"])
    for tau, group in by_bank.items():
        branch_scores = [_bank_variants(model, sequence, branch["prior"], group) for model in branch["banks"][tau]]
        for config in group:
            results[config] = np.maximum.reduce([scores[config] for scores in branch_scores])
    return results


def predict_variants(wave, raw, base, warped, configs, source="WAV"):
    """Chấm các cấu hình dùng chung phép tính acoustic trên đúng một WAV."""
    # VTLN chỉ khác trọng số, dùng chung cả điểm chưa warp và điểm đã warp.
    unweighted = {config: replace(config, vtln_weight=0.0) if config.vtln_weight else config for config in configs}
    all_configs = list(dict.fromkeys(unweighted.values()))
    base_scores = _score_branch(raw, base, all_configs)
    result = {config: base_scores[unweighted[config]] / len(raw) for config in configs}
    warped_configs = list(dict.fromkeys(unweighted[config] for config in configs if config.vtln_weight))
    for anchor in warped_configs:
        order = np.argsort(-base_scores[anchor], kind="stable")
        _, seq = choose_warp(wave, raw, base, anchor, order[:3], source)
        warped_scores = _score_branch(seq, warped, [anchor])[anchor] / len(seq)
        for config in configs:
            if config.vtln_weight and unweighted[config] == anchor:
                result[config] = (1.0 - config.vtln_weight) * result[config] + config.vtln_weight * warped_scores
    if any(scores.shape != (len(WORD_IDS),) or not np.isfinite(scores).all() for scores in result.values()):
        raise ValueError(f"Cần 52 điểm hữu hạn cho WAV {source}.")
    return result


def make_bundle(data, indices, config, base, warped, manifest):
    def keep(branch):
        if branch is None:
            return None
        return {**branch, "banks": {0: branch["banks"][0], config.bank_tau: branch["banks"][config.bank_tau]}}

    return {"version": SCHEMA, "labels": data.labels, "word_ids": WORD_IDS, "n_features": N_MFCC,
            "config": config, "base": keep(base), "warped": keep(warped),
            "train_speakers": "".join(sorted(set(data.speakers[indices]))),
            "trial": TRIAL, "em": EM, "manifest": manifest, "code_hash": digest(manifest["sources"])}


def load_bundle(path, *, check_manifest=True):
    bundle = joblib.load(Path(path))
    if (bundle.get("version") != SCHEMA or bundle.get("n_features") != N_MFCC
            or tuple(bundle.get("word_ids", ())) != WORD_IDS or tuple(bundle.get("labels", ())) != WORD_IDS):
        raise ValueError(f"Gói {path} không có schema v14 hoặc sai thứ tự 52 mã từ.")
    if check_manifest and bundle["code_hash"] != digest(source_manifest()["sources"]):
        raise ValueError("Hash mã nguồn khác lúc fit. Dùng đúng bản mã đi kèm model hoặc huấn luyện lại.")
    return bundle


def predict_one(wav, bundle):
    """Trả 52 điểm theo VC001–VC052. Chỉ đọc tín hiệu của đúng WAV được truyền."""
    config = bundle["config"]
    wave = read_waveform(Path(wav), config.frontend.audio)
    raw, _ = extract(wave, config.frontend, wav)
    return predict_variants(wave, raw, bundle["base"], bundle["warped"], [config], wav)[config]

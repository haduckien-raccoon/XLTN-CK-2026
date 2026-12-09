"""CPU scoring and frozen preprocessing for final Bài 4 models."""

from hmmlearn import _hmmc
import numpy as np
from threadpoolctl import threadpool_limits

from common import LEGACY
import r05_adapt as fm
import v12
from word_audio import WORD_IDS


def normalize(raw, model, speakers, order, mode):
    common = model["common"]
    norm = common.normalization
    if norm["mode"] != "N1":
        raise ValueError("Final V12 scoring requires the frozen N1 normalization.")
    if mode == "inductive":
        return [common.scaler.transform(x - norm["train_mu"]) for x in raw]
    lengths = np.asarray([len(x) for x in raw])
    sums = np.asarray([x.sum(axis=0) for x in raw])
    center = np.broadcast_to(norm["train_mu"], sums.shape).copy()
    for speaker in sorted(set(speakers)):
        rows = np.flatnonzero(speakers == speaker)
        rows = rows[np.argsort(order[rows], kind="stable")]
        if mode == "batch":
            center[rows] = sums[rows].sum(0) / lengths[rows].sum()
        elif len(rows) > norm["n_min"]:
            n = norm["n_min"]
            center[rows[n:]] = np.cumsum(sums[rows], axis=0)[n-1:-1] / np.cumsum(lengths[rows])[n-1:-1, None]
    return [common.scaler.transform(x - mu) for x, mu in zip(raw, center, strict=True)]


def banks(model, features):
    combined = np.concatenate(features)
    bounds = np.r_[0, np.cumsum([len(x) for x in features])]
    result = np.empty((len(features), 3, len(WORD_IDS)))
    with threadpool_limits(limits=1):
        for b, models in enumerate(v12.banks(model).values()):
            for i, word in enumerate(WORD_IDS):
                hmm = models[word]
                emission = hmm._compute_log_likelihood(combined)
                for row, (a, z) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
                    result[row, b, i], _ = _hmmc.forward_log(hmm.startprob_, hmm.transmat_, emission[a:z])
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite likelihood in final three-bank scoring.")
    return result


def bank_scale(points, lengths):
    return np.maximum(np.median((points / lengths[:, None, None]).std(axis=2), axis=0), 1e-3)


def equal_fusion(points, lengths, scale):
    values = points / lengths[:, None, None]
    return ((values - values.mean(axis=2, keepdims=True)) / scale[None, :, None]).mean(axis=1)


def adapted(model, queries, points, speakers, order, mode, config, *, scorer=banks, features=False, engine=None):
    return fm.adapt(queries, list(v12.banks(model).values()), model if engine is None else engine,
                    points, speakers, order, mode, fm.Adaptation(**config),
                    score_fn=scorer, return_features=features)


def relative_batch_adapt(model, sequences, scores, speakers, order, quantile, *, scorer=banks, engine=None):
    """Recalibrate confidence separately on each unlabeled Batch speaker."""
    lengths = np.asarray([len(s) for s in sequences])
    gaps = fm.confidence(scores, lengths)
    output, used, transformed, thresholds = scores.copy(), np.zeros(len(scores), dtype=bool), list(sequences), {}
    for person in sorted(set(speakers)):
        rows = np.flatnonzero(speakers == person)
        limit = float(np.quantile(gaps[rows], quantile))
        config = {"family": "B3", "tactic": "T1", "ridge": 1., "quantile": quantile, "threshold": limit}
        output[rows], used[rows], changed = adapted(model, [sequences[i] for i in rows], scores[rows],
                                                    speakers[rows], order[rows], "batch", config, scorer=scorer,
                                                    features=True, engine=engine)
        for i, value in zip(rows, changed, strict=True):
            transformed[i] = value
        thresholds[str(person)] = limit
    return output, used, transformed, thresholds

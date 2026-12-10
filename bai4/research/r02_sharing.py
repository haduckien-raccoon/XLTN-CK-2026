"""Component alignment, acoustic shrinkage, and a compact left-to-right scorer."""

from dataclasses import dataclass
from types import SimpleNamespace

from numba import njit, prange
import numpy as np
from scipy.special import logsumexp

ALPHAS = (.10, .25, .50, .75, 1.0)
FAMILIES = ("S1", "S2", "S3", "S4", "S5")
MIN_VARIANCE = .05


@dataclass
class Acoustic:
    means: np.ndarray
    covars: np.ndarray
    weights: np.ndarray


@dataclass
class Templates:
    acoustic: Acoustic
    active: np.ndarray


def original(states):
    return Acoustic(states.means, states.covars, states.weights)


def templates(states, memberships):
    """Pool components in a cluster after exact two-component assignment to an anchor."""
    mu, var, weight = states.means, states.covars, states.weights
    mean_pool, cov_pool, weight_pool = np.zeros_like(mu), np.zeros_like(var), np.zeros_like(weight)
    active = np.zeros(len(weight), dtype=bool)
    stdev = np.sqrt(var)
    for c in range(memberships.shape[1]):
        idx = np.flatnonzero(memberships[:, c] > 0)
        if not len(idx):
            continue
        membership = memberships[idx, c]
        if len(idx) == 1:
            mean_pool[:, idx] += membership[None, :, None, None] * mu[:, idx]
            cov_pool[idx] += membership[:, None, None] * var[idx]
            weight_pool[idx] += membership[:, None] * weight[idx]
            continue
        active[idx] = True
        occupancy = np.maximum(states.occupancy[idx], 1e-9) * membership
        anchor = idx[occupancy.argmax()]
        normal = ((mu[-1, idx] - mu[-1, anchor])**2 + (stdev[idx] - stdev[anchor])**2).sum(axis=(1, 2))
        swapped = ((mu[-1, idx, ::-1] - mu[-1, anchor])**2
                   + (stdev[idx, ::-1] - stdev[anchor])**2).sum(axis=(1, 2))
        reverse = np.where(swapped < normal, 1, 0)
        order = np.column_stack((reverse, 1 - reverse))
        aligned_mu = mu[:, idx[:, None], order]
        aligned_var, aligned_weight = var[idx[:, None], order], weight[idx[:, None], order]
        mass = occupancy[:, None] * aligned_weight
        effective = mass.sum(axis=0)
        shared_mu = np.einsum("bimd,im->bmd", aligned_mu, mass) / effective[:, None]
        shared_cov = np.einsum("imd,im->md", aligned_var, mass) / effective[:, None]
        shared_w = effective / effective.sum()
        mean_pool[:, idx] += membership[None, :, None, None] * shared_mu[:, order]
        cov_pool[idx] += membership[:, None, None] * shared_cov[order]
        weight_pool[idx] += membership[:, None] * shared_w[order]
    if not np.allclose(memberships.sum(axis=1), 1.0):
        raise ValueError("Each state needs unit membership mass.")
    mean_pool[:, ~active] = mu[:, ~active]
    cov_pool[~active], weight_pool[~active] = var[~active], weight[~active]
    return Templates(Acoustic(mean_pool, np.maximum(cov_pool, MIN_VARIANCE), weight_pool), active)


def component_stats(states, posterior, train, fit, protocol):
    """One train-only update with frozen state posteriors and component responsibilities."""
    from word_v11 import Norm, _normalize_train
    from word_v12 import _train_clusters, fit_clusters

    norm = Norm(**protocol["baseline"]["normalization"])
    sequences, _ = _normalize_train(train, norm)
    common = fit["common"]
    frames = common.scaler.transform(np.concatenate(sequences))
    boundaries = train["features"].boundaries
    cluster = fit_clusters(train, protocol["baseline"]["map"]["k"])
    assigned = _train_clusters(train, cluster)
    weight = np.zeros(states.means.shape[:-1])
    weighted_sum = np.zeros_like(states.means)
    constant = -0.5 * (np.log(2 * np.pi * states.covars)).sum(axis=-1) + np.log(states.weights)
    for i, word in enumerate(train["word_id"]):
        a, b = states.offsets[int(word) - 1:int(word) + 1]
        first, stop = boundaries[i:i + 2]
        obs = frames[first:stop]
        gamma = posterior[first:stop, :b-a]
        for bank in (int(assigned[i]), len(states.means) - 1):
            delta = obs[:, None, None] - states.means[bank, a:b]
            likelihood = constant[a:b] - 0.5 * (delta**2 / states.covars[a:b]).sum(axis=-1)
            resp = gamma[:, :, None] * np.exp(likelihood - logsumexp(likelihood, axis=-1, keepdims=True))
            weight[bank, a:b] += resp.sum(axis=0)
            weighted_sum[bank, a:b] += np.einsum("tjm,td->jmd", resp, obs)
    return weight, weighted_sum


def blend(a, b, alpha):
    return b if alpha == 1.0 else (1 - alpha) * a + alpha * b


def apply(states, shared, family, alpha, stats=None):
    src, center = original(states), shared.acoustic
    active = shared.active
    if family == "S0" or not active.any():
        return src
    means = blend(src.means, center.means, alpha) if family in ("S2", "S3", "S4") else src.means
    covars = blend(src.covars, center.covars, alpha) if family in ("S1", "S3", "S4", "S5") else src.covars
    weights = center.weights if family == "S4" else src.weights
    if family == "S5":
        means = center.means.copy()
        if alpha < 1:
            count, total = stats
            typical = np.median(count[count > 0])
            penalty = typical * alpha / (1 - alpha)
            means += (total - count[..., None] * center.means) / (count[..., None] + penalty)
        means[:, ~active] = src.means[:, ~active]
    return Acoustic(means, np.maximum(covars, MIN_VARIANCE), weights)


def prepare_validation(model, validation):
    from common import inference_part
    import v12

    features = v12.input_features(model, inference_part(validation))
    frames = model["common"].scaler.transform(np.concatenate(features))
    return frames, frames**2, np.r_[0, np.cumsum([len(seq) for seq in features])]


@njit(inline="always", cache=True)
def log_pair(a, b):
    high, low = max(a, b), min(a, b)
    if high == -np.inf or high - low > 36:
        return high
    return high + np.log1p(np.exp(low - high))


@njit(parallel=True, cache=True)
def forward(emissions, boundaries, offsets, stay, advance, weights):
    words, n = len(offsets) - 1, len(boundaries) - 1
    out = np.empty((n, words))
    for item in prange(n * words):
        row, col = item // words, item % words
        start, end = offsets[col], offsets[col + 1]
        first, stop = boundaries[row], boundaries[row + 1]
        count = end - start
        lattice = np.full(count, -np.inf)
        j = 2 * start
        lattice[0] = log_pair(emissions[first, j] + weights[j], emissions[first, j + 1] + weights[j + 1])
        for frame in range(first + 1, stop):
            reachable = min(count - 1, frame - first)
            for i in range(reachable, 0, -1):
                j = 2 * (start + i)
                point = log_pair(emissions[frame, j] + weights[j], emissions[frame, j + 1] + weights[j + 1])
                lattice[i] = point + log_pair(lattice[i] + stay[start + i], lattice[i - 1] + advance[start + i - 1])
            j = 2 * start
            lattice[0] += stay[start] + log_pair(
                emissions[frame, j] + weights[j], emissions[frame, j + 1] + weights[j + 1],
            )
        total = -np.inf
        for i in range(count):
            total = log_pair(total, lattice[i])
        out[row, col] = total
    return out


def score(acoustic, prepared, offsets, stay, advance):
    frame, squared, boundaries = prepared
    dim = frame.shape[1]
    covars = acoustic.covars.reshape(-1, dim)
    inverse = 1.0 / covars
    variance_term = squared @ (-.5 * inverse.T)
    normalization = -.5 * (np.log(2 * np.pi * covars)).sum(axis=1)
    weights = np.log(acoustic.weights.ravel())
    with np.errstate(divide="ignore"):
        self_log, next_log = np.log(stay), np.log(advance)
    result = None
    for means in acoustic.means:
        means = means.reshape(-1, dim)
        slopes = means * inverse
        offset = normalization - .5 * (means * slopes).sum(axis=1)
        values = frame @ slopes.T
        values += variance_term
        values += offset
        likelihood = forward(values, boundaries, offsets, self_log, next_log, weights)
        result = likelihood if result is None else np.maximum(result, likelihood)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite GMM–HMM score after parameter sharing.")
    return result


def pooled(values):
    width = values.shape[-1]
    data, lookup = np.unique(values.reshape(-1, width), axis=0, return_inverse=True)
    return {"values": data, "lookup": lookup.reshape(values.shape[:-1]).astype(np.int32)}


def pack(acoustic, states, model):
    """Store distinct parameter rows once. HMM states refer to rows by integer index."""
    return {"format": "r02-diag-gmm-pools-v1", "means": pooled(acoustic.means), "covars": pooled(acoustic.covars),
            "weights": pooled(acoustic.weights), "offsets": states.offsets, "stay": states.stay,
            "advance": states.advance, "scaler": model["common"].scaler,
            "normalization": model["common"].normalization, "word_ids": np.unique(states.words)}


def unpack(bundle):
    return Acoustic(*(bundle[name]["values"][bundle[name]["lookup"]] for name in ("means", "covars", "weights")))


def score_bundle(bundle, validation):
    if bundle["format"] != "r02-diag-gmm-pools-v1":
        raise ValueError("Unsupported R02 model format.")
    common = SimpleNamespace(scaler=bundle["scaler"], normalization=bundle["normalization"])
    features = prepare_validation({"common": common}, validation)
    return score(unpack(bundle), features, bundle["offsets"], bundle["stay"], bundle["advance"])


def independent_parameters(bundle):
    means, covars, weights = (bundle[name]["values"] for name in ("means", "covars", "weights"))
    # One free mixture weight for two components, one transition for each non-terminal state.
    mixtures = len(np.unique(weights.min(axis=1)))
    transitions = len(bundle["stay"]) - (len(bundle["offsets"]) - 1)
    return int(means.size + covars.size + mixtures + transitions)

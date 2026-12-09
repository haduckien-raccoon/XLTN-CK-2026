"""Train word-level DTW prototypes and score sequential MFCC observations."""

from dataclasses import dataclass
from itertools import combinations

from joblib import Parallel, delayed
from numba import njit, prange, set_num_threads
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from feature_analysis import dtw
from word_audio import WORD_IDS
from word_v4 import _pack

K_VALUES = (2, 3, 4)
NEIGHBOR_COUNTS = (3, 5, 7)
DBA_STEPS = 6
CLUSTER_STEPS = 5
SOFT_STEPS = 8
GAMMA = 1.0
DISTANCE_METHODS = ("A1", "A3", "A4", *(f"B{b}-K{k}" for b in range(1, 6) for k in K_VALUES))


@njit(nogil=True, cache=True)
def squared_cost(left, right):
    costs = np.empty((len(left), len(right)))
    for i in range(len(left)):
        for j in range(len(right)):
            value = 0.0
            for d in range(left.shape[1]):
                delta = left[i, d] - right[j, d]
                value += delta * delta
            costs[i, j] = value
    return costs


@njit(nogil=True, cache=True)
def hard_lattice(costs):
    n, m = costs.shape
    r = np.full((n + 1, m + 1), np.inf)
    r[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            r[i, j] = costs[i - 1, j - 1] + min(r[i - 1, j - 1], r[i - 1, j], r[i, j - 1])
    return r


@njit(nogil=True, cache=True)
def dba_update(center, sample):
    lattice = hard_lattice(squared_cost(center, sample))
    totals = np.zeros_like(center)
    weights = np.zeros(len(center))
    i, j = len(center), len(sample)
    weight = 1.0 / max(i, j)
    while i and j:
        totals[i - 1] += weight * sample[j - 1]
        weights[i - 1] += weight
        diagonal, up, left = lattice[i - 1, j - 1], lattice[i - 1, j], lattice[i, j - 1]
        if diagonal <= up and diagonal <= left:
            i -= 1
            j -= 1
        elif up <= left:
            i -= 1
        else:
            j -= 1
    return totals, weights


def dba(center, samples):
    for _ in range(DBA_STEPS):
        totals = np.zeros_like(center)
        weights = np.zeros(len(center))
        for sample in samples:
            contribution, membership = dba_update(center, sample)
            totals += contribution
            weights += membership
        updated = totals / weights[:, None]
        if np.allclose(updated, center, rtol=0, atol=1e-6):
            break
        center = updated
    return updated


@njit(nogil=True, cache=True)
def soft_lattice(costs, gamma):
    n, m = costs.shape
    r = np.full((n + 1, m + 1), np.inf)
    r[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a, b, c = r[i - 1, j - 1], r[i - 1, j], r[i, j - 1]
            minimum = min(a, b, c)
            softmin = minimum - gamma * np.log(
                np.exp((minimum - a) / gamma) + np.exp((minimum - b) / gamma)
                + np.exp((minimum - c) / gamma)
            )
            r[i, j] = costs[i - 1, j - 1] + softmin
    return r


@njit(nogil=True, cache=True)
def soft_value(left, right):
    return soft_lattice(squared_cost(left, right), GAMMA)[-1, -1]


@njit(nogil=True, cache=True)
def soft_gradient(left, right):
    """Derivative with respect to the first sequence via reverse-mode DTW."""
    costs = squared_cost(left, right)
    lattice = soft_lattice(costs, GAMMA)
    n, m = costs.shape
    adjoint = np.zeros_like(lattice)
    adjoint[n, m] = 1.0
    gradient = np.zeros_like(left)
    for i in range(n, 0, -1):
        for j in range(m, 0, -1):
            level = lattice[i, j] - costs[i - 1, j - 1]
            mass = adjoint[i, j]
            adjoint[i - 1, j - 1] += mass * np.exp((level - lattice[i - 1, j - 1]) / GAMMA)
            adjoint[i - 1, j] += mass * np.exp((level - lattice[i - 1, j]) / GAMMA)
            adjoint[i, j - 1] += mass * np.exp((level - lattice[i, j - 1]) / GAMMA)
            gradient[i - 1] += 2 * mass * (left[i - 1] - right[j - 1])
    return lattice[n, m], gradient


def soft_objective(values, shape, samples, sample_self):
    center = values.reshape(shape)
    center_self, gradient_self = soft_gradient(center, center)
    total, gradient = 0.0, np.zeros_like(center)
    for sample, self_cost in zip(samples, sample_self, strict=True):
        score, jacobian = soft_gradient(center, sample)
        length = max(len(center), len(sample))
        total += (score - .5 * (center_self + self_cost)) / length
        # Both arguments depend on the center in the self term. Their partials agree.
        gradient += (jacobian - gradient_self) / length
    return total, gradient.ravel()


def soft_center(center, samples):
    if len(samples) == 1 and samples[0].shape == center.shape:
        return samples[0].copy()
    self_cost = [soft_value(x, x) for x in samples]
    result = minimize(soft_objective, center.ravel(), args=(center.shape, samples, self_cost),
                      jac=True, method="L-BFGS-B", options={"maxiter": SOFT_STEPS, "ftol": 1e-6})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("Soft-DTW centroid optimization produced invalid values.")
    return result.x.reshape(center.shape)


@njit(nogil=True, cache=True)
def distances_to(left, right, metric, self_left=0.0, self_right=0.0):
    if metric == 0:
        return dtw(left, right)
    if metric == 1:
        return np.sqrt(hard_lattice(squared_cost(left, right))[-1, -1] / max(len(left), len(right)))
    value = (soft_value(left, right) - .5 * (self_left + self_right)) / max(len(left), len(right))
    return np.sqrt(max(0.0, value))


def distance_metric(name):
    if name.startswith("B5-"):
        return 2
    return 1 if name == "A4" or name.startswith("B4-") else 0


def sample_pairwise(samples):
    result = np.zeros((len(samples), len(samples)))
    for i, j in combinations(range(len(samples)), 2):
        result[i, j] = result[j, i] = distances_to(samples[i], samples[j], 0)
    return result


def medoid(distance, members):
    return members[distance[np.ix_(members, members)].sum(axis=1).argmin()]


def medoid_clusters(distance, k):
    candidates = np.array(list(combinations(range(len(distance)), k)))
    errors = distance[:, candidates].min(axis=2).sum(axis=0)
    centers = candidates[errors.argmin()]
    assignments = distance[:, centers].argmin(axis=1)
    assignments[centers] = np.arange(k)
    return list(zip(centers, (np.flatnonzero(assignments == i) for i in range(k)), strict=True))


def hierarchy_clusters(distance, k, strategy):
    tree = linkage(squareform(distance, checks=False), method=strategy)
    assignments = cut_tree(tree, n_clusters=[k]).ravel()
    clusters = [np.flatnonzero(assignments == i) for i in range(k)]
    return [(medoid(distance, members), members) for members in clusters]


def center_assignment(samples, centers, metric):
    sample_self = [soft_value(x, x) for x in samples] if metric == 2 else np.zeros(len(samples))
    center_self = [soft_value(x, x) for x in centers] if metric == 2 else np.zeros(len(centers))
    matrix = np.array([
        [distances_to(sample, center, metric, a, b) for center, b in zip(centers, center_self, strict=True)]
        for sample, a in zip(samples, sample_self, strict=True)
    ])
    labels = matrix.argmin(axis=1)
    counts = np.bincount(labels, minlength=len(centers))
    for missing in np.flatnonzero(counts == 0):
        # Re-seed an empty cluster with the worst-served sample of a non-singleton cluster.
        eligible = np.flatnonzero(counts[labels] > 1)
        position = eligible[matrix[eligible, labels[eligible]].argmax()]
        counts[labels[position]] -= 1
        counts[missing] += 1
        labels[position] = missing
    return labels


def barycenter_clusters(samples, initial, soft):
    metric = 2 if soft else 1
    update = soft_center if soft else dba
    centers = [samples[i] for i, _ in initial]
    previous = None
    for _ in range(CLUSTER_STEPS):
        assignment = center_assignment(samples, centers, metric)
        if previous is not None and np.array_equal(assignment, previous):
            break
        members = [np.flatnonzero(assignment == i) for i in range(len(centers))]
        centers = [update(center, [samples[i] for i in group])
                   for center, group in zip(centers, members, strict=True)]
        previous = assignment
    return list(zip(centers, members, strict=True))


@dataclass
class Prototype:
    sequence: np.ndarray
    member_files: tuple
    source_file: str


def fit_word(sequences, filenames):
    def proto(center, members, source=None):
        return Prototype(center, tuple(filenames[i] for i in members), "" if source is None else filenames[source])

    distances = sample_pairwise(sequences)
    all_indices = np.arange(len(sequences))
    single = medoid(distances, all_indices)
    methods = {
        "A1": [proto(seq, [i], i) for i, seq in enumerate(sequences)],
        "A3": [proto(sequences[single], all_indices, single)],
        "A4": [proto(dba(sequences[single], sequences), all_indices)],
    }
    for k in K_VALUES:
        initial = medoid_clusters(distances, k)
        for name, result in [("B1", initial), ("B2", hierarchy_clusters(distances, k, "average")),
                             ("B3", hierarchy_clusters(distances, k, "complete"))]:
            methods[f"{name}-K{k}"] = [proto(sequences[i], members, i) for i, members in result]
        for name, soft in (("B4", False), ("B5", True)):
            methods[f"{name}-K{k}"] = [proto(center, members)
                                      for center, members in barycenter_clusters(sequences, initial, soft)]
    return methods


def fit(train, jobs):
    indices = np.flatnonzero(train["copy_type"] == "orig")
    data = [train["features"][i] for i in indices]
    words = train["word_id"][indices]
    filenames = np.asarray(train["file"])[indices]
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(np.concatenate(data))
        standardized = tuple(scaler.transform(sequence) for sequence in data)
    word_parts = [np.flatnonzero(words == word) for word in WORD_IDS]
    warm_up(standardized[0])
    fitted = Parallel(n_jobs=jobs, prefer="threads")(
        delayed(fit_word)([standardized[i] for i in indices], filenames[indices]) for indices in word_parts
    )
    return {"scaler": scaler, "methods": {key: [row[key] for row in fitted] for key in DISTANCE_METHODS}}


def warm_up(sequence):
    dtw(sequence, sequence)
    dba_update(sequence, sequence)
    soft_gradient(sequence, sequence)
    distances_to(sequence, sequence, 2, 0.0, 0.0)


@njit(parallel=True, cache=True)
def score_packed(query, query_offsets, protos, proto_offsets, metric, query_self, proto_self):
    n, m = len(query_offsets) - 1, len(proto_offsets) - 1
    output = np.empty((n, m), dtype=np.float32)
    for pair in prange(n * m):
        i, j = pair // m, pair % m
        left = query[query_offsets[i]:query_offsets[i + 1]]
        right = protos[proto_offsets[j]:proto_offsets[j + 1]]
        output[i, j] = distances_to(left, right, metric, query_self[i], proto_self[j])
    return output


def score(model, features, jobs):
    queries = [model["scaler"].transform(sequence) for sequence in features]
    packed_query = _pack(queries)
    set_num_threads(jobs)
    distances, original_distances, original_labels = {}, None, None
    for metric in range(3):
        names = [name for name in model["methods"] if distance_metric(name) == metric]
        sequences, sequence_ids, batches = [], {}, {}
        for name in names:
            batches[name] = []
            for group in model["methods"][name]:
                row = []
                for prototype in group:
                    key = id(prototype.sequence)
                    if key not in sequence_ids:
                        sequence_ids[key] = len(sequences)
                        sequences.append(prototype.sequence)
                    row.append(sequence_ids[key])
                batches[name].append(row)
        packed = _pack(sequences)
        query_self = np.asarray([soft_value(x, x) for x in queries]) if metric == 2 else np.zeros(len(queries))
        proto_self = np.asarray([soft_value(x, x) for x in sequences]) if metric == 2 else np.zeros(len(sequences))
        all_distances = score_packed(packed_query.samples, packed_query.boundaries, packed.samples, packed.boundaries,
                                     metric, query_self, proto_self)
        for name, selected in batches.items():
            distances[name] = np.column_stack([all_distances[:, group].min(axis=1) for group in selected])
            if name == "A1":
                original_distances = all_distances[:, np.concatenate(selected)]
                original_labels = np.repeat(WORD_IDS, [len(group) for group in selected])
    indices = np.argsort(original_distances, axis=1, kind="stable")[:, :max(NEIGHBOR_COUNTS)]
    nearest = original_labels[indices]
    nearest_d = np.take_along_axis(original_distances, indices, axis=1)
    votes = {}
    for k in NEIGHBOR_COUNTS:
        count = nearest[:, :k, None] == np.asarray(WORD_IDS)
        vote_count = count.sum(axis=1)
        vote_distance = (count * nearest_d[:, :k, None]).sum(axis=1)
        votes[f"A2-K{k}"] = np.asarray(WORD_IDS)[np.lexsort((vote_distance, -vote_count), axis=1)[:, 0]]
    return distances, votes

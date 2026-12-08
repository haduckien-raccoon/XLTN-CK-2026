"""Train-only acoustic state representations, distances, and clustering."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import cdist, squareform
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from word_audio import WORD_IDS

BANKS = ("cluster0", "cluster1", "global")
FRACTIONS = (.90, .75, .50, .25)
DISTANCES = ("D1", "D2", "D3", "D4", "D5")


@dataclass
class States:
    words: np.ndarray
    ordinals: np.ndarray
    offsets: np.ndarray
    means: np.ndarray
    covars: np.ndarray
    weights: np.ndarray
    stay: np.ndarray
    advance: np.ndarray
    occupancy: np.ndarray


@dataclass(frozen=True)
class Clustering:
    method: str
    metric: str
    fraction: float = .75

    @property
    def name(self):
        return f"{self.method}-{self.metric}-{int(self.fraction * 100)}"


SCREEN = (
    *(Clustering("C2", metric) for metric in DISTANCES),
    Clustering("C1", "D1"), Clustering("C3", "D4"), Clustering("C3", "D3"),
    Clustering("C4", "D4"), Clustering("C5", "D4"),
    *(Clustering("C2", "D4", fraction) for fraction in FRACTIONS if fraction != .75),
)


def read_states(parameter_file, alignment_file, train, model_banks):
    names = ("means", "covars", "weights", "transmat", "startprob")
    with np.load(parameter_file, allow_pickle=False) as saved:
        banks = []
        for bank in BANKS:
            values = {name: [] for name in names}
            for word in WORD_IDS:
                hmm = model_banks[bank][word]
                for name in names:
                    part = saved[f"{bank}__word{word:02d}__{name}"]
                    if not np.array_equal(part, getattr(hmm, name + "_")):
                        raise ValueError(f"P06 parameters disagree with {bank} word {word}.")
                    values[name].append(part)
            banks.append(values)
    count = [len(x) for x in banks[-1]["means"]]
    offsets = np.r_[0, np.cumsum(count)]
    for bank in banks:
        for n, m, initial in zip(count, bank["transmat"], bank["startprob"], strict=True):
            if (not np.array_equal(initial, np.r_[1, np.zeros(n - 1)])
                    or not np.array_equal(m, np.triu(m) - np.triu(m, 2))
                    or not np.allclose(m.sum(axis=1), 1) or m[-1, -1] != 1):
                raise ValueError("State sharing requires the frozen left-to-right V12 topology.")
        for name in ("covars", "weights", "transmat"):
            if not all(np.array_equal(x, y) for x, y in zip(bank[name], banks[-1][name], strict=True)):
                raise ValueError(f"V12 MAP does not share the original {name}.")
    with np.load(alignment_file, allow_pickle=False) as aligned:
        for a, b in (("filenames", "file"), ("copy_type", "copy_type"), ("speaker", "speaker"), ("word_id", "word_id")):
            if not np.array_equal(aligned[a], train[b]):
                raise ValueError("Train posterior cache does not match the train partition.")
        if not np.array_equal(aligned["offsets"], train["features"].boundaries):
            raise ValueError("Train posterior offsets do not match MFCC frames.")
        posterior = aligned["posterior"]
        occupancy = np.zeros(offsets[-1])
        for i, word in enumerate(aligned["word_id"]):
            a, b = offsets[int(word) - 1:int(word) + 1]
            start, end = aligned["offsets"][i:i + 2]
            occupancy[a:b] += posterior[start:end, :b-a].sum(axis=0, dtype=float)
    trans = banks[-1]["transmat"]
    advance = np.concatenate([np.r_[x.diagonal(1), 0.0] for x in trans])
    return States(np.repeat(WORD_IDS, count), np.concatenate([np.arange(n) for n in count]), offsets,
                  np.stack([np.concatenate(bank["means"]) for bank in banks]),
                  np.concatenate(banks[-1]["covars"]), np.concatenate(banks[-1]["weights"]),
                  np.concatenate([x.diagonal() for x in trans]), advance, occupancy), posterior


def moments(states):
    weights, means, covars = states.weights, states.means[-1], states.covars
    mean = (weights[:, :, None] * means).sum(axis=1)
    var = (weights[:, :, None] * (covars + (means - mean[:, None])**2)).sum(axis=1)
    return mean, var


def squared_wasserstein(x, x_std, y, y_std):
    return cdist(x, y, "sqeuclidean") + cdist(x_std, y_std, "sqeuclidean")


def gaussian_ot(states):
    # Exact two-by-two transportation: the cost is affine in the first mass.
    mu, sd, weight = states.means[-1], np.sqrt(states.covars), states.weights[:, 0]
    a = squared_wasserstein(mu[:, 0], sd[:, 0], mu[:, 0], sd[:, 0])
    b = squared_wasserstein(mu[:, 0], sd[:, 0], mu[:, 1], sd[:, 1])
    c = b.T
    d = squared_wasserstein(mu[:, 1], sd[:, 1], mu[:, 1], sd[:, 1])
    left, right = weight[:, None], weight[None, :]
    coupling = np.where(a - b - c + d < 0, np.minimum(left, right), np.maximum(0, left + right - 1))
    value = coupling * a + (left - coupling) * b + (right - coupling) * c + (1 - left - right + coupling) * d
    return np.sqrt(np.maximum(0, value))


def state_distances(states):
    mean, var = moments(states)
    left, right = var[:, None], var[None, :]
    delta = mean[:, None] - mean[None, :]
    kl = .25 * (left / right + right / left - 2 + delta**2 * (1 / left + 1 / right)).mean(axis=2)
    w2 = np.sqrt(squared_wasserstein(mean, np.sqrt(var), mean, np.sqrt(var)))
    result = {"D1": cdist(mean, mean), "D2": cdist(mean, mean, "cosine"),
              "D3": np.maximum(0, kl), "D4": w2, "D5": gaussian_ot(states)}
    for value in result.values():
        np.fill_diagonal(value, 0)
        if not np.isfinite(value).all() or not np.allclose(value, value.T):
            raise ValueError("State distance is not finite and symmetric.")
    return result


def memberships(states, distances, spec):
    distance = distances[spec.metric]
    n = len(states.words)
    k = round(n * spec.fraction)
    if spec.method == "C1":
        with threadpool_limits(limits=1):
            label = KMeans(n_clusters=k, random_state=42, n_init=1, max_iter=25).fit_predict(moments(states)[0])
    elif spec.method == "C4":
        label = HDBSCAN(min_cluster_size=3, min_samples=2, metric="precomputed").fit_predict(distance.copy())
        noise = np.flatnonzero(label < 0)
        label[noise] = label.max() + 1 + np.arange(len(noise))
    else:
        kind = "complete" if spec.method == "C3" else "average"
        tree = linkage(squareform(distance, checks=False), method=kind)
        label = cut_tree(tree, n_clusters=[k]).ravel()

    labels, indices = np.unique(label, return_inverse=True)
    matrix = np.eye(len(labels))[indices]
    if spec.method != "C5":
        return matrix
    # Fuzzy memberships over the two closest medoid anchors, with a train-derived temperature.
    anchors = []
    for c in range(len(labels)):
        members = np.flatnonzero(indices == c)
        anchors.append(members[distance[np.ix_(members, members)].sum(axis=1).argmin()])
    transit = distance[:, anchors]
    nearby = np.argsort(transit, axis=1, kind="stable")[:, :2]
    cost = np.take_along_axis(transit, nearby, axis=1)
    temperature = max(float(np.median(cost[:, 1] - cost[:, 0])), 1e-9)
    mass = np.exp(-(cost - cost[:, :1]) / temperature)
    matrix.fill(0)
    matrix[np.arange(n)[:, None], nearby] = mass / mass.sum(axis=1, keepdims=True)
    return matrix


def clustering_summary(states, distances, matrix):
    hard = matrix.argmax(axis=1)
    groups, counts = np.unique(hard, return_counts=True)
    off_word = (states.words[:, None] != states.words) & (hard[:, None] == hard)
    pairs = np.triu(off_word, 1)
    return {"states": len(hard), "groups": len(groups), "effective_ratio": len(groups) / len(hard),
            "singletons": int((counts == 1).sum()), "cross_word_pairs": int(pairs.sum()),
            "mean_w2_cross_word": float(distances["D4"][pairs].mean()) if pairs.any() else None,
            "weights_per_state": float((matrix > 0).sum(axis=1).mean())}


def stability(assignments):
    result = []
    for (fold_a, first), (fold_b, second) in combinations(assignments.items(), 2):
        keys = sorted(first.keys() & second.keys())
        a, b = np.asarray([first[k] for k in keys]), np.asarray([second[k] for k in keys])
        triangle = np.triu_indices(len(keys), 1)
        p, q = (a[:, None] == a)[triangle], (b[:, None] == b)[triangle]
        overlap, union = (p & q).sum(), (p | q).sum()
        result.append({"fold_a": fold_a, "fold_b": fold_b, "states_in_common": len(keys),
                       "adjusted_rand": float(adjusted_rand_score(a, b)),
                       "coassignment_jaccard": float(overlap / union) if union else None})
    return result


def confusion_edges(scores):
    predicted = scores["scores"].argmax(axis=1) + 1
    matrix = np.zeros((len(WORD_IDS) + 1, len(WORD_IDS) + 1), dtype=int)
    np.add.at(matrix, (scores["truth"], predicted), 1)
    np.fill_diagonal(matrix, 0)
    return matrix + matrix.T >= 2


def confusion_memberships(states, matrix, graph, strategy):
    labels = matrix.argmax(axis=1)
    groups = []
    assigned = np.zeros(len(labels), dtype=bool)
    for c in np.unique(labels):
        members = np.flatnonzero(labels == c)
        if strategy == "constrained":
            allowed = []
            for i in members:
                group = next((g for g in allowed if not graph[states.words[i], states.words[g]].any()), None)
                if group is None:
                    allowed.append([i])
                else:
                    group.append(i)
            groups.extend(allowed)
            assigned[members] = True
        else:
            w = states.words[members]
            active = members[graph[w[:, None], w].any(axis=1)]
            if len(active) > 1:
                groups.append(active)
                assigned[active] = True
    groups.extend([[i] for i in np.flatnonzero(~assigned)])
    value = np.zeros((len(labels), len(groups)))
    for j, group in enumerate(groups):
        value[group, j] = 1
    return value

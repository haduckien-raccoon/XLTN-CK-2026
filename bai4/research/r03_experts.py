"""Confusion groups and small supervised candidate classifiers for R03."""

from dataclasses import dataclass
import warnings

import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

GRAPHS = ("G1", "G2", "G3", "G4", "G5")
EXPERTS = ("E1", "E2", "E3", "E4", "E5", "E6")
N_WORDS = 52
SEED = 42


@dataclass(frozen=True)
class Group:
    words: tuple


@dataclass
class Expert:
    group: Group
    scaler: StandardScaler
    estimator: object
    evidence_scale: float


def build_graph(training):
    import networkx as nx

    predicted = training["scores"].argmax(axis=1)
    truth = training["truth"] - 1
    count = np.zeros((N_WORDS, N_WORDS), dtype=int)
    np.add.at(count, (truth, predicted), 1)
    supports = count.sum(axis=1)
    errors = count.copy()
    np.fill_diagonal(errors, 0)
    w = (errors + errors.T) / np.maximum(1, supports[:, None] + supports)
    graph = nx.Graph()
    for i, j in zip(*np.nonzero(np.triu(w, 1)), strict=True):
        graph.add_edge(int(i), int(j), weight=float(w[i, j]), count=int(errors[i,j] + errors[j,i]))
    return graph, count, w


def communities(graph, mode):
    import networkx as nx

    if not graph:
        return []
    if mode == "G1":
        groups = list(graph.edges())
    elif mode == "G2":
        groups = list(nx.connected_components(graph))
    elif mode == "G3":
        groups = nx.algorithms.community.louvain_communities(graph, weight="weight", seed=SEED)
    elif mode == "G4":
        import igraph as ig
        import leidenalg

        nodes = sorted(graph)
        index = {node: i for i, node in enumerate(nodes)}
        weighted = list(graph.edges(data="weight"))
        direct = ig.Graph(n=len(nodes), edges=[(index[i], index[j]) for i, j, _ in weighted], directed=False)
        found = leidenalg.find_partition(direct, leidenalg.ModularityVertexPartition,
                                         weights=[w for _, _, w in weighted], seed=SEED)
        groups = [[nodes[i] for i in ids] for ids in found]
    else:
        groups = []
        for component in nx.connected_components(graph):
            nodes = sorted(component)
            if len(nodes) < 5:
                groups.append(nodes)
                continue
            weights = nx.to_numpy_array(graph, nodelist=nodes, weight="weight")
            k = max(2, round(np.sqrt(len(nodes))))
            labels = SpectralClustering(n_clusters=k, affinity="precomputed", assign_labels="cluster_qr",
                                        random_state=SEED).fit_predict(weights)
            groups.extend([[node for node, label in zip(nodes, labels, strict=True) if label == i] for i in range(k)])
    return [Group(item) for item in sorted({tuple(sorted(group)) for group in groups if len(group) > 1})]


def classifier(kind):
    if kind == "E1":
        return LogisticRegression(C=.20, max_iter=300, random_state=SEED)
    if kind == "E2":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if kind == "E3":
        return LinearSVC(C=.10, dual="auto", max_iter=3500, random_state=SEED)
    if kind == "E4":
        return SVC(C=1.0, kernel="rbf", gamma="scale", random_state=SEED)
    if kind == "E5":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=28, num_leaves=5, max_depth=2, min_child_samples=6,
                              learning_rate=.10, reg_lambda=2.0, random_state=SEED, verbosity=-1, n_jobs=1)
    return MLPClassifier(hidden_layer_sizes=(8,), solver="lbfgs", alpha=1.0, max_iter=250,
                         random_state=SEED)


def fit_context(train, enabled):
    if "F6" not in enabled:
        return None
    scaler = StandardScaler().fit(train["F6"])
    data = scaler.transform(train["F6"])
    prototypes = np.stack([data[train["truth"] == k+1].mean(axis=0) for k in range(N_WORDS)])
    return scaler, prototypes


def encode(data, context, enabled, group, samples, words):
    values = [data[name][samples, words] for name in enabled if name != "F6"]
    if context is not None:
        scaler, prototypes = context
        raw = scaler.transform(data["F6"][samples])
        delta = raw - prototypes[words]
        values.extend((delta, np.abs(delta)))
    # One-hot encodes the class being scored without consulting the target label.
    values.append(np.asarray(words)[:,None] == np.asarray(group.words))
    return np.concatenate(values, axis=1)


def raw_score(model, x):
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    if hasattr(model, "booster_"):
        return model.booster_.predict(x, raw_score=True, num_threads=1)
    chance = np.clip(model.predict_proba(x)[:, 1], 1e-7, 1-1e-7)
    return np.log(chance / (1 - chance))


def training_pairs(train, group):
    words = np.asarray(group.words)
    truth = train["truth"] - 1
    samples = np.flatnonzero(np.isin(truth, words))
    # Up to two hard competing labels per WAV, with one positive row per negative row.
    competitor = train["scores"][samples][:, words].copy()
    competitor[truth[samples,None] == words] = -np.inf
    rival = words[np.argsort(-competitor, axis=1, kind="stable")[:, :min(2,len(words)-1)]]
    files = np.repeat(samples, rival.shape[1])
    return files, truth[files], rival.ravel()


def fit(train, groups, kind, enabled):
    context = fit_context(train, enabled)
    family = []
    for group in groups:
        files, positives, negatives = training_pairs(train, group)
        p = encode(train, context, enabled, group, files, positives)
        n = encode(train, context, enabled, group, files, negatives)
        x = np.concatenate((p, n))
        y = np.repeat((1, 0), len(p))
        scaler = StandardScaler().fit(x)
        data = scaler.transform(x)
        model = classifier(kind)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            model.fit(data, y)
        scores = raw_score(model, data)
        scale = max(float(np.median(np.abs(scores[:len(p)]-scores[len(p):]))), .1)
        pieces = Expert(group, scaler, model, scale)
        family.append(pieces)
    return {"experts": family, "context": context, "features": tuple(enabled), "estimator": kind}


def evidence(model, query, candidates):
    """Compare only Top-K candidates in a local group that contains the V12 Top-1."""
    output = np.full(candidates.shape, np.nan)
    for expert in model["experts"]:
        allowed = np.isin(candidates, expert.group.words)
        use = allowed[:,0] & (allowed.sum(axis=1) > 1)
        rows, cols = np.nonzero(allowed & use[:,None])
        if not len(rows):
            continue
        batch = encode(query, model["context"], model["features"], expert.group, rows, candidates[rows,cols])
        values = raw_score(expert.estimator, expert.scaler.transform(batch))
        pivot = np.zeros(len(candidates))
        pivot[rows[cols==0]] = values[cols==0]
        alternative = cols != 0
        r, c = rows[alternative], cols[alternative]
        delta = (values[alternative] - pivot[r]) / expert.evidence_scale
        output[r,c] = np.fmax(output[r,c], delta)
    return output


def reference(data, top=5):
    order = np.argsort(-data["scores"], axis=1, kind="stable")[:, :top]
    points = np.take_along_axis(data["scores"], order, axis=1) / data["frames"][:,None]
    diff = points - points[:, :1]
    return order, diff, -diff[:,1]

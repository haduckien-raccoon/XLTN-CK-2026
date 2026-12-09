"""Describe original MFCCs without feeding held-out data into the recognizer."""

from joblib import load
import matplotlib.pyplot as plt
from numba import njit, prange
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import fingerprint, versions, write_csv, write_json, write_npz
from word_audio import N_MFCC, WORD_IDS
from word_lexicon import LEX_TXT


def originals(paths):
    samples = {}
    for path in paths:
        part = load(path)["validation"]
        for i, filename in enumerate(part["file"]):
            if filename in samples or part["copy_type"][i] != "orig":
                raise ValueError("EDA requires each original WAV exactly once.")
            samples[filename] = (part["speaker"][i], int(part["word_id"][i]), part["features"][i].copy())
    ordered = sorted(samples.items())
    files = np.asarray([key for key, _ in ordered])
    speaker, words, mfcc = zip(*(value for _, value in ordered), strict=True)
    return files, np.asarray(speaker), np.asarray(words), mfcc


def compare_distances(distances, words, speakers, metric):
    row, col = np.triu_indices(len(words), 1)
    same_word = words[row] == words[col]
    same_speaker = speakers[row] == speakers[col]
    groups = [
        ("same_word_different_speaker", same_word & ~same_speaker),
        ("different_word_same_speaker", ~same_word & same_speaker),
        ("different_word_different_speaker", ~same_word & ~same_speaker),
    ]
    vals = distances[row, col]
    return [{"distance": metric, "pair_group": name, "pairs": int(mask.sum()),
             "mean": float(vals[mask].mean()), "median": float(np.median(vals[mask])),
             "p10": float(np.percentile(vals[mask], 10)), "p90": float(np.percentile(vals[mask], 90))}
            for name, mask in groups if mask.any()]


@njit(fastmath={"reassoc", "contract"}, cache=True)
def dtw(left, right):
    previous = np.full(len(right) + 1, np.inf)
    previous[0] = 0
    current = np.empty_like(previous)
    for i in range(len(left)):
        current[0] = np.inf
        for j in range(len(right)):
            squared = 0.0
            for d in range(left.shape[1]):
                squared += (left[i, d] - right[j, d]) ** 2
            current[j + 1] = np.sqrt(squared) + min(previous[j], previous[j + 1], current[j])
        previous, current = current, previous
    return previous[-1] / max(len(left), len(right))


@njit(parallel=True, cache=True)
def dtw_matrix(frames, offsets):
    n = len(offsets) - 1
    result = np.zeros((n, n), dtype=np.float32)
    # Linear pair indices distribute short and long rows across workers.
    for pair in prange(n * (n - 1) // 2):
        j = int((1 + np.sqrt(1 + 8 * pair)) / 2)
        i = pair - j * (j - 1) // 2
        val = dtw(frames[offsets[i]:offsets[i + 1]], frames[offsets[j]:offsets[j + 1]])
        result[i, j] = val
        result[j, i] = val
    return result


def acoustic_groups(words):
    lexicon = {int(parts[0]): parts[1:] for parts in (line.split("|") for line in LEX_TXT.strip().splitlines())}
    return {name: np.asarray([lexicon[int(word)][column] for word in words])
            for name, column in (("onset", 0), ("nucleus", 2), ("tone", 4))}


def cluster_metrics(matrix, words, speakers, kind):
    nearest = matrix.copy()
    nearest[speakers[:, None] == speakers[None, :]] = np.inf
    nn = nearest.argmin(axis=1)
    eligible = np.isfinite(nearest[np.arange(len(nn)), nn])
    seed = {"representation": kind,
            "same_word_nearest_other_speaker": float((words[nn[eligible]] == words[eligible]).mean())}
    return seed | {f"silhouette_{name}": float(silhouette_score(matrix, values, metric="precomputed"))
                   for name, values in {"word": words, "speaker": speakers, **acoustic_groups(words)}.items()
                   if 1 < len(set(values)) < len(values)}


def plot_embeddings(output, pca, umap, words, speakers):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    colors = plt.get_cmap("turbo")
    for row, (name, coordinates) in enumerate((("PCA", pca), ("UMAP", umap))):
        for col, (category, ids) in enumerate((("word ID", words), ("speaker", speakers))):
            labels, color = np.unique(ids, return_inverse=True)
            ax = axes[row, col]
            scatter = ax.scatter(*coordinates.T, c=color, cmap=colors, s=10, alpha=.75)
            ax.set(title=f"{name} by {category}", xlabel=f"{name} 1", ylabel=f"{name} 2")
            ticks = np.linspace(0, len(labels) - 1, min(len(labels), 10), dtype=int)
            bar = fig.colorbar(scatter, ax=ax, ticks=ticks)
            bar.ax.set_yticklabels(labels[ticks])
    fig.savefig(output / "pca_umap.png", dpi=160)
    plt.close(fig)


def analyze(paths, cache, protocol, dtw_per_word):
    count = dtw_per_word or protocol["eda"]["dtw_per_word"]
    settings = {"dtw_per_word": count, "seed": protocol["random_seed"],
                "umap_neighbors": protocol["eda"]["umap_neighbors"],
                "libraries": versions(("umap-learn", "pynndescent", "numba", "scikit-learn"))}
    output = cache / "eda" / f"dtw{count}-{fingerprint(settings)[:12]}"
    files, speaker, words, mfcc = originals(paths)
    frames = np.concatenate(mfcc)
    distribution = []
    for d in range(N_MFCC):
        name = ("static", "delta", "delta2")[d // 13] + f"_c{d % 13}"
        q05, q50, q95 = np.percentile(frames[:, d], [5, 50, 95])
        distribution.append({"coefficient": name, "mean": float(frames[:, d].mean()),
                             "std": float(frames[:, d].std()), "p05": float(q05),
                             "median": float(q50), "p95": float(q95)})
    write_csv(output / "mfcc_distribution.csv", distribution)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), layout="constrained")
    for i, title in enumerate(("Static MFCC", "Delta", "Delta-delta")):
        ax = axes[i]
        rows = distribution[i * 13:(i + 1) * 13]
        x = np.arange(13)
        ax.fill_between(x, [r["p05"] for r in rows], [r["p95"] for r in rows], alpha=.25, color="#24769a")
        ax.plot(x, [r["median"] for r in rows], "o-", color="#24769a")
        ax.set(title=title, xticks=x, xlabel="Coefficient", ylabel="Value")
    fig.savefig(output / "mfcc_distribution.png", dpi=150)
    plt.close(fig)
    vectors = StandardScaler().fit_transform(np.stack([np.r_[x.mean(axis=0), x.std(axis=0)] for x in mfcc]))
    with threadpool_limits(limits=1):
        pca = PCA(n_components=2, svd_solver="full").fit(vectors)
        pca_points = pca.transform(vectors)
        from umap import UMAP

        umap_points = UMAP(n_components=2, n_neighbors=settings["umap_neighbors"],
                           random_state=settings["seed"], n_jobs=1).fit_transform(vectors)
    write_npz(output / "embeddings.npz", filenames=files, speaker=speaker, word_id=words,
              standardized_mean_std=vectors, pca=pca_points, umap=umap_points)
    plot_embeddings(output, pca_points, umap_points, words, speaker)
    euclidean = squareform(pdist(vectors))
    pairs = compare_distances(euclidean, words, speaker, "euclidean_mfcc_mean_std")
    clusters = [cluster_metrics(euclidean, words, speaker, "euclidean_mfcc_mean_std")]

    rng = np.random.default_rng(settings["seed"])
    indices = np.sort(np.concatenate([rng.choice(np.flatnonzero(words == word), count, replace=False)
                                      for word in WORD_IDS]))
    dtw_path = output / "dtw.npz"
    if dtw_path.exists():
        with np.load(dtw_path, allow_pickle=False) as saved:
            if not np.array_equal(files[indices], saved["filenames"]):
                raise ValueError("Existing DTW cache has the wrong WAV inventory.")
            matrix = saved["distance"]
    else:
        frame_scaler = StandardScaler().fit(frames)
        selected = [frame_scaler.transform(mfcc[i]) for i in indices]
        offsets = np.r_[0, np.cumsum([len(seq) for seq in selected])]
        print(f"features · DTW on {len(indices)} WAVs", flush=True)
        matrix = dtw_matrix(np.concatenate(selected), offsets)
        write_npz(dtw_path, filenames=files[indices], speaker=speaker[indices], word_id=words[indices], distance=matrix)
    if not (matrix.shape == (len(indices), len(indices)) and np.isfinite(matrix).all()
            and np.array_equal(matrix, matrix.T) and (np.diag(matrix) == 0).all()):
        raise ValueError("DTW matrix is not symmetric, finite and zero-diagonal.")
    pairs.extend(compare_distances(matrix, words[indices], speaker[indices], "dtw"))
    clusters.append(cluster_metrics(matrix, words[indices], speaker[indices], "dtw"))
    write_csv(output / "pair_distances.csv", pairs)
    write_csv(output / "clustering.csv", clusters)
    write_json(output / "summary.json", {"settings": settings, "utterances": len(words), "mfcc_frames": len(frames),
                                         "dtw_utterances": len(indices), "pca_explained_variance": (
                                             pca.explained_variance_ratio_.tolist()),
                                         "positions": "utterance MFCC39 mean and std, EDA only",
                                         "dtw": "Euclidean frame cost, global MFCC scaling for EDA, normalized by max length",
                                         "speaker_labels_are_recorded_folder_ids": True,
                                         "pair_statistics": pairs, "clustering": clusters})
    print(f"features · wrote {output}", flush=True)

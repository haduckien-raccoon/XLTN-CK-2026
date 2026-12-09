"""Khởi tạo HMM, dữ liệu train và cache theo split của kế hoạch SI v2."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from si_augment import augmented
from si_common import BASELINE, EM, HIGH, LOW, OUTER, OUTPUT_DIR as V1_OUTPUT, SEED, WORD_IDS
from si_common import balanced_groups, digest, write_bundle
from si_cv import _branches, description
from si_frontend import apply_cmn, raw_frontend
from si_hmm import FastGMMHMM
from word_hmm import WordRecognizer
from word_v10 import state_counts
from word_v4 import _pack

OUTPUT_DIR = V1_OUTPUT.parent / "si_v14_v2"
SEED_TRIALS = ((42, 0.15), (43, 0.20), (44, 0.25))


@dataclass(frozen=True)
class Expert:
    config: object = BASELINE
    rule: str = "R3"
    init: str = "split"
    seed: int | None = None
    offset: float = 0.2
    bag: int | None = None
    pad_ms: int = 0
    stay: float = 0.9
    refine: bool = False
    train_alphas: tuple = ()
    inference: str = "identity"

    def fit_spec(self):
        from dataclasses import replace

        return replace(self, inference="identity")


@dataclass(frozen=True)
class Fold:
    fit: tuple
    heldout: tuple
    seed_id: int

    @property
    def train_indices(self):
        return np.asarray(self.fit, dtype=int)

    @property
    def val_indices(self):
        return np.asarray(self.heldout, dtype=int)


def split(data, speakers, heldout, seed_id):
    return Fold(tuple(map(int, data.indices(set(speakers) - set(heldout)))),
                tuple(map(int, data.indices(heldout))), seed_id)


def nested_splits(data):
    all_speakers = set(HIGH + LOW)
    for i, group in enumerate(OUTER, 1):
        training = all_speakers - set(group)
        inner = [split(data, training, val, 1000 + 10 * i + j)
                 for j, val in enumerate(balanced_groups(training), 1)]
        yield group, split(data, all_speakers, group, 100 + i), inner


def expert_name(e):
    parts = [description(e.config), f"{e.rule} {e.init}"]
    if e.seed is not None:
        parts.append(f"seed {e.seed}, split ±{e.offset:g}σ")
    if e.bag is not None:
        parts.append(f"túi {e.bag + 1}")
    if e.pad_ms:
        parts.append(f"pad {e.pad_ms} ms, a_sil={e.stay:g}" + (", EM 10" if e.refine else ""))
    if e.train_alphas:
        parts.append(f"VTLP {e.train_alphas}, test {e.inference}")
    return " · ".join(parts)


def cache_path(directory, data, family, *keys):
    return directory / "cache" / family / f"{digest([data.signature, *keys])}.joblib"


@lru_cache(maxsize=None)
def module_hash(name):
    return sha256((Path(__file__).parent / name).read_bytes()).hexdigest()


def bag_indices(data, indices, bag):
    if bag is None:
        return indices, indices
    groups = set(data.speakers[indices])
    rng = np.random.default_rng(SEED + bag)
    # Inner chỉ có 6 người mỗi dải F0. Bootstrap có hoàn lại để tạo các túi
    # khác nhau. Khi fit có từ 8 người mỗi dải, lấy tập con 6 người phân biệt.
    samples = []
    for band in (HIGH, LOW):
        available = sorted(groups & set(band))
        if not available:
            raise ValueError("Túi yêu cầu người nói train từ cả hai dải F0.")
        samples.extend(rng.choice(available, size=6, replace=len(available) <= 6))
    unique = indices[np.isin(data.speakers[indices], samples)]
    drawn = np.concatenate([indices[data.speakers[indices] == speaker] for speaker in samples])
    return unique, drawn


def initialize_word(sequences, states, expert):
    """Khởi tạo R3/R5/R2 theo V10, giữ sàn phương sai và topology."""
    seed = SEED if expert.seed is None else expert.seed
    model = FastGMMHMM(
        n_components=states, n_mix=2, covariance_type="diag", transmat_prior=1.1,
        weights_prior=1.1, means_weight=0.01, covars_prior=0.0, covars_weight=0.1,
        n_iter=EM.max_iterations, tol=0.1, random_state=seed,
        init_params="", params="tmcw", implementation="log",
    )
    model.variance_floor = EM.variance_floor
    model.startprob_ = np.eye(1, states).ravel()
    model.transmat_ = np.diag(np.full(states, 0.8)) + np.diag(np.full(states - 1, 0.2), 1)
    model.transmat_[-1, -1] = 1.0
    segments = [np.array_split(sequence, states) for sequence in sequences]
    centers, variances = [], []
    for parts in zip(*segments, strict=True):
        frames = np.concatenate(parts)
        if expert.init == "kmeans":
            centers.append(KMeans(2, n_init=3, random_state=seed).fit(frames).cluster_centers_)
        else:
            offsets = np.array([[-1.0], [1.0]])
            centers.append(frames.mean(axis=0) + offsets * expert.offset * frames.std(axis=0))
        variances.append(np.tile(np.maximum(frames.var(axis=0), EM.variance_floor), (2, 1)))
    model.means_, model.covars_ = np.stack(centers), np.stack(variances)
    model.weights_ = np.full((states, 2), 0.5)
    return model


def fit_word_models(features, words, layout, expert):
    if expert.seed is not None:
        order = np.random.default_rng(expert.seed).permutation(len(words))
        features, words = [features[i] for i in order], words[order]
    scaler = StandardScaler().fit(np.concatenate(features))
    models = {}
    for word in WORD_IDS:
        sequences = [scaler.transform(features[i]) for i in np.flatnonzero(words == word)]
        model = initialize_word(sequences, layout[word]["n_states"], expert)
        model.fit(np.concatenate(sequences), [len(x) for x in sequences])
        if not np.isfinite(model.monitor_.history).all() or not np.isfinite(model.covars_).all():
            raise FloatingPointError(f"EM không hữu hạn tại VC{word:03d}.")
        models[word] = model
    return WordRecognizer(scaler, models)


def augmented_data(data, fold, expert):
    unique, drawn = bag_indices(data, fold.train_indices, expert.bag)
    samples = augmented(data, unique, expert.config.frontend, expert.config.augment, fold.seed_id)
    pool_speakers = set(data.speakers[unique])
    if set(samples.noise_donors) - pool_speakers:
        raise RuntimeError("Nguồn nhiễu nằm ngoài tập người nói được fit.")
    copies = np.asarray([np.count_nonzero(drawn == i) for i in unique])
    repeat = dict(zip(unique, copies, strict=True))
    order = np.repeat(np.arange(len(samples.indices)), [repeat[i] for i in samples.indices])
    return unique, drawn, samples, order


def core_model(data, directory, fold, expert):
    """Fit bank từ vựng trên lõi VAD. F1a dùng nguyên bank này."""
    from dataclasses import replace

    core = replace(expert, pad_ms=0, stay=0.9, refine=False, inference="identity")
    if core == Expert(config=core.config):
        branch, _ = _branches(data, fold.train_indices, fold.seed_id, core.config, [core.config], 1)
        return {"recognizer": branch["banks"][0][0], "layout": branch["layout"],
                "noise_donors": branch["noise_donors"], "train_speakers": "".join(sorted(set(data.speakers[fold.train_indices]))),
                "bag_draws": None, "copies": branch["copies"]}
    warp_code = module_hash("acoustic.py") if core.train_alphas else None
    path = cache_path(directory, data, "core", module_hash("training.py"), warp_code,
                      fold.fit, fold.seed_id, asdict(core))
    if path.is_file():
        return joblib.load(path)

    unique, drawn, samples, order = augmented_data(data, fold, core)
    raw = [samples.features[i] for i in order]
    word_ids = data.truth[samples.indices[order]]
    if core.train_alphas:
        from si_v2.acoustic import warped_originals

        more, labels = warped_originals(data, drawn, core)
        raw.extend(more)
        word_ids = np.r_[word_ids, labels]
    front = core.config.frontend
    features = [apply_cmn(seq, front) for seq in raw]
    layout = state_counts({"features": _pack(raw), "word_id": word_ids}, expert.rule)
    model = fit_word_models(features, word_ids, layout, core)
    result = {"recognizer": model, "layout": layout, "noise_donors": sorted(set(samples.noise_donors)),
              "train_speakers": "".join(sorted(set(data.speakers[unique]))),
              "bag_draws": None if core.bag is None else "".join(data.speakers[drawn[::len(WORD_IDS)]]),
              "copies": len(raw)}
    write_bundle(path, result)
    return result


def seed_experts():
    return tuple(Expert(seed=seed, offset=offset) for seed, offset in SEED_TRIALS)

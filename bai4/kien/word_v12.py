"""V12 · Phân cụm người nói và MAP cho GMM–HMM Bài 4."""

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from joblib import Parallel, delayed, dump, load, parallel_config
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from word_audio import (
    BAI4_DIR, OUTPUT_DIR, SPEAKERS, TRAIN_DIR, WORD_IDS, FeatureConfig, extract_features,
    find_text_labels, training_records, wav_paths,
)
from word_evaluation import export_evaluation, write_csv
from word_feature_cache import VALIDATION_SPEAKERS, prepare_cache
from word_hmm import SEED, HMMConfig, WordRecognizer, fit_hmm, fit_recognizer
from word_test import evaluate
from word_v4 import refit_v4
from word_v5 import _read_v4, load_v4_recipe
from word_v10 import FORMULAS, Trial, _corpus, _metrics, _qualifies, state_counts
from word_v11 import Moments, Norm, PITCH_HZ, _normalize_folders, _normalize_train, _voice_groups

DECISIONS = ("D1", "D2", "D3")
KS = (2, 3)
TAUS = (5, 10, 20, 50)
STEPS = (1, 2)
GLOBAL = -1
SCORE_BATCH = 104


@dataclass(frozen=True)
class MapConfig:
    k: int
    tau: int
    n_iter: int

    @property
    def name(self):
        return f"k{self.k}-tau{self.tau}-iter{self.n_iter}"


MAP_GRID = tuple(MapConfig(*args) for args in product(KS, TAUS, STEPS))
PILOT = tuple(spec for spec in MAP_GRID if spec.k == 2 and spec.n_iter == 1)


def _atomic_file(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as handle:
        staged = Path(handle.name)
    try:
        writer(staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _save(path, value):
    _atomic_file(path, lambda staged: dump(value, staged, compress=3))


def _write_json(path, value):
    _atomic_file(path, lambda staged: staged.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    ))


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _groups(keys):
    indices = defaultdict(list)
    for i, key in enumerate(keys):
        indices[key].append(i)
    return indices


def _speaker_vectors(sequences, speakers):
    """Trung bình C1–C12 theo khung trên WAV gốc, trong thứ tự nhóm đầu vào."""
    return {
        key: np.concatenate([sequences[i][:, 1:13] for i in indices]).mean(axis=0)
        for key, indices in _groups(speakers).items()
    }


def _raw(part):
    return [part["features"][i] for i in range(len(part["word_id"]))]


def fit_clusters(train, k):
    original = np.flatnonzero(train["copy_type"] == "orig")
    vectors = _speaker_vectors([train["features"][i] for i in original], train["speaker"][original])
    samples = np.stack(list(vectors.values()))
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(samples)
        standardized = scaler.transform(samples)
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(standardized)
    if len(np.unique(model.labels_)) != k:
        raise ValueError(f"Chỉ tìm được {len(np.unique(model.labels_))} cụm ở K={k}.")
    centers = model.cluster_centers_
    # Giữ ID tái lập trong một fold, bảng báo cáo vẫn giữ fold vì cụm được fit riêng.
    order = np.lexsort(centers.T[::-1])
    return {"scaler": scaler, "centers": centers[order]}


def nearest_clusters(raw, groups, clusters):
    vectors = _speaker_vectors(raw, groups)
    x = clusters["scaler"].transform(np.stack(list(vectors.values())))
    squared = ((x[:, None, :] - clusters["centers"][None, :, :]) ** 2).sum(axis=2)
    assignments = dict(zip(vectors, squared.argmin(axis=1).tolist(), strict=True))
    return np.array([assignments[key] for key in groups])


def _train_clusters(part, clusters):
    original = np.flatnonzero(part["copy_type"] == "orig")
    speakers = part["speaker"][original]
    raw = [part["features"][i] for i in original]
    nearest = nearest_clusters(raw, speakers, clusters)
    by_speaker = dict(zip(speakers, nearest, strict=True))
    return np.array([by_speaker[speaker] for speaker in part["speaker"]])


def adapt_mean(model, sequences, tau, n_iter):
    adapted = deepcopy(model)
    adapted.init_params = ""
    adapted.params = "m"
    adapted.means_prior = model.means_.copy()
    adapted.means_weight = tau
    adapted.n_iter = n_iter
    adapted.fit(np.concatenate(sequences), [len(sequence) for sequence in sequences])
    if not np.isfinite(adapted.means_).all() or not np.isfinite(adapted.monitor_.history).all():
        raise ValueError("MAP trả về mean hoặc log-likelihood không hữu hạn.")
    return adapted


def _fit_cluster_word(model, sequences, spec, recipe, trial):
    if spec.tau:
        return adapt_mean(model, sequences, spec.tau, spec.n_iter)
    config = HMMConfig(model.n_components, model.n_mix)
    return fit_hmm(sequences, config, recipe.em, mix_init=trial.mix_init,
                   transition_by_length=trial.transition_by_length)


def _fit_cluster_models(common, scaled, words, assignments, spec, recipe, trial, jobs):
    training = defaultdict(list)
    for sequence, word, cluster in zip(scaled, words, assignments, strict=True):
        training[int(cluster), int(word)].append(sequence)
    keys = list(product(range(spec.k), WORD_IDS))
    with parallel_config(backend="loky", inner_max_num_threads=1), threadpool_limits(limits=1):
        fitted = Parallel(n_jobs=jobs, batch_size=1)(
            delayed(_fit_cluster_word)(common.models[word], training[cluster, word], spec, recipe, trial)
            for cluster, word in keys
        )
    models = {cluster: {} for cluster in range(spec.k)}
    for (cluster, word), model in zip(keys, fitted, strict=True):
        models[cluster][word] = model
    return models


def _scores(common, models, sequences):
    recognizer = WordRecognizer(common.scaler, models, common.require_final_state)
    column = int(common.require_final_state)
    with threadpool_limits(limits=1):
        return np.concatenate([
            recognizer.score_both(sequences[start:start + SCORE_BATCH])[column]
            for start in range(0, len(sequences), SCORE_BATCH)
        ])


def decide(scores, folders, nearest, rules=DECISIONS):
    """scores theo thứ tự cụm 0…K−1, sau cùng là mô hình chung."""
    k, count = len(scores) - 1, scores.shape[1]
    if len(folders) != count or np.asarray(nearest).shape != (count,) or np.any((nearest < 0) | (nearest >= k)):
        raise ValueError("Số folder hay cụm gần nhất không khớp ma trận điểm.")
    outputs = {}
    file_ids = np.arange(count)
    for rule in rules:
        if rule == "D1":
            winning = scores.max(axis=2).argmax(axis=0)
        elif rule == "D2":
            best_by_file = scores.max(axis=2)
            winning = np.empty(count, dtype=int)
            for indices in _groups(folders).values():
                winning[indices] = best_by_file[:, indices].sum(axis=1).argmax()
        elif rule == "D3":
            winning = nearest
        else:
            raise ValueError(f"Quy tắc không hợp lệ: {rule}")
        predicted = np.asarray(WORD_IDS)[scores[winning, file_ids].argmax(axis=1)]
        outputs[rule] = {"predicted": predicted, "routed": np.where(winning == k, GLOBAL, winning)}
    return outputs


def _normalization(norm, n_min, train_stats):
    return {"mode": norm.mode, "tau": norm.tau, "n_min": n_min,
            "train_mu": train_stats.mean, "train_sd": np.sqrt(train_stats.var)}


def _layout(part, trial):
    return {word: row["n_states"] for word, row in state_counts(part, trial.rule).items()}


def _fit_options(part, trial, normalization, jobs):
    return {"states_by_word": _layout(part, trial), "mix_init": trial.mix_init,
            "transition_by_length": trial.transition_by_length, "normalization": normalization,
            "jobs": jobs}


def _normalize_input(raw, folders, normalization):
    norm = Norm(normalization["mode"], normalization["tau"])
    train_stats = Moments(0, np.asarray(normalization["train_mu"]), np.asarray(normalization["train_sd"]) ** 2)
    return _normalize_folders(raw, folders, train_stats, norm, normalization["n_min"])


def _eda_pitch(path, data):
    pitch = _voice_groups(path, data)
    summary = json.loads(path.with_name("eda_summary.json").read_text(encoding="utf-8"))
    groups = next(section for section in summary.values()
                  if isinstance(section, dict) and "speakers_high_f0" in section)
    expected = {
        "speakers_high_f0": sorted(name for name, f0 in pitch.items() if f0 > PITCH_HZ),
        "speakers_low_f0": sorted(name for name, f0 in pitch.items() if f0 <= PITCH_HZ),
    }
    if any(sorted(groups[key]) != speakers for key, speakers in expected.items()):
        raise ValueError("Nhóm F0 từ eda_files.csv khác eda_summary.json.")
    return pitch


def prepare_v12_cache(cache_dir):
    train_dir = TRAIN_DIR
    recipe, mode = load_v4_recipe(OUTPUT_DIR / "v4")
    if mode != "V4-Both":
        raise ValueError("Cần baseline V4-Both.")
    labels = find_text_labels(train_dir)
    shipped = OUTPUT_DIR / "cache"
    for name in (*[f"fold{k}.joblib" for k in range(1, 6)], "full.joblib"):
        source, dest = shipped / name, cache_dir / name
        if source != dest and source.is_file() and not dest.exists():
            _atomic_file(dest, lambda temporary: copyfile(source, temporary))
    return prepare_cache(train_dir, labels, recipe, cache_dir)


def _file_digest(path):
    with path.open("rb") as handle:
        return sha256(handle.read()).hexdigest()


class Experiment:
    """Tham số cố định V11 và checkpoint tách theo dữ liệu, mã, phiên bản thư viện."""

    def __init__(self, cache_dir, output_dir, jobs=1):
        self.output = output_dir
        self.jobs = jobs
        self.folds = [cache_dir / f"fold{k}.joblib" for k in range(1, 6)]
        self.full = cache_dir / "full.joblib"
        self.v4_dir, self.v11_dir = OUTPUT_DIR / "v4", OUTPUT_DIR / "v11"
        self.pitch_csv = BAI4_DIR / "eda_outputs" / "eda_files.csv"
        self.recipe, mode = load_v4_recipe(self.v4_dir)
        if mode != "V4-Both":
            raise ValueError("Cần baseline V4-Both.")
        summary_path = self.v11_dir / "validation_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.trial = Trial(**summary["selected_trial"])
        self.norm = Norm(**summary["selected_norm"])
        self.n_min = int(summary["n_min"])
        self.v11_correct = int(summary["selected_vs_v4"]["correct"])
        if summary["validation_speakers"] != list(VALIDATION_SPEAKERS):
            raise ValueError("Summary V11 không khớp 5 fold quy ước.")
        signature = load(self.full)["signature"]
        sources = [Path(__file__).with_name(name) for name in (
            "word_v12.py", "word_v11.py", "word_v10.py", "word_hmm.py", "word_v4.py", "word_feature_cache.py",
            "word_audio.py", "word_lexicon.py", "word_v5.py",
        )]
        inputs = [summary_path, self.v4_dir / "validation_summary.json"]
        library_versions = [version(name) for name in ("hmmlearn", "numpy", "scipy", "scikit-learn", "joblib")]
        if library_versions[0] != "0.3.3":
            raise ValueError("V12 dùng công thức MAP của hmmlearn 0.3.3.")
        keys = [signature, *library_versions, *(_file_digest(path) for path in sources + inputs)]
        self.run_id = sha256("|".join(keys).encode()).hexdigest()[:16]
        self.checkpoints = output_dir / "checkpoints" / self.run_id
        self.signature = signature

    def fold(self, n):
        record = load(self.folds[n - 1])
        train, val = record["train"], record["validation"]
        expected = VALIDATION_SPEAKERS[n - 1]
        if (record["signature"] != self.signature or record["fold"] != n
                or "".join(sorted(set(val["speaker"]))) != expected
                or set(train["speaker"]) & set(val["speaker"])
                or any(donor["donor_speaker"] in expected for donor in record["noise_audit"])):
            raise ValueError(f"Cache fold {n} không khớp hoặc có người nói bị lẫn.")
        return record

    def _checkpoint(self, fold, name):
        return self.checkpoints / f"fold{fold}" / f"{name}.joblib"

    def _fit_common(self, train, features, train_stats):
        normalization = _normalization(self.norm, self.n_min, train_stats)
        options = _fit_options(train, self.trial, normalization, self.jobs)
        hmm = HMMConfig(self.recipe.hmm.n_states, self.trial.n_mixes)
        common = fit_recognizer(features, train["word_id"], hmm, self.recipe.em, **options)
        common.require_final_state = self.recipe.final_state
        return common

    def run(self, stage, max_new=None):
        if stage == "pilot":
            specs = PILOT
        elif stage == "grid":
            # Grid giữ cả pilot để có thể nối tiếp trực tiếp từ checkpoint.
            specs = (*PILOT, *(spec for spec in MAP_GRID if spec not in PILOT))
        elif stage == "independent":
            specs = tuple(MapConfig(k, 0, 0) for k in KS)
        else:
            raise ValueError(f"Chặng không hợp lệ: {stage}")

        done = 0
        for n in range(1, 6):
            pending = [spec for spec in specs if not self._checkpoint(n, spec.name).is_file()]
            if not pending:
                print(f"fold {n} · {stage} đã đủ checkpoint", flush=True)
                continue
            record = self.fold(n)
            train, val = record["train"], record["validation"]
            path = self._checkpoint(n, "common")
            features, train_stats = _normalize_train(train, self.norm)
            raw = _raw(val)
            folders = [Path(name).parent for name in val["file"]]
            if path.is_file():
                saved = self._read_prediction(n, "common", val["file"])
                common, global_scores = saved["recognizer"], saved["scores"]
                validation = _normalize_input(raw, folders, common.normalization)
            else:
                print(f"fold {n} · fit HMM chung V11", flush=True)
                common = self._fit_common(train, features, train_stats)
                validation = _normalize_input(raw, folders, common.normalization)
                global_scores = _scores(common, common.models, validation)
                _save(path, {"recognizer": common, "scores": global_scores, "file": val["file"]})

            scaled = [common.scaler.transform(sequence) for sequence in features]
            for k in sorted({spec.k for spec in pending}):
                clusters = fit_clusters(train, k)
                train_assign = _train_clusters(train, clusters)
                near = nearest_clusters(raw, folders, clusters)
                for spec in (item for item in pending if item.k == k):
                    print(f"fold {n} · {stage} · {spec.name}", flush=True)
                    adapted = _fit_cluster_models(
                        common, scaled, train["word_id"], train_assign, spec, self.recipe, self.trial, self.jobs,
                    )
                    scores = np.stack([*(_scores(common, adapted[c], validation) for c in range(k)), global_scores])
                    predictions = decide(scores, folders, near)
                    _save(self._checkpoint(n, spec.name), {"predictions": predictions, "file": val["file"]})
                    done += 1
                    print("  " + " · ".join(
                        f"{rule} {np.count_nonzero(result['predicted'] == val['word_id'])}/{len(raw)}"
                        for rule, result in predictions.items()
                    ), flush=True)
                    if max_new is not None and done == max_new:
                        print("Đã đạt MAX_NEW. Chạy lại ô này để tiếp tục.", flush=True)
                        return
        print(f"Hoàn tất {stage} · {done} checkpoint mới", flush=True)

    def _read_prediction(self, n, name, files):
        path = self._checkpoint(n, name)
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu {path.name} ở fold {n}. Chạy chặng validation tương ứng.")
        saved = load(path)
        if tuple(saved["file"]) != tuple(files):
            raise ValueError(f"Checkpoint lệch danh sách WAV: {path}")
        return saved

    def comparison(self):
        return _corpus(self.full, self.folds)

    def collect(self, pilot=False):
        data, folds, index = self.comparison()
        v4 = _read_v4(data, folds, self.v4_dir)
        if len(v4) != 1040 or np.count_nonzero(v4 == data.truth) != 899:
            raise ValueError("Cần đúng baseline 899/1.040 của V4-Both.")
        historical = _historical_v11(data, folds, self.v11_dir, self.v11_correct)
        specs = PILOT if pilot else (*MAP_GRID, *(MapConfig(k, 0, 0) for k in KS))
        common = np.zeros(len(index), dtype=int)
        results = {}
        assignments = []
        nearest = {k: np.full(len(index), GLOBAL) for k in KS}
        f0 = _eda_pitch(self.pitch_csv, data)
        for n in range(1, 6):
            fold = self.fold(n)
            train, val = fold["train"], fold["validation"]
            ix = np.array([index[name] for name in val["file"]])
            saved = self._read_prediction(n, "common", val["file"])
            common[ix] = np.asarray(WORD_IDS)[saved["scores"].argmax(axis=1)]
            for k in (2,) if pilot else KS:
                clusters = fit_clusters(train, k)
                train_clusters = _train_clusters(train, clusters)
                val_clusters = nearest_clusters(_raw(val), [Path(p).parent for p in val["file"]], clusters)
                nearest[k][ix] = val_clusters
                assignments.extend(_assignment_rows(n, k, "train", train["speaker"], train_clusters, f0))
                assignments.extend(_assignment_rows(n, k, "validation", val["speaker"], val_clusters, f0))
            for spec in specs:
                saved = self._read_prediction(n, spec.name, val["file"])
                for rule, prediction in saved["predictions"].items():
                    key = spec, rule
                    if key not in results:
                        results[key] = {"predicted": np.zeros(len(index), dtype=int),
                                        "routed": np.full(len(index), GLOBAL)}
                    for field, values in prediction.items():
                        results[key][field][ix] = values
        return data, folds, v4, historical, common, specs, results, assignments, nearest, f0

    def report(self, pilot=False):
        data, folds, v4, historical, common, specs, results, assignments, nearest, f0 = self.collect(pilot)
        truth = data.truth
        rows = {}
        for spec, rule in product(specs, DECISIONS):
            prediction = results[spec, rule]["predicted"]
            vs_common = _metrics(truth, common, prediction)
            vs_historical = _metrics(truth, historical, prediction)
            rows[spec, rule] = {
                "method": "MAP" if spec.tau else "independent", **asdict(spec), "decision": rule,
                **_metrics(truth, v4, prediction),
                **{f"vs_common_{key}": vs_common[key] for key in ("fixed", "regressed", "net", "mcnemar_p")},
                **{f"vs_v11_{key}": vs_historical[key] for key in ("fixed", "regressed", "net", "mcnemar_p")},
                **{f"fold_{n}_correct": int(np.count_nonzero((prediction == truth) & (folds == n)))
                   for n in range(1, 6)},
            }

        def rank(key):
            spec, rule = key
            return (-rows[key]["correct"], spec.k, spec.n_iter, DECISIONS.index(rule), -spec.tau)

        ranking = sorted(rows, key=rank)
        best_map = next(key for key in ranking if key[0].tau)
        self.output.mkdir(parents=True, exist_ok=True)
        if pilot:
            write_csv(self.output / "validation_map_pilot.csv", [rows[key] for key in ranking])
            print("Pilot tốt nhất", rows[best_map], flush=True)
            return
        best_independent = next(key for key in ranking if not key[0].tau)
        best = rows[best_map]
        eligible = [key for key in ranking if key[0].tau and _qualifies(rows[key])
                    and rows[key]["vs_common_net"] > 0 and rows[key]["vs_v11_net"] > 0]
        chosen = eligible[0] if eligible else best_map
        accepted = bool(eligible)
        spec, rule = chosen
        candidate = results[chosen]["predicted"]
        deployment = candidate if accepted else common
        matched_independent = MapConfig(spec.k, 0, 0), rule
        independent = results[matched_independent]["predicted"]
        write_csv(self.output / "validation_map_grid.csv", [rows[key] for key in ranking if key[0].tau])
        write_csv(self.output / "validation_independent_grid.csv", [rows[key] for key in ranking if not key[0].tau])
        write_csv(self.output / "cluster_assignment.csv", assignments)
        write_csv(self.output / "cluster_f0_crosstab.csv", _cross_tab(assignments))
        write_csv(self.output / "validation_by_cluster.csv", _cluster_accuracy(
            truth, folds, nearest[spec.k], v4, common, candidate, independent,
        ))
        write_csv(self.output / "validation_by_voice_group.csv", _voice_accuracy(
            data, f0, v4, common, candidate, independent,
        ))
        write_csv(self.output / "validation_by_file.csv", [
            {"file": name, "speaker": data.speakers[i], "fold": int(folds[i]), "true_id": int(truth[i]),
             "v4_id": int(v4[i]), "v11_id": int(historical[i]), "common_id": int(common[i]),
             "map_id": int(candidate[i]), "independent_id": int(independent[i]),
             "deployed_id": int(deployment[i]), "nearest_cluster": int(nearest[spec.k][i]),
             "map_routed_cluster": int(results[chosen]["routed"][i])}
            for i, name in enumerate(data.files)
        ])
        output_args = (self.output, [Path(name) for name in data.files],
                       list(zip(data.speakers, truth, strict=True)))
        export_evaluation(*output_args, deployment, data.labels, "validation", folds=folds)
        export_evaluation(*output_args, candidate, data.labels, "validation_candidate", folds=folds)
        _structural_grid(self.v11_dir / "validation_grid.csv", self.output, self.trial,
                         rows[chosen]["accuracy_pct"], _metrics(truth, v4, deployment)["accuracy_pct"])
        summary = {
            "run_id": self.run_id, "validation_speakers": list(VALIDATION_SPEAKERS),
            "global_trial": asdict(self.trial), "normalization": asdict(self.norm), "n_min": self.n_min,
            "v4": _metrics(truth, v4, v4), "v11_historical": _metrics(truth, v4, historical),
            "global_refitted": _metrics(truth, v4, common),
            "global_predictions_differ_from_v11": int(np.count_nonzero(common != historical)),
            "best_map": best, "selected_candidate": rows[chosen],
            "best_independent": rows[best_independent], "matched_independent": rows[matched_independent],
            "map_vs_matched_independent": _metrics(truth, independent, candidate),
            "accepted": accepted, "deployment_decision": rule if accepted else "GLOBAL",
            "deployment": _metrics(truth, v4, deployment),
        }
        _write_json(self.output / "validation_summary.json", summary)
        print("Kết quả", summary["selected_candidate"], flush=True)
        print("Chấp nhận V12", accepted, "· triển khai", summary["deployment_decision"], flush=True)
        return summary

    def refit(self):
        summary = json.loads((self.output / "validation_summary.json").read_text(encoding="utf-8"))
        if summary["run_id"] != self.run_id:
            raise ValueError("Summary thuộc lượt chạy khác. Chạy lại report.")
        full = load(self.full)
        train = full["train"]
        features, train_stats = _normalize_train(train, self.norm)
        normalization = _normalization(self.norm, self.n_min, train_stats)
        refit_recipe = replace(self.recipe, features=replace(self.recipe.features, wcmn_strength=0.0),
                               hmm=HMMConfig(self.recipe.hmm.n_states, self.trial.n_mixes))
        common_dir = self.checkpoints / "refit"
        common_artifacts = ("model.joblib", "em_log_likelihood.png", "em_log_likelihood.csv",
                            "em_summary.csv", "refit_counts.csv", "refit_noise_provenance.csv")
        if not all((common_dir / name).is_file() for name in common_artifacts):
            refit_v4(
                SimpleNamespace(labels=full["labels"]), refit_recipe, "V4-Both", common_dir,
                prepared=(features, train["word_id"], full["counts"], full["noise_audit"]),
                fit_options=_fit_options(train, self.trial, normalization, self.jobs),
            )
        for name in common_artifacts[1:]:
            _atomic_file(self.output / name, lambda staged: copyfile(common_dir / name, staged))
        common = load(common_dir / "model.joblib")
        candidate = summary["selected_candidate"]
        spec = MapConfig(candidate["k"], candidate["tau"], candidate["n_iter"])
        output_path = self.output / "model.joblib"
        final_artifacts = ("refit_cluster_assignment.csv", "map_refit_log_likelihood.png",
                           "map_refit_log_likelihood.csv")
        if output_path.is_file() and all((self.output / name).is_file() for name in final_artifacts):
            bundle = load(output_path)
            if (bundle.get("run_id"), bundle.get("map"), bundle.get("candidate_decision"), bundle.get("decision")) == (
                    self.run_id, asdict(spec), candidate["decision"], summary["deployment_decision"]):
                print("Refit đã đủ checkpoint và model.joblib.", flush=True)
                return
        fitted, assignments = _refit_clusters(common, train, features, spec, self.recipe, self.trial, self.jobs)
        data, _, _ = self.comparison()
        f0 = _eda_pitch(self.pitch_csv, data)
        write_csv(self.output / "refit_cluster_assignment.csv",
                  _assignment_rows(0, spec.k, "refit", train["speaker"], assignments, f0))
        _export_adaptation(self.output, fitted["cluster_models"], full["labels"])
        model = {
            **common, **fitted, "version": 3, "kind": "spkcluster-v12", "run_id": self.run_id,
            "map": asdict(spec), "decision": summary["deployment_decision"],
            "candidate_decision": candidate["decision"],
        }
        _save(output_path, model)
        print(f"Refit {full['counts']['train_total']} chuỗi · {output_path}", flush=True)


def _historical_v11(data, folds, directory, expected):
    rows = _csv(directory / "validation_predictions.csv")
    by_file = {row["file"].replace("\\", "/"): row for row in rows}
    if len(by_file) != len(rows) or set(by_file) != set(data.files):
        raise ValueError("Tệp validation V11 không khớp WAV trong V12.")
    ids = []
    for file, speaker, truth, fold in zip(data.files, data.speakers, data.truth, folds, strict=True):
        row = by_file[file]
        if (row["speaker"] != speaker or int(row["true_id"]) != truth
                or int(row["fold"]) != fold or int(row["predicted_id"]) not in WORD_IDS):
            raise ValueError(f"Nhãn hoặc fold V11 lệch tại {file}.")
        ids.append(int(row["predicted_id"]))
    ids = np.array(ids)
    if np.count_nonzero(ids == data.truth) != expected:
        raise ValueError("Tổng WAV đúng của ledger V11 lệch summary.")
    return ids


def _assignment_rows(fold, k, split, speakers, ids, f0):
    unique = dict(zip(speakers, ids, strict=True))
    return [
        {"fold": fold, "k": k, "split": split, "speaker": name, "cluster": int(unique[name]),
         "f0_hz": f0[name], "f0_group": "high" if f0[name] > PITCH_HZ else "low"}
        for name in sorted(unique)
    ]


def _cross_tab(assignments):
    table = defaultdict(lambda: {"low": 0, "high": 0})
    for row in assignments:
        key = row["fold"], row["k"], row["split"], row["cluster"]
        table[key][row["f0_group"]] += 1
    return [
        {"fold": fold, "k": k, "split": split, "cluster": cluster,
         "speakers_low_f0": counts["low"], "speakers_high_f0": counts["high"]}
        for (fold, k, split, cluster), counts in sorted(table.items())
    ]


def _subset_accuracy(mask, truth, **predictions):
    count = int(np.count_nonzero(mask))
    row = {"total": count}
    for name, prediction in predictions.items():
        correct = int(np.count_nonzero(mask & (truth == prediction)))
        row[f"{name}_correct"] = correct
        row[f"{name}_accuracy_pct"] = 100 * correct / count
    return row


def _cluster_accuracy(truth, folds, nearest, v4, common, candidate, independent):
    rows = []
    for n in range(1, 6):
        for cluster in sorted(set(nearest[folds == n])):
            mask = (folds == n) & (nearest == cluster)
            rows.append({"fold": n, "nearest_cluster": int(cluster), **_subset_accuracy(
                mask, truth, v4=v4, common=common, map=candidate, independent=independent,
            )})
    return rows


def _voice_accuracy(data, f0, v4, common, candidate, independent):
    masks = np.array([f0[speaker] > PITCH_HZ for speaker in data.speakers])
    return [{"f0_group": name, **_subset_accuracy(
        mask, data.truth, v4=v4, common=common, map=candidate, independent=independent,
    )} for name, mask in (("low", ~masks), ("high", masks)) if np.any(mask)]


def _structural_grid(source, output, trial, candidate_pct, deployed_pct):
    reference = _csv(source)
    rows = []
    for row in reference:
        selected = row["trial"] == trial.name
        rows.append({
            "rule": row["rule"], "n_states_rule": FORMULAS[row["rule"]], "n_mixes": int(row["n_mixes"]),
            "s_min": int(row["s_min"]), "s_max": int(row["s_max"]), "s_mean": float(row["s_mean"]),
            "v11_accuracy_pct": float(row["accuracy_pct"]),
            "v12_map_accuracy_pct": candidate_pct if selected else "",
            "v12_deployed_accuracy_pct": deployed_pct if selected else "",
        })
    if sum(row["v12_map_accuracy_pct"] != "" for row in rows) != 1:
        raise ValueError("Cần đúng một ô lưới nStates × nMixes khớp cấu hình chung V11.")
    write_csv(output / "validation_grid.csv", rows)
    rules = list(dict.fromkeys(row["rule"] for row in rows))
    mixes = sorted({row["n_mixes"] for row in rows})
    lookup = {(row["rule"], row["n_mixes"]): row for row in rows}
    values = np.array([[lookup[rule, n]["v11_accuracy_pct"] for n in mixes] for rule in rules])
    fig, ax = plt.subplots(figsize=(7.6, 4), layout="constrained")
    image = ax.imshow(values, cmap="Blues", aspect="auto")
    fig.colorbar(image, ax=ax, label="Accuracy V11 (%)")
    for r, rule in enumerate(rules):
        for c, n in enumerate(mixes):
            val = values[r, c]
            row = lookup[rule, n]
            label = f"{val:.2f}%"
            if row["v12_map_accuracy_pct"] != "":
                label += f"\nMAP V12 {candidate_pct:.2f}%"
            ax.text(c, r, label, va="center", ha="center",
                    color="white" if val > (values.min() + values.max()) / 2 else "black")
    ax.set(xticks=range(len(mixes)), xticklabels=mixes, yticks=range(len(rules)),
           yticklabels=[f"{rule} · {FORMULAS[rule]}" for rule in rules],
           xlabel="nMixes", ylabel="Quy tắc nStates", title="Lưới HMM của V11 và ô MAP V12")
    fig.savefig(output / "validation_heatmap.png", dpi=165)
    plt.close(fig)


def _export_adaptation(output, cluster_models, labels):
    fig, axes = plt.subplots(7, 8, figsize=(18, 14), layout="constrained")
    rows = []
    for word, ax in zip(WORD_IDS, axes.flat):
        for cluster, models in cluster_models.items():
            values = list(models[word].monitor_.history)
            iterations = range(1, len(values) + 1)
            ax.plot(iterations, values, ".-", label=f"Cụm {cluster}")
            rows.extend({"word_id": word, "label": labels[word], "cluster": cluster, "iteration": i,
                         "pre_update_log_likelihood": value}
                        for i, value in zip(iterations, values, strict=True))
        ax.set_title(f"{word:02} · {labels[word]}", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.set_xticks(range(1, max(int(models[word].n_iter) for models in cluster_models.values()) + 1))
    for ax in list(axes.flat)[len(WORD_IDS):]:
        ax.set_visible(False)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper right")
    fig.suptitle("Refit MAP · Log-likelihood trước mỗi lần cập nhật mean")
    fig.supxlabel("Vòng MAP")
    fig.supylabel("Log-likelihood trên WAV train của cụm")
    fig.savefig(output / "map_refit_log_likelihood.png", dpi=140)
    plt.close(fig)
    write_csv(output / "map_refit_log_likelihood.csv", rows)


def _common(bundle):
    return WordRecognizer(bundle["scaler"], bundle["models"], bundle.get("require_final_state", False),
                          bundle["normalization"])


def _refit_clusters(bundle, train, features, spec, recipe, trial, jobs):
    common = _common(bundle)
    clusters = fit_clusters(train, spec.k)
    training_clusters = _train_clusters(train, clusters)
    scaled = [common.scaler.transform(sequence) for sequence in features]
    adapted = _fit_cluster_models(
        common, scaled, train["word_id"], training_clusters, spec, recipe, trial, jobs,
    )
    return {"clusters": clusters, "cluster_models": adapted}, training_clusters


def load_v12(path):
    bundle = load(path)
    if bundle.get("version") != 3 or bundle.get("kind") != "spkcluster-v12":
        raise ValueError(f"Cần model.joblib V12 version 3: {path}")
    k = bundle["map"]["k"]
    if (tuple(bundle["labels"]) != WORD_IDS or tuple(bundle["models"]) != WORD_IDS
            or bundle["clusters"]["centers"].shape != (k, 12)
            or set(bundle["cluster_models"]) != set(range(k))
            or any(tuple(models) != WORD_IDS for models in bundle["cluster_models"].values())
            or bundle["candidate_decision"] not in DECISIONS
            or bundle["decision"] not in ("GLOBAL", bundle["candidate_decision"])):
        raise ValueError(f"Gói V12 không hợp lệ: {path}")
    return bundle


def _predict_candidate(bundle, common, raw, folders, features, global_scores):
    rule = bundle["candidate_decision"]
    models = bundle["cluster_models"]
    if rule == "D3":
        nearest = nearest_clusters(raw, folders, bundle["clusters"])
        predicted = np.zeros(len(raw), dtype=int)
        for c, indices in _groups(nearest).items():
            points = _scores(common, models[c], [features[i] for i in indices])
            predicted[indices] = np.asarray(WORD_IDS)[points.argmax(axis=1)]
        return predicted, nearest
    scores = np.stack([*(_scores(common, models[c], features) for c in range(len(models))), global_scores])
    # D1/D2 không cần gán bằng centroid. Đầu vào này chỉ được dùng khi chọn D3.
    result = decide(scores, folders, np.zeros(len(raw), dtype=int), rules=(rule,))[rule]
    return result["predicted"], result["routed"]


def recognize_v12(test_dir, model_path):
    started = perf_counter()
    bundle = load_v12(model_path)
    paths = wav_paths(test_dir)
    config = replace(FeatureConfig(**bundle["features"]), wcmn_strength=0.0)
    folders = [path.parent for path in paths]
    common = _common(bundle)
    with threadpool_limits(limits=1):
        raw = [extract_features(path, config) for path in paths]
        features = _normalize_input(raw, folders, common.normalization)
    preparation = perf_counter() - started

    started = perf_counter()
    scores = _scores(common, common.models, features)
    baseline = np.asarray(WORD_IDS)[scores.argmax(axis=1)]
    common_seconds = perf_counter() - started
    started = perf_counter()
    candidate, routed = _predict_candidate(bundle, common, raw, folders, features, scores)
    candidate_seconds = perf_counter() - started
    if bundle["candidate_decision"] in ("D1", "D2"):
        candidate_seconds += common_seconds
    selected = bundle["decision"]
    return paths, (baseline if selected == "GLOBAL" else candidate), bundle["labels"], {
        "decision": selected,
        "candidate_decision": bundle["candidate_decision"],
        "k": bundle["map"]["k"],
        "wav_count": len(paths),
        "preparation_seconds": preparation,
        "global_scoring_seconds": common_seconds,
        "map_scoring_seconds": candidate_seconds,
        "global_inference_seconds": preparation + common_seconds,
        "map_inference_seconds": preparation + candidate_seconds,
        "deployment_inference_seconds": preparation + (common_seconds if selected == "GLOBAL" else candidate_seconds),
    }, baseline, candidate, routed


def test_v12(test_dir, model_path, output, *, simulate=False):
    started = perf_counter()
    if simulate:
        with TemporaryDirectory(prefix="bai4-v12-test-") as staging:
            test_dir = Path(staging)
            aliases = {speaker: f"U{i:02}" for i, speaker in enumerate(SPEAKERS, 1)}
            for code in aliases.values():
                (test_dir / code).mkdir()
            for source, speaker, word in training_records(TRAIN_DIR):
                code = aliases[speaker]
                copyfile(source, test_dir / code / f"{code}{word:02}.wav")
            result = recognize_v12(test_dir, model_path)
    else:
        result = recognize_v12(test_dir, model_path)

    paths, predicted, labels, timing, baseline, candidate, routed = result
    matrix = evaluate(test_dir, output, paths, predicted, labels)
    exported = _csv(output / "test_predictions.csv")
    rows = [
        {**row, "global_predicted_id": f"{int(baseline[i]):02}", "map_predicted_id": f"{int(candidate[i]):02}",
         "map_cluster": int(routed[i])}
        for i, row in enumerate(exported)
    ]
    write_csv(output / "test_predictions.csv", rows)
    truth = np.array([int(row["true_id"]) for row in rows])
    timing.update(
        source="renamed_training_wav" if simulate else "test",
        correct=int(matrix.trace()), accuracy_pct=100 * float(matrix.trace()) / len(paths),
        global_correct=int(np.count_nonzero(baseline == truth)), map_correct=int(np.count_nonzero(candidate == truth)),
        total_seconds=perf_counter() - started,
    )
    _write_json(output / "test_timing.json", timing)
    print(json.dumps(timing, ensure_ascii=False, indent=2), flush=True)
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "pilot", "pilot-report", "grid", "independent", "report", "refit", "test"))
    parser.add_argument("--cache", type=Path, default=OUTPUT_DIR / "cache")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "v12")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or (args.max_new is not None and args.max_new < 1):
        parser.error("--jobs và --max-new phải ≥ 1.")
    if args.stage == "cache":
        prepare_v12_cache(args.cache)
        return
    if args.stage == "test":
        if not args.simulate and (args.test_dir is None or not args.test_dir.is_dir()):
            parser.error("Chọn --simulate hoặc cung cấp --test-dir hợp lệ.")
        output = args.output / ("simulated_test" if args.simulate else "test")
        test_v12(args.test_dir, args.output / "model.joblib", output, simulate=args.simulate)
        return
    experiment = Experiment(args.cache, args.output, args.jobs)
    print(f"Run ID {experiment.run_id} · checkpoint {experiment.checkpoints}", flush=True)
    if args.stage == "refit":
        experiment.refit()
    elif args.stage in ("report", "pilot-report"):
        experiment.report(pilot=args.stage == "pilot-report")
    else:
        experiment.run(args.stage, args.max_new)


if __name__ == "__main__":
    main()

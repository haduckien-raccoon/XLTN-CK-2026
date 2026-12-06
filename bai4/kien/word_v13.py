"""V13 · Gán một-một theo thư mục trên điểm HMM của V11 hoặc V12."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from joblib import load
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

from word_audio import (
    OUTPUT_DIR, SPEAKERS, TRAIN_DIR, WORD_IDS, FeatureConfig, extract_features, filename_label,
    training_records, wav_paths,
)
from word_evaluation import export_evaluation, export_em_history, write_csv
from word_feature_cache import VALIDATION_SPEAKERS
from word_hmm import HMMConfig, load_model
from word_v4 import refit_v4
from word_v5 import _read_v4
from word_v10 import FORMULAS, _metrics, _qualifies
from word_v11 import _normalize_train
from word_v12 import (
    DECISIONS, Experiment as BaseExperiment, MapConfig, _atomic_file, _common, _csv, _file_digest,
    _fit_cluster_models, _fit_options, _groups, _historical_v11, _layout, _normalization, _normalize_input,
    _raw, _refit_clusters, _save, _scores, _train_clusters, _write_json, fit_clusters,
    load_v12, nearest_clusters, prepare_v12_cache,
)

TEMPERATURES = (0.5, 1.0, 2.0)
VARIANTS = ("per_frame", "raw", *(f"softmax_{t:g}" for t in TEMPERATURES))
ROBUSTNESS_SEEDS = (42, 43, 44)


def assign_by_folder(scores, folders):
    """Trả mã từ 01–52. Với thư mục có hơn 52 WAV, dùng argmax."""
    scores = np.asarray(scores)
    if (scores.ndim != 2 or scores.shape != (len(folders), len(WORD_IDS))
            or not np.isfinite(scores).all()):
        raise ValueError("Cần ma trận hữu hạn, một hàng mỗi WAV và 52 cột theo thứ tự mã từ.")
    assigned = scores.argmax(axis=1)
    for indices in _groups(folders).values():
        if len(indices) <= len(WORD_IDS):
            rows, words = linear_sum_assignment(-scores[indices])
            assigned[np.asarray(indices)[rows]] = words
    return np.asarray(WORD_IDS)[assigned]


def transform_scores(raw, frames, variant):
    if variant == "per_frame":
        length = np.asarray(frames)
        if length.shape != (len(raw),) or np.any(length < 1):
            raise ValueError("Cần số khung dương cho mọi WAV.")
        return raw / length[:, None]
    if variant == "raw":
        return raw
    if variant in VARIANTS:
        return log_softmax(raw / float(variant.split("_")[1]), axis=1)
    raise ValueError(f"Biến thể điểm không hợp lệ: {variant}")


def routed_scores(common, raw, folders, features, decision="GLOBAL", *, clusters=None, models=None):
    """Giữ toàn bộ 52 điểm sau định tuyến V12 để đưa vào bộ giải mã."""
    if decision == "GLOBAL":
        return _scores(common, common.models, features)
    if decision == "D3":
        nearest = nearest_clusters(raw, folders, clusters)
        mapped = np.empty((len(raw), len(WORD_IDS)))
        for cluster, indices in _groups(nearest).items():
            mapped[indices] = _scores(common, models[cluster], [features[i] for i in indices])
        return mapped
    if decision not in ("D1", "D2"):
        raise ValueError(f"Luật định tuyến không hợp lệ: {decision}")
    scores = np.stack([*(_scores(common, models[c], features) for c in sorted(models)),
                       _scores(common, common.models, features)])
    if decision == "D1":
        return scores.max(axis=0)
    result = np.empty_like(scores[0])
    best = scores.max(axis=2)
    for indices in _groups(folders).values():
        selected = best[:, indices].sum(axis=1).argmax()
        result[indices] = scores[selected, indices]
    return result


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _choice(directory, base, requested):
    path = directory / "validation_summary.json"
    if requested != "v11" and path.is_file():
        summary = _read_json(path)
        if summary["validation_speakers"] != list(VALIDATION_SPEAKERS) or summary["v4"]["correct"] != 899:
            raise ValueError("Summary V12 lệch mốc V4-Both hoặc fold của V13.")
        if summary["accepted"] and summary["deployment"]["correct"] > base.v11_correct:
            selected = summary["selected_candidate"]
            decision = summary["deployment_decision"]
            if (summary["global_trial"] != asdict(base.trial) or summary["normalization"] != asdict(base.norm)
                    or summary["n_min"] != base.n_min or decision not in DECISIONS
                    or decision != selected["decision"]):
                raise ValueError("Cấu hình V12 lệch V11 chung hoặc quy tắc triển khai.")
            spec = MapConfig(selected["k"], selected["tau"], selected["n_iter"])
            return {"version": "v12", "decision": decision, "map": asdict(spec),
                    "validation_correct": summary["deployment"]["correct"], "source_run": summary["run_id"]}
    if requested == "v12":
        raise ValueError("Cần validation_summary.json của V12 đã được nhận và đạt điểm cao hơn V11.")
    return {"version": "v11", "decision": "GLOBAL", "map": None,
            "validation_correct": base.v11_correct, "source_run": None}


class Experiment:
    def __init__(self, cache, output, v12, backend="auto", jobs=1):
        self.base = BaseExperiment(cache, v12, jobs)
        self.output, self.v12 = output, v12
        self.choice = _choice(v12, self.base, backend)
        files = [Path(__file__), self.base.v11_dir / "validation_predictions.csv",
                 self.base.v4_dir / "validation_predictions.csv"]
        config = [self.base.run_id, self.choice, *(_file_digest(path) for path in files)]
        self.run_id = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
        self.checkpoint = output / "checkpoints" / self.run_id

    def _cached_common(self, n, files):
        # Chỉ tin đường dẫn có run ID tính từ đúng cache, mã nguồn và phiên bản thư viện.
        upstream = self.base._checkpoint(n, "common")
        if upstream.is_file():
            return self.base._read_prediction(n, "common", files)
        local = self.checkpoint / f"fold{n}-common.joblib"
        if local.is_file():
            saved = load(local)
            if tuple(saved["file"]) != tuple(files):
                raise ValueError(f"Danh sách WAV lệch ở checkpoint HMM chung fold {n}.")
            return saved
        return None

    def _fold_scores(self, n, record):
        train, val = record["train"], record["validation"]
        files = val["file"]
        raw = _raw(val)
        folders = [Path(name).parent for name in files]
        saved = self._cached_common(n, files)
        features = None
        if saved is None:
            print(f"fold {n} · fit V11 chung", flush=True)
            features, stats = _normalize_train(train, self.base.norm)
            common = self.base._fit_common(train, features, stats)
            validation = _normalize_input(raw, folders, common.normalization)
            global_scores = _scores(common, common.models, validation)
            saved = {"file": files, "recognizer": common, "scores": global_scores}
            _save(self.checkpoint / f"fold{n}-common.joblib", saved)
        else:
            print(f"fold {n} · dùng checkpoint V11 chung", flush=True)
            common = saved["recognizer"]

        if self.choice["version"] == "v11":
            points = saved["scores"]
        else:
            spec = MapConfig(**self.choice["map"])
            if features is None:
                features, _ = _normalize_train(train, self.base.norm)
            validation = _normalize_input(raw, folders, common.normalization)
            scaled = [common.scaler.transform(seq) for seq in features]
            clusters = fit_clusters(train, spec.k)
            assignments = _train_clusters(train, clusters)
            adapted = _fit_cluster_models(
                common, scaled, train["word_id"], assignments, spec, self.base.recipe, self.base.trial, self.base.jobs,
            )
            points = routed_scores(
                common, raw, folders, validation, self.choice["decision"], clusters=clusters, models=adapted,
            )
        return {"file": files, "scores": points, "frames": np.asarray([len(seq) for seq in raw])}

    def score(self, max_new=None):
        done = 0
        for n in range(1, 6):
            path = self.checkpoint / f"fold{n}-scores.joblib"
            if path.is_file():
                print(f"fold {n} · dùng checkpoint V13", flush=True)
                continue
            saved = self._fold_scores(n, self.base.fold(n))
            _save(path, saved)
            done += 1
            print(f"fold {n} · đã lưu {len(saved['scores'])} hàng likelihood", flush=True)
            if max_new is not None and done >= max_new:
                break
        remaining = sum(not (self.checkpoint / f"fold{n}-scores.joblib").is_file() for n in range(1, 6))
        print(f"Đã lưu {5 - remaining}/5 fold" + (". Chạy lại ô score để tiếp tục." if remaining else "."), flush=True)

    def _collect(self):
        # _corpus kiểm tra nhóm validation của cache. Từng fold chỉ lưu điểm cho WAV held-out.
        data, folds, index = self.base.comparison()
        raw = np.empty((len(index), len(WORD_IDS)))
        frames = np.zeros(len(index), dtype=int)
        for n in range(1, 6):
            path = self.checkpoint / f"fold{n}-scores.joblib"
            if not path.is_file():
                raise FileNotFoundError(f"Thiếu điểm fold {n}. Chạy tiếp ô score trước report.")
            checkpoint = load(path)
            ix = np.array([index[name] for name in checkpoint["file"]])
            if (len(ix) != np.count_nonzero(folds == n) or len(np.unique(ix)) != len(ix)
                    or np.any(folds[ix] != n)):
                raise ValueError(f"Danh sách WAV checkpoint V13 lệch fold {n}.")
            raw[ix], frames[ix] = checkpoint["scores"], checkpoint["frames"]
        if np.any(frames == 0) or not np.isfinite(raw).all():
            raise ValueError("Điểm validation V13 thiếu WAV hoặc không hữu hạn.")
        return data, folds, raw, frames

    def report(self):
        data, folds, raw, frames = self._collect()
        truth = data.truth
        v4 = _read_v4(data, folds, self.base.v4_dir)
        if len(v4) != 1040 or np.count_nonzero(v4 == truth) != 899:
            raise ValueError("Cần đúng baseline V4-Both 899/1.040.")
        v11 = _historical_v11(data, folds, self.base.v11_dir, self.base.v11_correct)
        folders = [Path(name).parent for name in data.files]
        argmax = np.asarray(WORD_IDS)[raw.argmax(axis=1)]
        candidates = {
            mode: assign_by_folder(transform_scores(raw, frames, mode), folders) for mode in VARIANTS
        }
        variant = max(VARIANTS, key=lambda mode: np.count_nonzero(candidates[mode] == truth))
        chosen = candidates[variant]
        self.output.mkdir(parents=True, exist_ok=True)

        rows = []
        for mode, prediction in candidates.items():
            compare = _metrics(truth, argmax, prediction)
            rows.append({
                "variant": mode, "selected": int(mode == variant), **_change_counts(truth, argmax, prediction),
                **_metrics(truth, v4, prediction),
                **{f"vs_argmax_{k}": compare[k] for k in ("fixed", "regressed", "net", "mcnemar_p")},
                **{f"fold_{n}_correct": int(np.count_nonzero((prediction == truth) & (folds == n)))
                   for n in range(1, 6)},
            })
        write_csv(self.output / "validation_assign_grid.csv", rows)
        _robustness(self.output, transform_scores(raw, frames, variant), folders, truth)
        paths = [Path(name) for name in data.files]
        reference = list(zip(data.speakers, truth, strict=True))
        _export_pair(self.output, paths, reference, argmax, chosen, data.labels, "validation", folds=folds)
        structural = _structural_grid(
            self.base.v11_dir / "validation_grid.csv", self.output, self.base.trial, truth, argmax, chosen,
        )
        v4_compare = _metrics(truth, v4, chosen)
        argmax_compare = _metrics(truth, argmax, chosen)
        summary = {
            "run_id": self.run_id, "validation_speakers": list(VALIDATION_SPEAKERS), "backend": self.choice,
            "variant": variant, "primary": "argmax",
            "v4": _metrics(truth, v4, v4), "v11_historical": _metrics(truth, v4, v11),
            "argmax_vs_v4": _metrics(truth, v4, argmax), "assign_vs_v4": v4_compare,
            "assign_vs_argmax": argmax_compare, "changes": _change_counts(truth, argmax, chosen),
            "passes_assignment_threshold": _qualifies(v4_compare) and argmax_compare["net"] > 0,
            "structural_grid_anchor": structural, "robustness_reuses_full_folder_scores": True,
        }
        _write_json(self.output / "validation_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary

    def _load_refit(self, full):
        if self.choice["version"] == "v11":
            source = self.base.v11_dir
            expected_version = 2
        else:
            source = self.v12
            expected_version = 3
        path = source / "model.joblib"
        counts_path = source / "refit_counts.csv"
        if not path.is_file() or not counts_path.is_file():
            return None, None
        counts = _csv(counts_path)[0]
        if (int(counts["fold"]) != 0 or int(counts["train_original"]) != len(SPEAKERS) * len(WORD_IDS)
                or int(counts["train_total"]) != full["counts"]["train_total"]):
            return None, None

        model = load(path)
        if (model.get("version") != expected_version or model["labels"] != full["labels"]
                or model["features"] != asdict(replace(self.base.recipe.features, wcmn_strength=0.0))
                or model.get("require_final_state", False) != self.base.recipe.final_state
                or any((hmm.n_components, hmm.n_mix) != (n, self.base.trial.n_mixes)
                       for word, n in _layout(full["train"], self.base.trial).items()
                       for hmm in (model["models"][word],))
                or any(model["normalization"][k] != value for k, value in
                       {**asdict(self.base.norm), "n_min": self.base.n_min}.items())):
            raise ValueError(f"Model refit không khớp cấu hình HMM của V13: {path}")
        if expected_version == 2:
            load_model(path)
        else:
            load_v12(path)
            if (model["run_id"] != self.choice["source_run"] or model["decision"] != self.choice["decision"]
                    or model["map"] != self.choice["map"]):
                raise ValueError(f"Model refit V12 khác validation đã chọn: {path}")
        return model, source

    def _train_refit(self, full):
        train = full["train"]
        features, stats = _normalize_train(train, self.base.norm)
        normalization = _normalization(self.base.norm, self.base.n_min, stats)
        recipe = replace(self.base.recipe, features=replace(self.base.recipe.features, wcmn_strength=0.0),
                         hmm=HMMConfig(self.base.recipe.hmm.n_states, self.base.trial.n_mixes))
        path = self.checkpoint / "refit-common"
        if not all((path / name).is_file() for name in ("model.joblib", "em_log_likelihood.png", "refit_counts.csv")):
            refit_v4(
                SimpleNamespace(labels=full["labels"]), recipe, "V4-Both", path,
                prepared=(features, train["word_id"], full["counts"], full["noise_audit"]),
                fit_options=_fit_options(train, self.base.trial, normalization, self.base.jobs),
            )
        model = load(path / "model.joblib")
        if self.choice["version"] == "v12":
            spec = MapConfig(**self.choice["map"])
            fitted, _ = _refit_clusters(model, train, features, spec, self.base.recipe, self.base.trial, self.base.jobs)
            model.update(**fitted, version=3, kind="spkcluster-v12", run_id=self.choice["source_run"],
                         map=asdict(spec), decision=self.choice["decision"], candidate_decision=self.choice["decision"])
        return model, path

    def refit(self, retrain=False):
        summary = _read_json(self.output / "validation_summary.json")
        if summary["run_id"] != self.run_id:
            raise ValueError("Summary khác lượt chạy. Chạy report với cấu hình hiện tại.")
        output_path = self.output / "model.joblib"
        if output_path.is_file() and not retrain and (self.output / "em_log_likelihood.png").is_file():
            if load_v13(output_path)["run_id"] == self.run_id:
                print(f"Dùng lại model V13 · {output_path}", flush=True)
                return
        full = load(self.base.full)
        model, directory = (None, None) if retrain else self._load_refit(full)
        origin = "reused_full_refit"
        if model is None:
            print("Refit HMM nguồn trên 20 người nói", flush=True)
            model, directory = self._train_refit(full)
            origin = "refitted_from_cache"
        for name in ("em_log_likelihood.png", "em_log_likelihood.csv", "em_summary.csv", "refit_counts.csv"):
            source = directory / name
            if source.is_file():
                _atomic_file(self.output / name, lambda staged: copyfile(source, staged))
        if not (directory / "em_log_likelihood.png").is_file():
            export_em_history(self.output, _common(model), full["labels"])
        bundled = make_bundle(model, self.choice, summary["variant"], self.run_id, origin)
        _save(output_path, bundled)
        print(f"{origin} · {output_path}", flush=True)


def _change_counts(truth, argmax, assigned):
    changed = assigned != argmax
    return {
        "changed": int(changed.sum()),
        "changed_into_correct": int(np.count_nonzero(changed & (assigned == truth))),
        "changed_into_wrong": int(np.count_nonzero(changed & (argmax == truth))),
        "changed_still_wrong": int(np.count_nonzero(changed & (assigned != truth) & (argmax != truth))),
    }


def _export_pair(directory, paths, reference, argmax, assigned, labels, split, folds=None):
    export_evaluation(directory, paths, reference, argmax, labels, split, folds=folds)
    export_evaluation(directory, paths, reference, assigned, labels, f"{split}_assign", folds=folds)
    rows = []
    for i, (path, (speaker, truth), baseline, guess) in enumerate(zip(
            paths, reference, argmax, assigned, strict=True)):
        row = {
            "file": str(path), "speaker": speaker, "true_id": f"{truth:02d}", "true_label": labels[truth],
            "predicted_argmax": labels[baseline], "predicted_assign": labels[guess],
            "predicted_argmax_id": f"{baseline:02d}", "predicted_assign_id": f"{guess:02d}",
            "correct_argmax": int(baseline == truth), "correct_assign": int(guess == truth),
            "changed": int(baseline != guess),
        }
        if folds is not None:
            row["fold"] = int(folds[i])
        rows.append(row)
    write_csv(directory / f"{split}_predictions.csv", rows)


def _robustness(directory, scores, folders, truth):
    cases = (
        ("full", 0, 0), ("drop_10", 10, 0), ("drop_20", 20, 0), ("drop_30", 30, 0),
        ("duplicate_5", 0, 5), ("drop_20_duplicate_5", 20, 5),
    )
    groups = _groups(folders)
    rows = []
    for label, drop, duplicate in cases:
        for seed in ROBUSTNESS_SEEDS:
            rng = np.random.default_rng(seed)
            selected = []
            oversize_folders, oversize_files = 0, 0
            for indices in groups.values():
                keep = rng.permutation(indices)[:len(indices) - round(len(indices) * drop / 100)]
                samples = np.r_[keep, rng.choice(keep, size=duplicate, replace=False)] if duplicate else keep
                selected.extend(samples)
                if len(samples) > len(WORD_IDS):
                    oversize_folders += 1
                    oversize_files += len(samples)
            evaluation_folders = [folders[i] for i in selected]
            points, expected = scores[selected], truth[selected]
            argmax = np.asarray(WORD_IDS)[points.argmax(axis=1)]
            assigned = assign_by_folder(points, evaluation_folders)
            comparison = _metrics(expected, argmax, assigned)
            rows.append({
                "scenario": label, "drop_pct": drop, "duplicate_per_folder": duplicate, "seed": seed,
                "argmax_correct": int(np.count_nonzero(argmax == expected)),
                "argmax_accuracy_pct": 100 * float((argmax == expected).mean()),
                "fallback_folders": oversize_folders, "fallback_wav": oversize_files,
                **comparison, **_change_counts(expected, argmax, assigned),
            })
    write_csv(directory / "validation_robustness.csv", rows)

    means = []
    for label, _, _ in cases:
        subset = [row for row in rows if row["scenario"] == label]
        means.append((np.mean([row["argmax_accuracy_pct"] for row in subset]),
                      np.mean([row["accuracy_pct"] for row in subset])))
    x = np.arange(len(means))
    fig, axis = plt.subplots(figsize=(9, 4.3), layout="constrained")
    before, after = np.asarray(means).T
    axis.bar(x - .18, before, width=.36, label="Argmax")
    axis.bar(x + .18, after, width=.36, label="Gán một-một")
    axis.set(xticks=x, xticklabels=("Đủ WAV", "Bớt 10%", "Bớt 20%", "Bớt 30%", "Thêm 5",
                                   "Bớt 20%, thêm 5"),
             ylabel="Accuracy (%)", title="Độ bền bộ giải mã trên điểm HMM validation")
    axis.set_ylim(max(0, min(before.min(), after.min()) - 5), 101)
    axis.legend()
    fig.savefig(directory / "validation_robustness.png", dpi=160)
    plt.close(fig)


def _structural_grid(source, output, trial, truth, argmax, assigned):
    rows = []
    for saved in _csv(source):
        anchor = saved["trial"] == trial.name
        rows.append({
            "rule": saved["rule"], "n_states_rule": FORMULAS[saved["rule"]],
            "n_mixes": int(saved["n_mixes"]), "s_min": int(saved["s_min"]), "s_max": int(saved["s_max"]),
            "v11_accuracy_pct": float(saved["accuracy_pct"]),
            "v13_argmax_accuracy_pct": 100 * float((argmax == truth).mean()) if anchor else "",
            "v13_assign_accuracy_pct": 100 * float((assigned == truth).mean()) if anchor else "",
        })
    chosen = [row for row in rows if row["v13_assign_accuracy_pct"] != ""]
    if len(chosen) != 1:
        raise ValueError("Cần đúng một ô lưới HMM khớp cấu hình đang dùng.")
    write_csv(output / "validation_grid.csv", rows)
    rules = list(dict.fromkeys(row["rule"] for row in rows))
    mixes = sorted({row["n_mixes"] for row in rows})
    lookup = {(row["rule"], row["n_mixes"]): row for row in rows}
    values = np.array([[lookup[rule, n]["v11_accuracy_pct"] for n in mixes] for rule in rules])
    fig, ax = plt.subplots(figsize=(7.7, 4.1), layout="constrained")
    image = ax.imshow(values, cmap="Blues", aspect="auto")
    fig.colorbar(image, ax=ax, label="Accuracy V11 (%)")
    for y, rule in enumerate(rules):
        for x, n in enumerate(mixes):
            row = lookup[rule, n]
            val = values[y, x]
            label = f"V11 {val:.2f}%"
            if row["v13_assign_accuracy_pct"] != "":
                label += f"\nArgmax {row['v13_argmax_accuracy_pct']:.2f}%\nAssign {row['v13_assign_accuracy_pct']:.2f}%"
            ax.text(x, y, label, ha="center", va="center", fontsize=9,
                    color="white" if val > (values.max() + values.min()) / 2 else "#102537")
    ax.set(xticks=range(len(mixes)), xticklabels=mixes, yticks=range(len(rules)),
           yticklabels=[f"{rule} · {FORMULAS[rule]}" for rule in rules],
           xlabel="nMixes", ylabel="Quy tắc nStates", title="Lưới HMM V11 và ô giải mã V13")
    fig.savefig(output / "validation_heatmap.png", dpi=165)
    plt.close(fig)
    return chosen[0]


def make_bundle(backbone, choice, variant, run_id, origin):
    return {"version": 4, "kind": "word-assign-v13", "run_id": run_id, "backbone": backbone,
            "backend": choice, "assignment_variant": variant, "primary": "argmax", "refit_origin": origin}


def load_v13(path):
    model = load(path)
    if model.get("version") != 4 or model.get("kind") != "word-assign-v13":
        raise ValueError("Cần model.joblib V13 đã xuất từ ô refit.")
    backbone, backend = model["backbone"], model["backend"]
    version = {"v11": 2, "v12": 3}.get(backend["version"])
    if (version is None or backbone["version"] != version or tuple(backbone["labels"]) != WORD_IDS
            or tuple(backbone["models"]) != WORD_IDS or model["assignment_variant"] not in VARIANTS
            or model["primary"] != "argmax"
            or (version == 2 and backend["decision"] != "GLOBAL")
            or (version == 3 and (backend["decision"] not in DECISIONS or backbone["decision"] != backend["decision"]
                                  or backbone["map"] != backend["map"]))):
        raise ValueError(f"Gói V13 có backbone hoặc cấu hình không hợp lệ: {path}")
    return model


def _score_test(test_dir, model_path):
    started = perf_counter()
    bundle = load_v13(model_path)
    backbone = bundle["backbone"]
    paths = wav_paths(test_dir)
    folders = [path.parent for path in paths]
    config = replace(FeatureConfig(**backbone["features"]), wcmn_strength=0.0)
    common = _common(backbone)
    with threadpool_limits(limits=1):
        raw = [extract_features(path, config) for path in paths]
        features = _normalize_input(raw, folders, common.normalization)
    log_likelihood = routed_scores(
        common, raw, folders, features, bundle["backend"]["decision"],
        clusters=backbone.get("clusters"), models=backbone.get("cluster_models"),
    )
    argmax = np.asarray(WORD_IDS)[log_likelihood.argmax(axis=1)]
    inference_seconds = perf_counter() - started
    started = perf_counter()
    variant = bundle["assignment_variant"]
    scores = transform_scores(log_likelihood, [len(seq) for seq in raw], variant)
    assigned = assign_by_folder(scores, folders)
    fallback = [indices for indices in _groups(folders).values() if len(indices) > len(WORD_IDS)]
    return paths, argmax, assigned, backbone["labels"], {
        "primary": "argmax", "backend": bundle["backend"], "assignment_variant": variant,
        "wav_count": len(paths), "fallback_folders": len(fallback), "fallback_wav": sum(map(len, fallback)),
        "inference_seconds": inference_seconds, "assignment_seconds": perf_counter() - started,
    }


def test_v13(test_dir, model_path, output, *, simulate=False):
    started = perf_counter()
    if simulate:
        with TemporaryDirectory(prefix="bai4-v13-test-") as stage:
            test_dir = Path(stage)
            codes = {speaker: f"U{i:02}" for i, speaker in enumerate(SPEAKERS, 1)}
            for code in codes.values():
                (test_dir / code).mkdir()
            for source, speaker, word in training_records(TRAIN_DIR):
                alias = codes[speaker]
                copyfile(source, test_dir / alias / f"{alias}{word:02}.wav")
            result = _score_test(test_dir, model_path)
    else:
        result = _score_test(test_dir, model_path)
    paths, argmax, assigned, labels, timing = result
    reference = [filename_label(path) for path in paths]
    relative = [path.relative_to(test_dir) for path in paths]
    _export_pair(output, relative, reference, argmax, assigned, labels, "test")
    truth = np.asarray([word for _, word in reference])
    timing.update(
        source="renamed_training_wav" if simulate else "test",
        argmax_correct=int(np.count_nonzero(argmax == truth)),
        argmax_accuracy_pct=100 * float((argmax == truth).mean()),
        assign_correct=int(np.count_nonzero(assigned == truth)),
        assign_accuracy_pct=100 * float((assigned == truth).mean()),
        **_change_counts(truth, argmax, assigned),
        total_seconds=perf_counter() - started,
    )
    _write_json(output / "test_timing.json", timing)
    print(json.dumps(timing, ensure_ascii=False, indent=2), flush=True)
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "score", "report", "refit", "test"))
    parser.add_argument("--cache", type=Path, default=OUTPUT_DIR / "cache")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "v13")
    parser.add_argument("--v12-dir", type=Path, default=OUTPUT_DIR / "v12")
    parser.add_argument("--backend", choices=("auto", "v11", "v12"), default="auto")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or (args.max_new is not None and args.max_new < 1):
        parser.error("--jobs và --max-new phải ≥ 1.")
    if args.stage == "cache":
        prepare_v12_cache(args.cache)
    elif args.stage == "test":
        if not args.simulate and (args.test_dir is None or not args.test_dir.is_dir()):
            parser.error("Chọn --simulate hoặc cung cấp --test-dir hợp lệ.")
        output = args.output / ("simulated_test" if args.simulate else "test")
        test_v13(args.test_dir, args.output / "model.joblib", output, simulate=args.simulate)
    else:
        experiment = Experiment(args.cache, args.output, args.v12_dir, args.backend, args.jobs)
        print(f"Run ID {experiment.run_id} · backend {experiment.choice}", flush=True)
        if args.stage == "score":
            experiment.score(args.max_new)
        elif args.stage == "report":
            experiment.report()
        else:
            experiment.refit(args.retrain)


if __name__ == "__main__":
    main()

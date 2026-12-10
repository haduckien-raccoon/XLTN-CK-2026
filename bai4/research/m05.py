"""Evaluate frozen R02-S1 covariance sharing on the three Nhi SI pipelines."""

import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

BAI4 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BAI4 / "nhi"))

from si_augment import Data
from si_common import BASELINE, HIGH, LOW, OUTER, Augment, Config, Frontend, TRAIN_DIR, WORD_IDS
from si_common import atomic_write, digest, source_manifest, write_bundle, write_json
from si_cv import _branches
from si_evaluation import OOF, combine, grade_predictions, metrics, rank
from si_stack import fit_spec, make_bundle as make_e5a
from si_v2.runtime import Recipe, compliance_check, load_bundle, make_bundle as make_f2, manifest_v2, predict_files, predict_one
from si_v2.training import Expert, Fold, nested_splits
from word_audio import FeatureConfig, find_text_labels, wav_paths
from word_evaluation import export_em_history, write_csv

from m05_sharing import SETTING, share_bundle


SOURCE = BAI4 / "nhi" / "outputs"
OUTPUT = BAI4 / "outputs" / "research" / "m05"
METHODS = ("V10", "E5a", "F2")
ARCHIVES = {"V10": ("si_v14/nested/oof.csv", "E0-V10"),
            "E5a": ("si_v14/nested/oof.csv", "E5a"), "F2": ("si_v14_v2/oof.csv", "F2-chốt")}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def config(value):
    fields = dict(value)
    front = dict(fields.pop("frontend"))
    front["audio"] = FeatureConfig(**front["audio"])
    aug = {key: tuple(values) for key, values in fields.pop("augment").items()}
    return Config(frontend=Frontend(**front), augment=Augment(**aug), **fields)


def recipe(value):
    members = []
    for row in value["members"]:
        fields = {**row, "config": config(row["config"]), "train_alphas": tuple(row["train_alphas"])}
        members.append(Expert(**fields))
    return Recipe(tuple(members), value["fusion"])


@lru_cache(maxsize=1)
def source_recipes():
    v1 = read(SOURCE / "si_v14/nested/audit.json")
    v2 = read(SOURCE / "si_v14_v2/outer_audit.json")
    if tuple(row["group"] for row in v1) != OUTER or tuple(row["outer"] for row in v2) != OUTER:
        raise ValueError("The archived inner selections do not match the frozen balanced folds.")
    rows = {g: {"V10": BASELINE, "E5a": config(a["configs"]["E5a"]),
                "F2": recipe(b["stages"]["F2-chốt"])} for g, a, b in zip(OUTER, v1, v2, strict=True)}
    rows["full"] = {"V10": BASELINE, "E5a": config(read(SOURCE / "si_v14/summary.json")["candidate"]),
                    "F2": recipe(read(SOURCE / "si_v14_v2/summary.json")["selected_recipe"])}
    return rows


def fit(data, output, tag, fold, method, jobs):
    selected = source_recipes()[tag][method]
    print(f"{tag} · {method} · fitting the frozen baseline", flush=True)
    if method == "F2":
        bundle = make_f2(data, output, fold, selected, status="M05 frozen upstream recipe")
    else:
        base, warped = _branches(data, fold.train_indices, fold.seed_id, fit_spec(selected), [selected], jobs)
        bundle = make_e5a(data, fold.train_indices, selected, base, warped, source_manifest())
    allowed = set(data.speakers[fold.train_indices])
    if set(bundle["train_speakers"]) != allowed or set(data.speakers[fold.val_indices]) & allowed:
        raise ValueError("Train and validation speakers crossed the split.")
    branches = bundle["members"] if method == "F2" else [x for x in (bundle["base"], bundle["warped"]) if x is not None]
    if any(set(x["noise_donors"]) - set(x.get("train_speakers", allowed)) or
           set(x.get("train_speakers", allowed)) - allowed for x in branches):
        raise ValueError("The fitted acoustic bank used speakers outside its training partition.")
    print(f"{tag} · {method} · fitted", flush=True)
    return bundle


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=3)
def archived_predictions(method):
    path, stage = ARCHIVES[method]
    with (SOURCE / path).open(encoding="utf-8-sig", newline="") as handle:
        return {row["file"]: (row["fold"], int(row["true_id"]), int(row["predicted_id"]))
                for row in csv.DictReader(handle) if row["stage"] == stage}


def score(data, fold, bundle):
    start = perf_counter()
    points = np.stack([predict_one(data.root / data.files[i], bundle) for i in fold.heldout])
    return points, 1000 * (perf_counter() - start)


def evaluate(data, tag, fold, method, parent, shared, details, target):
    base, baseline_ms = score(data, fold, parent)
    archive = archived_predictions(method)
    mismatch = []
    for row, i in enumerate(fold.heldout):
        file = data.files[i]
        archived_fold, truth, predicted = archive[file]
        if archived_fold != tag or truth != data.truth[i]:
            raise ValueError(f"Archived fold or label mismatch for {file}.")
        if predicted != int(base[row].argmax()) + 1:
            mismatch.append(file)
    points, shared_ms = score(data, fold, shared)
    artifact = target / "scores.npz"
    def save(staged):
        with staged.open("wb") as handle:
            np.savez_compressed(handle, ids=fold.val_indices, baseline=base, covariance=points,
                                ms=np.asarray((baseline_ms, shared_ms)))
    atomic_write(artifact, save)
    write_json(target / "evaluation.json", {"score_sha256": checksum(artifact), "covariance": details,
               "train_speakers": parent["train_speakers"], "archived_label_mismatch": mismatch})
    print(f"{tag} · {method} · {sum(base.argmax(1)+1 == data.truth[fold.val_indices])}/208 → "
          f"{sum(points.argmax(1)+1 == data.truth[fold.val_indices])}/208 · archive mismatch {len(mismatch)}", flush=True)


def full_refit(data, method, bundle, details, target):
    artifact = target / "model.joblib"
    bundle = {**bundle, "selection_status": "M05 frozen covariance sharing, refit on all 20 speakers"}
    write_bundle(artifact, bundle)
    replay = load_bundle(artifact)
    before = checksum(artifact), joblib.hash(replay)
    paths = [data.root / file for file in data.files]
    check = compliance_check(paths, replay)
    test = paths[0]
    original = predict_one(test, replay)
    np.testing.assert_array_equal(original, predict_one(test, {**replay, "labels": {}}))
    renamed = {w: str(w) for w in WORD_IDS}
    np.testing.assert_array_equal(original, predict_one(test, {**replay, "labels": renamed}))
    if before != (checksum(artifact), joblib.hash(replay)):
        raise ValueError("Inductive scoring changed the checkpoint or scaler.")
    members = ([m["recognizer"] for m in replay["members"]] if method == "F2"
               else [b["banks"][0][0] for b in (replay["base"], replay["warped"]) if b is not None])
    for index, model in enumerate(members, 1):
        report = target / f"bank_{index}"
        report.mkdir(exist_ok=True)
        export_em_history(report, model, replay["labels"])
        if method == "F2" and (sil_em := replay["members"][index - 1]["sil_em"]):
            write_csv(report / "sil_em.csv", [{"word_id": w, "iteration": j, "log_likelihood": ll}
                      for w, history in sil_em.items() for j, ll in enumerate(history, 1)])
    write_json(target / "compliance.json", {**check, "label_invariant": True, "checkpoint_invariant": True,
               "protocol": "inductive", "n_features": replay["n_features"], "train_speakers": replay["train_speakers"],
               "covariance": details, "model_sha256": before[0], "model_bytes": artifact.stat().st_size})
    print(f"{method} · 20 speakers · compliance passed · {artifact}", flush=True)


def prepare_run(args, data):
    files = [Path(__file__), Path(__file__).with_name("m05_sharing.py"), Path(__file__).with_name("r02_sharing.py"),
             Path(__file__).with_name("r02_states.py"), SOURCE / "si_v14/nested/audit.json",
             SOURCE / "si_v14_v2/outer_audit.json", SOURCE / "si_v14/summary.json", SOURCE / "si_v14_v2/summary.json",
             *(SOURCE / path for path in sorted({name for name, _ in ARCHIVES.values()}))]
    plan = {"data": data.signature, "sources": {f.relative_to(BAI4).as_posix(): checksum(f) for f in files},
            "setting": SETTING, "folds": OUTER, "primary_protocol": "inductive", "refit_seed_id": 0}
    directory = args.output / "runs" / digest(plan)[:20]
    write_json(directory / "manifest.json", plan)
    return directory


def read_oof(target):
    artifact = target / "scores.npz"
    comparison = read(target / "evaluation.json")
    if comparison["score_sha256"] != checksum(artifact):
        raise ValueError(f"Score checksum mismatch at {target}.")
    with np.load(artifact, allow_pickle=False) as value:
        ids = value["ids"]
        return tuple(OOF(ids, np.stack([rank(row) for row in value[key]]), value["ms"][i], len(ids))
                     for i, key in enumerate(("baseline", "covariance"))), comparison


def paired_rows(data, result, base, fold, method):
    ids = result.indices
    gold = data.truth[ids]
    prediction, control = result.order[:, 0], base.order[:, 0]
    for group, speakers in [("high", HIGH), ("low", LOW), ("I", "I"), ("K", "K")]:
        select = np.isin(data.speakers[ids], list(speakers))
        if not select.any():
            continue
        ok = prediction[select] == gold[select]
        old = control[select] == gold[select]
        fixed = int((ok & ~old).sum())
        broken = int((~ok & old).sum())
        yield {"fold": fold, "method": method, "group": group, "n": len(ok), "baseline_correct": int(old.sum()),
               "shared_correct": int(ok.sum()), "fixed": fixed, "broken": broken, "net": fixed - broken}


def summarize(data, directory):
    summary, folds, subgroup, predictions = [], [], [], []
    for method in METHODS:
        runs = []
        for fold in OUTER:
            (baseline, shared), audit = read_oof(directory / fold / method)
            row = metrics(data, shared, baseline, ())
            folds.append({"fold": fold, "method": method, "baseline_correct": int((baseline.order[:, 0] == data.truth[baseline.indices]).sum()),
                          "archived_label_mismatch": len(audit["archived_label_mismatch"]), **row})
            subgroup.extend(paired_rows(data, shared, baseline, fold, method))
            runs.append((baseline, shared))
        baseline, shared = (combine([r[i] for r in runs], np.arange(len(data.files))) for i in range(2))
        truth = data.truth[baseline.indices]
        row = metrics(data, shared, baseline, OUTER)
        deltas = [r["net"] for r in folds if r["method"] == method]
        summary.append({"method": method, "baseline_correct": int((baseline.order[:, 0] == truth).sum()),
                        "baseline_macro_f1": f1_score(truth, baseline.order[:, 0], average="macro"),
                        "shared_macro_f1": f1_score(truth, shared.order[:, 0], average="macro"),
                        "baseline_ms_wav": baseline.milliseconds / baseline.n,
                        "fold_wins": sum(d > 0 for d in deltas), "fold_ties": deltas.count(0),
                        "fold_losses": sum(d < 0 for d in deltas), **row})
        subgroup.extend(paired_rows(data, shared, baseline, "all", method))
        for i, old, new in zip(baseline.indices, baseline.order, shared.order, strict=True):
            predictions.append({"method": method, "file": data.files[i], "speaker": data.speakers[i],
                                "band": "high" if data.speakers[i] in HIGH else "low", "truth": data.truth[i],
                                "baseline": int(old[0]), "shared": int(new[0]),
                                "baseline_top5": " ".join(map(str, old)), "shared_top5": " ".join(map(str, new))})
    for filename, rows in (("summary.csv", summary), ("by_fold.csv", folds), ("subgroups.csv", subgroup),
                           ("predictions.csv", predictions)):
        atomic_write(directory / filename, lambda p: write_csv(p, rows))


def test(args):
    bundle = load_bundle(args.model)
    if not bundle.get("m05"):
        raise ValueError("The given checkpoint was not refit by M05.")
    paths = [args.test.resolve()] if args.test.is_file() else wav_paths(args.test.resolve())
    root = args.test.resolve().parent if args.test.is_file() else args.test.resolve()
    rows = predict_files(paths, bundle, root, args.output)
    try:
        grade_predictions(root, args.output, rows, bundle["labels"], args.label_docx)
    except (FileNotFoundError, ValueError) as error:
        write_json(args.output / "test_summary.json", {"status": "unscored", "total": len(rows), "error": str(error)})
        print(f"Đã lưu dự đoán. Chưa chấm accuracy. {error}")


def run(args):
    data = Data.load(args.train, find_text_labels(args.train), args.output / "features", manifest_v2())
    if data.speakers.shape != (1040,) or set(data.speakers) != set(HIGH + LOW):
        raise ValueError("M05 requires the original 20-speaker development corpus.")
    splits = {tag: fold for tag, fold, _ in nested_splits(data)}
    splits["full"] = Fold(tuple(range(len(data.files))), (), 0)
    if args.fit_only:
        with threadpool_limits(limits=1):
            for tag in args.folds:
                for method in args.methods:
                    fit(data, args.output, tag, splits[tag], method, args.jobs)
        return
    directory = prepare_run(args, data)
    print(f"M05 · {directory}", flush=True)
    with threadpool_limits(limits=1):
        for tag in args.folds:
            for method in args.methods:
                target = directory / tag / method
                marker = target / ("compliance.json" if tag == "full" else "evaluation.json")
                if marker.is_file():
                    artifact = target / ("model.joblib" if tag == "full" else "scores.npz")
                    key = "model_sha256" if tag == "full" else "score_sha256"
                    if read(marker)[key] == checksum(artifact):
                        continue
                fold = splits[tag]
                parent = fit(data, args.output, tag, fold, method, args.jobs)
                shared, details = share_bundle(data, fold, parent)
                if tag == "full":
                    full_refit(data, method, shared, details, target)
                else:
                    evaluate(data, tag, fold, method, parent, shared, details, target)
    if all((directory / tag / method / "evaluation.json").is_file() for tag in OUTER for method in METHODS):
        summarize(data, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--folds", nargs="+", default=OUTER, choices=(*OUTER, "full"))
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--test", type=Path, help="Predict a WAV or directory with an M05 checkpoint.")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--label-docx", type=Path)
    args = parser.parse_args()
    if args.jobs < 1 or (args.test is None) != (args.model is None):
        parser.error("Use positive jobs, and pass --test and --model together.")
    test(args) if args.test else run(args)

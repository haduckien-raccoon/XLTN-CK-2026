"""Compare completed study predictions by WAV without fitting or selecting models."""

import csv
from itertools import combinations

import numpy as np

from common import write_csv


PROTOCOLS = ("inductive", "online", "batch")
STUDIES = {
    "R01": "r01/runs/6c809c1accb360a70e1e",
    "R02": "r02/runs/a76eb2de46995a60d9f6",
    "R03": "r03/runs/71200d798ffb289e7d1d",
    "R04": "r04/runs/b6ceab67fe18354059c8",
    "R05": "r05/runs/15f674c4a077c37ffcd4",
    "R06": "r06/runs/56bef4cbc47a9ed4a032",
    "R07": "r07/runs/e3f66963e5753aeebece",
    "R08": "r08/runs/7c3fe112de6c02ce74f5",
}
CANDIDATES = {"inductive": ("R05-A1", "R08-N-selected"), "online": ("R05-B2", "R06-D1", "R05-T4"),
              "batch": ("R05-B3", "R02-S1", "R03-D4")}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def comparisons(output, target):
    roots = {study: output / path for study, path in STUDIES.items()}
    data = {mode: {} for mode in PROTOCOLS}
    truth, speaker = {}, {}

    def add(protocol, name, files, labels, predictions, people):
        files = [str(f).replace("\\", "/") for f in files]
        labels = dict(zip(files, map(int, labels), strict=True))
        groups = dict(zip(files, map(str, people), strict=True))
        if len(files) != 1040 or len(labels) != 1040 or (truth and (labels != truth or groups != speaker)):
            raise ValueError(f"Unequal WAV, truth or speaker inventory in {name}.")
        truth.update(labels)
        speaker.update(groups)
        data[protocol][name] = dict(zip(files, map(int, predictions), strict=True))

    for study in ("R05", "R06", "R07", "R08"):
        groups = {}
        for row in csv_rows(roots[study] / "predictions.csv"):
            groups.setdefault((row.get("protocol", "inductive"), row["method"]), []).append(row)
        for (mode, method), rows in groups.items():
            add(mode, f"{study}-{method}", *(tuple(row[k] for row in rows)
                for k in ("file_id", "truth", "prediction", "speaker")))
    for study, path in (("R01", roots["R01"]), ("R02", roots["R02"] / "folds-1-2-3-4-5")):
        rows = csv_rows(path / "predictions.csv")
        ignored = {"fold", "filename", "speaker", "truth", "hmm_margin_per_frame"}
        for name in rows[0].keys() - ignored:
            if name.endswith(("_active", "_ms")):
                continue
            add("batch", f"{study}-{name}", *(tuple(row[k] for row in rows)
                for k in ("filename", "truth", name, "speaker")))
    for study, file_key in (("R03", "file_id"), ("R04", "filenames")):
        with np.load(roots[study] / "predictions.npz", allow_pickle=False) as saved:
            for key in saved.files:
                if key not in (file_key, "speaker", "truth", "fold", "words") and not key.endswith(("-active", "-routed")):
                    add("batch", f"{study}-{key}", saved[file_key], saved["truth"], saved[key], saved["speaker"])
    files = sorted(truth)
    gold = np.asarray([truth[f] for f in files])
    pairs, oracles, members = [], [], []
    for mode in PROTOCOLS:
        predictions = data[mode]
        correctness = {name: np.asarray([values[f] for f in files]) == gold for name, values in predictions.items()}
        base = correctness["R05-A0"]
        fixed = {name: ok & ~base for name, ok in correctness.items()}
        broken = {name: ~ok & base for name, ok in correctness.items()}
        for a, b in combinations(sorted(correctness), 2):
            left, right = correctness[a], correctness[b]
            union = left | right
            pairs.append({"protocol": mode, "a": a, "b": b, "a_correct": int(left.sum()), "b_correct": int(right.sum()),
                          "fixed_overlap": int((fixed[a] & fixed[b]).sum()), "a_only_fixed": int((fixed[a] & ~fixed[b]).sum()),
                          "b_only_fixed": int((fixed[b] & ~fixed[a]).sum()), "broken_overlap": int((broken[a] & broken[b]).sum()),
                          "a_breaks_b_correct": int((~left & right).sum()), "b_breaks_a_correct": int((left & ~right).sum()),
                          "a_wrong_on_b_fixed": int((~left & fixed[b]).sum()), "b_wrong_on_a_fixed": int((~right & fixed[a]).sum()),
                          "oracle_correct": int(union.sum()), "oracle_accuracy": float(union.mean()),
                          "oracle_gain_over_better": int(union.sum() - max(left.sum(), right.sum()))})
        short = CANDIDATES[mode]
        portfolios = [("all", tuple(sorted(correctness))), ("shortlist", short),
                      *(("pair", pair) for pair in combinations(short, 2))]
        for scope, names in portfolios:
            union = np.any([correctness[k] for k in names], axis=0)
            oracles.append({"protocol": mode, "scope": scope, "methods": " + ".join(names),
                            "methods_count": len(names), "oracle_correct": int(union.sum()), "oracle_accuracy": float(union.mean())})
        for name in short:
            members.extend({"protocol": mode, "method": name, "file_id": f, "speaker": speaker[f], "truth": truth[f],
                            "prediction": predictions[name][f], "status": "fixed" if plus else "broken"}
                           for f, plus, minus in zip(files, fixed[name], broken[name], strict=True) if plus or minus)
    write_csv(target / "complementarity_pairs.csv", pairs)
    write_csv(target / "oracle.csv", oracles)
    write_csv(target / "changes_by_wav.csv", members)
    return oracles

"""Kiểm tra độc lập từng WAV, thước đo CV và chấm test sau khi suy luận."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from unicodedata import normalize
from uuid import uuid4

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from si_common import HIGH, HERE, LOCAL_DATA, LOW, SHARED_DATA, WORD_IDS, atomic_write, write_json
from si_stack import predict_one
from word_audio import filename_label, read_text_labels
from word_evaluation import export_evaluation, write_csv


@dataclass
class OOF:
    indices: np.ndarray
    order: np.ndarray
    milliseconds: float
    n: int


def rank(scores):
    return np.asarray(WORD_IDS)[np.argsort(-scores, kind="stable")[:5]]


def combine(results, expected):
    indices = np.concatenate([r.indices for r in results])
    if not np.array_equal(np.sort(indices), np.sort(expected)):
        raise ValueError("OOF phải chấm đúng một lần mỗi WAV của split.")
    by_index = np.argsort(indices)
    order = np.concatenate([r.order for r in results])
    return OOF(indices[by_index], order[by_index], sum(r.milliseconds for r in results), sum(r.n for r in results))


def metrics(data, result, base, groups, compliance=None):
    if not np.array_equal(result.indices, base.indices):
        raise ValueError("So sánh McNemar cần cùng WAV và thứ tự.")
    truth = data.truth[result.indices]
    speakers = data.speakers[result.indices]
    ok = result.order[:, 0] == truth
    baseline_ok = base.order[:, 0] == truth
    fixed = int(np.count_nonzero(ok & ~baseline_ok))
    broken = int(np.count_nonzero(~ok & baseline_ok))
    row = {
        "correct": int(ok.sum()), "total": len(ok), "accuracy_pct": 100 * float(ok.mean()),
        "fixed": fixed, "broken": broken, "net": fixed - broken,
        "mcnemar_p": float(binomtest(fixed, fixed + broken, 0.5).pvalue) if fixed + broken else 1.0,
        "top3_pct": 100 * float((result.order[:, :3] == truth[:, None]).any(axis=1).mean()),
        "top5_pct": 100 * float((result.order == truth[:, None]).any(axis=1).mean()),
        "ms_wav": result.milliseconds / result.n,
    }
    for name, group in [("high", HIGH), ("low", LOW), *((s, s) for s in "IKQGO")]:
        mask = np.isin(speakers, list(group))
        row[f"{name}_correct"] = int(ok[mask].sum())
        row[f"{name}_total"] = int(mask.sum())
    nondecrease = 0
    for group in groups:
        select = np.isin(speakers, list(group))
        if not select.any():
            continue
        correct = int(ok[select].sum())
        row[f"{group}_correct"] = correct
        row[f"{group}_total"] = int(select.sum())
        row[f"{group}_pct"] = 100 * float(ok[select].mean())
        nondecrease += correct >= baseline_ok[select].sum()
    high = np.isin(speakers, list(HIGH))
    row["folds_nondecrease"] = int(nondecrease)
    row["high_net"] = int(ok[high].sum() - baseline_ok[high].sum())
    row["compliance"] = compliance
    row["gate"] = bool(compliance and row["net"] > 0 and nondecrease >= 3 and row["high_net"] >= -1)
    return row


def compliance_check(paths, bundle):
    """Kiểm tra đủ 40 WAV, bốn người nói và ba hoán vị, đổi cả thư mục lẫn tên tệp."""
    by_speaker = {}
    for path in sorted(paths):
        by_speaker.setdefault(path.parent, []).append(path)
    if len(by_speaker) < 4 or sum(map(len, by_speaker.values())) < 40:
        raise ValueError("Compliance cần ít nhất 40 WAV của ít nhất 4 người nói.")
    # Xen kẽ thư mục để bộ kiểm tra không vô tình chỉ phủ một người nói.
    waves = []
    for i in range(max(map(len, by_speaker.values()))):
        for group in by_speaker.values():
            if len(group) > i:
                waves.append(group[i])
                if len(waves) == 40:
                    break
        if len(waves) == 40:
            break

    max_error = 0.0
    with threadpool_limits(limits=1):
        alone = {path: predict_one(path, bundle) for path in waves}

        def compare(path, scores, mode):
            nonlocal max_error
            expected = alone[path]
            error = float(np.max(np.abs(expected - scores)))
            max_error = max(max_error, error)
            if not np.isfinite(error) or error > 1e-6 or expected.argmax() != scores.argmax():
                raise RuntimeError(f"Compliance lỗi ở {mode}, WAV {path}, sai số {error:.9g}.")

        for seed in (42, 43, 44):
            shuffled = np.random.default_rng(seed).permutation(len(waves))
            for i in shuffled:
                path = waves[i]
                compare(path, predict_one(path, bundle), f"shuffle {seed}")
        with TemporaryDirectory(prefix="bai4-si-") as directory:
            for path in waves:
                folder = Path(directory) / uuid4().hex
                folder.mkdir()
                copied = folder / f"{uuid4().hex}.wav"
                shutil.copyfile(path, copied)
                compare(path, predict_one(copied, bundle), "đổi tên và thư mục")
    return {"passed": True, "wav_count": len(waves), "speaker_count": len({p.parent for p in waves}),
            "seeds": [42, 43, 44], "max_abs_error": max_error}


def label_path(test_dir, configured=None):
    if configured is not None:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy LABEL_DOCX tại {path}.")
        return path
    for directory in (test_dir, test_dir.parent, HERE, LOCAL_DATA, SHARED_DATA):
        for filename in ("TextLabels.docx", "label.docx", "Label.docx"):
            path = directory / filename
            if path.is_file():
                return path
    raise FileNotFoundError("Hãy đặt LABEL_DOCX đến tệp Word nhãn của thầy.")


def predict_files(paths, bundle, test_dir, directory):
    paths = tuple(paths)
    rows, times = [], []
    with threadpool_limits(limits=1):
        for path in paths:
            start = perf_counter()
            order = rank(predict_one(path, bundle))
            times.append((perf_counter() - start) * 1000)
            rows.append({"file": path.relative_to(test_dir).as_posix(),
                         "predicted_id": f"{order[0]:02d}", "predicted_label": bundle["labels"][order[0]],
                         "top5_ids": " ".join(f"{x:02d}" for x in order), "ms": times[-1]})
    if not rows:
        raise ValueError("Cần ít nhất một WAV để xuất dự đoán.")
    atomic_write(directory / "predictions.csv", lambda path: write_csv(path, rows))
    return rows


def grade_predictions(test_dir, directory, rows, labels, configured_docx=None):
    docx = label_path(test_dir, configured_docx)
    reference_labels = read_text_labels(docx)

    def canonical(text):
        return normalize("NFC", text).casefold().strip()

    by_word = {canonical(word): i for i, word in labels.items()}
    if len(by_word) != len(labels) or set(map(canonical, reference_labels.values())) != set(by_word):
        raise ValueError(f"52 nhãn trong {docx} không khớp bộ từ của model.")
    paths = [Path(row["file"]) for row in rows]
    parsed = [filename_label(path) for path in paths]
    reference = [(speaker, by_word[canonical(reference_labels[code])]) for speaker, code in parsed]
    predicted = [int(row["predicted_id"]) for row in rows]
    matrix = export_evaluation(directory, paths, reference, predicted, labels, "test")
    summary = {"accuracy_pct": float(100 * np.trace(matrix) / matrix.sum()), "correct": int(np.trace(matrix)),
               "total": int(matrix.sum()), "label_docx": str(docx),
               "label_sha256": sha256(docx.read_bytes()).hexdigest(),
               "ms_wav": float(np.mean([row["ms"] for row in rows]))}
    write_json(directory / "test_summary.json", summary)
    return matrix, summary

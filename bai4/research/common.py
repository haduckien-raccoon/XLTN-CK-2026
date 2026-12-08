"""Paths, provenance and atomic writers shared by the research commands."""

import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path, PurePosixPath
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BAI4 = HERE.parent
LEGACY = BAI4 / "kien"
sys.path.insert(0, str(LEGACY))

from word_audio import find_text_labels, training_records  # noqa: E402
from word_v12 import _atomic_file as atomic_file, _save as save_model, _write_json as write_json  # noqa: E402

DEFAULT_OUTPUT = BAI4 / "outputs" / "research"
FEATURE_LIBS = ("librosa", "numpy", "scipy", "scikit-learn", "numba", "soundfile", "soxr")
MODEL_LIBS = ("hmmlearn", "joblib", "threadpoolctl")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def versions(names):
    return {name: version(name) for name in names}


def dataset_manifest(train_dir):
    labels = find_text_labels(train_dir)
    files = [
        {"file": path.relative_to(train_dir).as_posix(), "speaker": speaker,
         "word_id": word, "sha256": digest(path)}
        for path, speaker, word in training_records(train_dir)
    ]
    return labels, {"text_labels_sha256": digest(labels), "files": files}


def inference_part(part):
    """Expose grouping and features without revealing labels encoded in WAV names."""
    files = tuple((PurePosixPath(filename).parent / f"clip-{i:04d}.wav").as_posix()
                  for i, filename in enumerate(part["file"]))
    # The existing V12 cache reader uses only the length of word_id to unpack features.
    return {"file": files, "speaker": part["speaker"].copy(), "features": part["features"],
            "word_id": np.full(len(files), -1)}


def write_csv(path, rows, columns=None):
    if columns is None:
        columns = list(rows[0])

    def write(staged):
        with staged.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    atomic_file(path, write)


def write_npz(path, **arrays):
    def write(staged):
        with staged.open("wb") as handle:
            np.savez_compressed(handle, **arrays)

    atomic_file(path, write)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

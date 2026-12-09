"""Quy ước dữ liệu, cấu hình và lưu kết quả SI v14."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
BAI4 = HERE.parent
KIEN = BAI4 / "kien"
if str(KIEN) not in sys.path:
    sys.path.insert(0, str(KIEN))

from word_audio import FeatureConfig, LOCAL_DATA, SHARED_DATA, TRAIN_DIR, WORD_IDS
from word_feature_cache import VALIDATION_SPEAKERS
from word_hmm import EMConfig, SEED
from word_v10 import Trial

OUTPUT_DIR = HERE / "outputs" / "si_v14"
MODEL_PATH = BAI4 / "outputs" / "si_final" / "model.joblib"
TEST_DIR = LOCAL_DATA / "test"
HIGH = "ABCDEFHLPT"
LOW = "GIJKMNOQRS"
OUTER = ("AFGN", "BHIO", "CLJQ", "DPKR", "ETMS")
TRIAL = Trial("R3", 2, "split")
EM = EMConfig(60, 0.05)


@dataclass(frozen=True)
class Frontend:
    audio: FeatureConfig = FeatureConfig(adaptive_vad=True)
    vad: str = "adaptive"
    fmin_hz: int = 0
    cmn: float = 0.5
    mean_target: bool = False


@dataclass(frozen=True)
class Augment:
    speeds: tuple[float, ...] = (0.9, 1.1)
    noise_db: tuple[int, ...] = (20,)
    low_noise_db: tuple[int, ...] = ()


@dataclass(frozen=True)
class Config:
    frontend: Frontend = Frontend()
    augment: Augment = Augment()
    sat: str = "off"
    tau: float = 1.0
    top_k: int = 3
    map_iterations: int = 1
    bank_tau: int = 0
    vtln_weight: float = 0.0
    mmi: bool = False


BASELINE = Config()


def balanced_groups(speakers):
    rng = np.random.default_rng(SEED)
    high = rng.permutation(sorted(set(speakers) & set(HIGH)))
    low = rng.permutation(sorted(set(speakers) & set(LOW)))
    if len(high) != len(low) or len(high) % 2 or len(high) + len(low) != len(speakers):
        raise ValueError("Cần hai nhóm F0 cân bằng và chia được từng cặp.")
    return tuple("".join(sorted([*high[i:i + 2], *low[i:i + 2]])) for i in range(0, len(high), 2))


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def source_manifest():
    paths = sorted(HERE.glob("si_*.py")) + sorted(KIEN.glob("word_*.py"))
    paths.append(BAI4 / "eda_outputs" / "eda_summary.json")
    return {
        "sources": {p.relative_to(BAI4).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths},
        "versions": {name: version(name) for name in ("numpy", "scipy", "librosa", "scikit-learn", "hmmlearn", "joblib")},
    }


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        staged = Path(file.name)
    try:
        write(staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda p: p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"))


def write_bundle(path, value):
    atomic_write(path, lambda p: joblib.dump(value, p, compress=0))

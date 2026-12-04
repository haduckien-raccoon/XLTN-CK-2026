"""Đọc tập nguyên âm và trích chuỗi MFCC cho Bài 3."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

LABELS = ("a", "e", "i", "o", "u")
FEATURE_DIMS = (13, 26, 39)
TRAIN_SPLIT = "NguyenAmHuanLuyen-16k"
TEST_SPLIT = "NguyenAmKiemThu-16k"


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16_000
    frame_length: int = 400
    hop_length: int = 160
    n_fft: int = 512
    n_mels: int = 40
    trim_db: float = 30.0
    delta_width: int = 9


@dataclass(frozen=True)
class Recording:
    path: Path
    speaker: str
    label: str


def dataset_dir(split: str) -> Path:
    """Tìm tập dữ liệu theo hai cách bố trí có trong dự án."""
    shared = Path("../data") / split
    if shared.is_dir():
        return shared
    return Path("Dataset_vowels") / split


def wav_paths(directory: Path) -> list[Path]:
    paths = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav"
    )
    if not paths:
        raise FileNotFoundError(f"Không tìm thấy WAV trong {directory}")
    return paths


def labeled_recordings(directory: Path, paths: list[Path]) -> list[Recording]:
    """Đọc nhãn tên tệp và kiểm tra đủ một tệp mỗi nguyên âm cho từng người."""
    recordings = []
    coverage = defaultdict(Counter)
    for path in paths:
        label = path.stem.lower()
        parts = path.relative_to(directory).parts
        if len(parts) != 2 or label not in LABELS:
            raise ValueError(f"Cần cấu trúc <mã người nói>/<a|e|i|o|u>.wav tại {path}")
        speaker = parts[0]
        recordings.append(Recording(path, speaker, label))
        coverage[speaker][label] += 1

    expected = Counter(dict.fromkeys(LABELS, 1))
    for speaker, counts in coverage.items():
        if counts != expected:
            raise ValueError(f"{directory}: số tệp theo nguyên âm của {speaker}: {dict(counts)}")
    return recordings


def extract_features(path: Path, config: FeatureConfig) -> np.ndarray:
    """Trả về ma trận (số khung, 39), theo thứ tự MFCC, Δ, ΔΔ."""
    samples, _ = librosa.load(path, sr=config.sample_rate, mono=True)
    if not samples.size or not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError(f"WAV rỗng, im lặng hoặc chứa giá trị không hợp lệ: {path}")

    signal, _ = librosa.effects.trim(
        samples, top_db=config.trim_db, frame_length=config.frame_length,
        hop_length=config.hop_length,
    )
    if len(signal) < config.frame_length:
        signal = np.pad(signal, (0, config.frame_length - len(signal)))

    mfcc = librosa.feature.mfcc(
        y=signal, sr=config.sample_rate, n_mfcc=FEATURE_DIMS[0], n_mels=config.n_mels,
        n_fft=config.n_fft, win_length=config.frame_length, hop_length=config.hop_length,
        window="hamming",
    )
    # Lặp giá trị biên khi chuỗi ngắn hơn cửa sổ tính đạo hàm.
    delta = librosa.feature.delta(mfcc, width=config.delta_width, order=1, mode="nearest")
    delta2 = librosa.feature.delta(mfcc, width=config.delta_width, order=2, mode="nearest")
    return np.ascontiguousarray(np.concatenate((mfcc, delta, delta2)).T, dtype=np.float64)

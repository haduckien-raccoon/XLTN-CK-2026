"""Đọc dữ liệu Bài 4 và trích chuỗi MFCC dùng chung cho train và test."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import librosa
import numpy as np
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parent
BAI4_DIR = HERE.parent
SHARED_DATA = BAI4_DIR.parent / "data" / "bai4"
LOCAL_DATA = BAI4_DIR / "Dataset_NhanDangTuRoiRac"
TRAIN_DIR = next(
    (root / "train" for root in (SHARED_DATA, LOCAL_DATA) if (root / "train").is_dir()),
    SHARED_DATA / "train",
)
TEST_DIR = SHARED_DATA / "test"
OUTPUT_DIR = HERE / "outputs"
SPEAKERS = tuple("ABCDEFGHIJKLMNOPQRST")
WORD_IDS = tuple(range(1, 53))
N_MFCC = 39


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16_000
    frame_length: int = 400
    hop_length: int = 160
    n_fft: int = 512
    n_mels: int = 40
    trim_db: float = 30.0
    margin_ms: int = 30
    pre_emphasis: float = 0.97
    delta_width: int = 9
    adaptive_vad: bool = False
    vad_edge_ms: int = 150
    vad_on_db: float = 12.0
    vad_off_db: float = 7.0
    vad_gap_ms: int = 120
    vad_min_on_ms: int = 30
    use_log_energy: bool = False
    wcmn_strength: float = 0.0


@dataclass(frozen=True)
class Segmentation:
    total_samples: int
    v0_start: int
    v0_stop: int
    start: int
    stop: int
    used_fallback: bool


def find_text_labels(train_dir: Path) -> Path:
    for directory in (train_dir, train_dir.parent, LOCAL_DATA):
        candidate = directory / "TextLabels.docx"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Không tìm thấy TextLabels.docx cho {train_dir}")


def read_text_labels(path: Path) -> dict[int, str]:
    """Đọc các cặp VC001, Chủ... trong các ô của bảng Word."""
    with ZipFile(path) as doc:
        root = ET.fromstring(doc.read("word/document.xml"))
    paragraphs = [
        "".join(node.text or "" for node in p.findall(".//{*}t")).strip()
        for p in root.findall(".//{*}p")
    ]
    entries = [p for p in paragraphs if p]
    labels = {}
    for key, word in zip(entries, entries[1:]):
        match = re.fullmatch(r"VC(\d{3})", key)
        if match:
            word_id = int(match[1])
            if word_id in labels or re.fullmatch(r"VC\d{3}", word):
                raise ValueError(f"Mã thiếu nhãn hoặc lặp trong {path}: {key}")
            labels[word_id] = word
    if set(labels) != set(WORD_IDS) or len(set(labels.values())) != len(WORD_IDS):
        raise ValueError(f"Cần 52 mã VC001–VC052 với 52 nhãn riêng biệt trong {path}")
    return {word_id: labels[word_id] for word_id in WORD_IDS}


def wav_paths(directory: Path) -> list[Path]:
    paths = sorted(
        p for p in directory.rglob("*")
        if p.is_file()
        and p.suffix.lower() == ".wav"
        and all(not part.startswith(".") and part != "__MACOSX"
                for part in p.relative_to(directory).parts)
    )
    if not paths:
        raise FileNotFoundError(f"Không tìm thấy tệp WAV trong {directory}")
    return paths


def filename_label(path: Path) -> tuple[str, int]:
    match = re.fullmatch(r"([A-Za-z][A-Za-z0-9]*)(\d{2})", path.stem)
    if match is None or int(match[2]) not in WORD_IDS:
        raise ValueError(f"Cần tên WAV gồm mã người nói và mã từ 01–52, ví dụ A01.wav: {path}")
    return match[1].upper(), int(match[2])


def training_records(directory: Path) -> list[tuple[Path, str, int]]:
    records = [(path, *filename_label(path)) for path in wav_paths(directory)]
    for path, speaker, _ in records:
        if path.parent.name.upper() != speaker:
            raise ValueError(f"Mã người nói trong tên WAV và thư mục phải khớp: {path}")
    found = Counter((speaker, word) for _, speaker, word in records)
    expected = Counter((speaker, word) for speaker in SPEAKERS for word in WORD_IDS)
    if found != expected:
        missing = list((expected - found).elements())
        extra = list((found - expected).elements())
        raise ValueError(f"Cần đủ 20 × 52 WAV. Thiếu {missing[:10]}, dư {extra[:10]}.")
    return records


def _adaptive_bounds(samples: np.ndarray, config: FeatureConfig) -> tuple[int, int] | None:
    """Tìm vùng tiếng nói bằng nền nhiễu hai đầu và hai ngưỡng RMS."""
    rms = librosa.feature.rms(y=samples, frame_length=config.frame_length,
                              hop_length=config.hop_length)[0]
    db = median_filter(20 * np.log10(np.maximum(rms, 1e-8)), size=5, mode="nearest")
    frames_per_ms = config.sample_rate / (1000 * config.hop_length)
    edge = min(round(config.vad_edge_ms * frames_per_ms), len(db) // 4)
    if edge < 2:
        return None

    # Phân vị thấp giảm ảnh hưởng của tiếng nói lấn vào đoạn ước lượng nền.
    left, right = np.percentile(np.stack((db[:edge], db[-edge:])), 35, axis=1)
    noise_floor = np.linspace(left, right, len(db))
    peak = np.percentile(db, 95)
    high = np.maximum(noise_floor + config.vad_on_db, peak - 22.0)
    low = np.maximum(noise_floor + config.vad_off_db, peak - 30.0)

    # Ghép vùng vượt ngưỡng thấp nếu khoảng ngắt ngắn. Mỗi vùng phải
    # có đủ khung vượt ngưỡng cao để tránh chọn các xung nhiễu riêng lẻ.
    weak = np.flatnonzero(db >= low)
    max_gap = round(config.vad_gap_ms * frames_per_ms)
    min_strong = max(1, round(config.vad_min_on_ms * frames_per_ms))
    regions = np.split(weak, np.flatnonzero(np.diff(weak) > max_gap + 1) + 1)
    candidates = []
    for region in regions:
        if not region.size:
            continue
        start, stop = int(region[0]), int(region[-1]) + 1
        excess = db[start:stop] - high[start:stop]
        if np.count_nonzero(excess >= 0) >= min_strong:
            candidates.append((float(np.maximum(excess, 0).sum()), start, stop))
    if not candidates:
        return None
    _, start, stop = max(candidates)
    return start * config.hop_length, stop * config.hop_length


def _frame_log_energy(signal: np.ndarray, config: FeatureConfig) -> np.ndarray:
    """Đo log công suất trên khung 25 ms, cùng tâm và bước với MFCC."""
    rms = librosa.feature.rms(
        y=signal, frame_length=config.frame_length, hop_length=config.hop_length,
    )[0]
    power = rms**2
    floor = max(float(power.max()) * 1e-6, 1e-10)
    return np.log(np.maximum(power, floor))


def _apply_weighted_cmn(cepstra: np.ndarray, strength: float) -> None:
    """Trừ một phần trung bình có trọng số trên C1–C12 của một WAV."""
    changes = np.linalg.norm(np.diff(cepstra, axis=1, prepend=cepstra[:, :1]), axis=0)
    scale = changes.max()
    weights = 1.0 + 2.0 * changes / scale if scale > 0 else np.ones_like(changes)
    mean = np.average(cepstra, axis=1, weights=weights)
    cepstra -= strength * mean[:, None]


def read_waveform(path: Path, config: FeatureConfig) -> np.ndarray:
    """Đọc WAV mono ở tần số lấy mẫu của cấu hình."""
    samples, _ = librosa.load(path, sr=config.sample_rate, mono=True)
    return samples


def prepare_waveform(waveform: np.ndarray, config: FeatureConfig, source="waveform"):
    """Cắt tiếng nói, chuẩn hóa biên độ và tiền nhấn trên cùng một tín hiệu."""
    samples = np.array(waveform, dtype=np.float32, copy=True)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError(f"WAV rỗng hoặc có giá trị không hợp lệ: {source}")
    samples -= samples.mean()
    if not np.any(samples):
        raise ValueError(f"WAV im lặng: {source}")

    _, (v0_start, v0_stop) = librosa.effects.trim(
        samples, top_db=config.trim_db,
        frame_length=config.frame_length, hop_length=config.hop_length,
    )
    adaptive = _adaptive_bounds(samples, config) if config.adaptive_vad else None
    start, stop = adaptive if adaptive is not None else (v0_start, v0_stop)
    margin = config.sample_rate * config.margin_ms // 1000
    start, stop = max(0, start - margin), min(len(samples), stop + margin)
    segmentation = Segmentation(
        len(samples), max(0, v0_start - margin), min(len(samples), v0_stop + margin),
        start, stop, config.adaptive_vad and adaptive is None,
    )
    normalized = samples[start:stop]
    normalized /= np.max(np.abs(normalized))
    signal = librosa.effects.preemphasis(normalized, coef=config.pre_emphasis)
    pad = max(0, config.n_fft - len(signal))
    if pad:
        signal = np.pad(signal, (0, pad))
        normalized = np.pad(normalized, (0, pad))
    return signal, normalized, segmentation


def complete_mfcc(mfcc: np.ndarray, normalized: np.ndarray, config: FeatureConfig, source):
    """Dùng cùng các bước hậu xử lý cho MFCC thường và MFCC đã uốn tần số."""
    if config.use_log_energy:
        mfcc[0] = _frame_log_energy(normalized, config)
    if config.wcmn_strength:
        _apply_weighted_cmn(mfcc[1:], config.wcmn_strength)

    delta = librosa.feature.delta(mfcc, width=config.delta_width, mode="nearest")
    delta2 = librosa.feature.delta(mfcc, width=config.delta_width, order=2, mode="nearest")
    features = np.ascontiguousarray(np.concatenate((mfcc, delta, delta2)).T, dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError(f"MFCC không hữu hạn: {source}")
    return features


def extract_waveform_features(waveform: np.ndarray, config: FeatureConfig, source="waveform"):
    """Trích MFCC và biên cắt từ một tín hiệu mono đã lấy mẫu đúng tần số."""
    signal, normalized, segmentation = prepare_waveform(waveform, config, source)
    mfcc = librosa.feature.mfcc(
        y=signal, sr=config.sample_rate, n_mfcc=13, n_mels=config.n_mels,
        n_fft=config.n_fft, win_length=config.frame_length,
        hop_length=config.hop_length, window="hamming",
    )
    features = complete_mfcc(mfcc, normalized, config, source)
    return features, segmentation


def extract_features_with_segmentation(path: Path, config: FeatureConfig):
    """Trích MFCC 39 chiều và trả về biên cắt theo mẫu tín hiệu."""
    return extract_waveform_features(read_waveform(path, config), config, path)


def extract_features(path: Path, config: FeatureConfig) -> np.ndarray:
    """Trả về ma trận (số khung, 39) theo thứ tự MFCC, Δ, ΔΔ."""
    features, _ = extract_features_with_segmentation(path, config)
    return features

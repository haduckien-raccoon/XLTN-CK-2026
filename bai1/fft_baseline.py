"""Các bước dùng chung để phân đoạn và trích phổ FFT cho Bài 1."""

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import wavfile

LABELS = ("a", "e", "i", "o", "u")
N_FFT_VALUES = (512, 1024, 2048)
SAMPLE_RATE = 16_000
FRAME_MS = 25
HOP_MS = 10
MIN_INTERNAL_SILENCE_MS = 300
FRAME_LENGTH = SAMPLE_RATE * FRAME_MS // 1_000
HOP_LENGTH = SAMPLE_RATE * HOP_MS // 1_000
# Mức giữa hai cụm năng lượng quan sát trong histogram của tập train (eda.ipynb).
STE_THRESHOLD_DB = -18.0
RMS_EPSILON = 1e-12
OUTPUT_DIR = Path("outputs")


@dataclass(frozen=True)
class VowelRegion:
    start: int
    stop: int
    candidates: int

    @property
    def middle(self):
        length = self.stop - self.start
        return self.start + length // 3, self.start + 2 * length // 3


def dataset_dir(name: str) -> Path:
    """Ưu tiên bố trí chung trong ARCHITECTURE.MD, rồi dùng bản có sẵn."""
    shared_dir = Path("../data") / name
    if shared_dir.is_dir():
        return shared_dir
    return Path("Dataset_vowels") / name


def wav_paths(directory: Path) -> list[Path]:
    paths = sorted(path for path in directory.rglob("*")
                   if path.is_file() and path.suffix.lower() == ".wav")
    if not paths:
        raise FileNotFoundError(f"Không tìm thấy tệp WAV trong {directory}")
    return paths


def recording_identity(path: Path) -> tuple[str, str]:
    speaker, label = path.parent.name, path.stem.lower()
    if label not in LABELS:
        raise ValueError(f"Nhãn nguyên âm không hợp lệ trong tên tệp {path}")
    return speaker, label


def read_wav(path: Path) -> tuple[int, np.ndarray]:
    with warnings.catch_warnings():
        # Một số WAV có chunk metadata ngoài header và dữ liệu PCM.
        warnings.filterwarnings("ignore", r"Chunk \(non-data\) not understood, skipping it\.",
                                category=wavfile.WavFileWarning)
        sample_rate, pcm = wavfile.read(path)
    return sample_rate, pcm


def pcm_to_float(path: Path, sample_rate: int, pcm: np.ndarray) -> np.ndarray:
    if sample_rate != SAMPLE_RATE or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError(f"Cần WAV mono PCM 16 bit, 16 kHz tại {path}")
    if pcm.size == 0:
        raise ValueError(f"WAV rỗng tại {path}")
    # Đổi đơn vị PCM sang [-1, 1) bằng cùng một hệ số cho mọi tệp.
    return pcm.astype(np.float64) / 32768.0


def load_signal(path: Path) -> np.ndarray:
    return pcm_to_float(path, *read_wav(path))


def frames(samples: np.ndarray) -> np.ndarray:
    """Lấy các khung đầy đủ, hoặc bù 0 nếu toàn vùng ngắn hơn một khung."""
    if samples.size < FRAME_LENGTH:
        samples = np.pad(samples, (0, FRAME_LENGTH - samples.size))
    return sliding_window_view(samples, FRAME_LENGTH)[::HOP_LENGTH]


def short_time_energy_db(signal_frames: np.ndarray) -> np.ndarray:
    energy = np.sum(signal_frames ** 2, axis=1)
    return 10 * np.log10(np.maximum(energy, np.finfo(float).tiny))


def detect_vowel(ste_db: np.ndarray, sample_count: int, threshold_db: float) -> VowelRegion:
    """Giữ vùng trên ngưỡng dài nhất sau khi nối các khoảng nghỉ ngắn."""
    active = np.flatnonzero(ste_db >= threshold_db)
    if active.size == 0:
        raise ValueError("Không có khung vượt ngưỡng STE")

    # Chỉ gộp khoảng nghỉ nội bộ dưới 300 ms. Khoảng lặng ở hai đầu
    # vẫn được cắt theo khung vượt ngưỡng đầu và cuối của vùng đã chọn.
    silence_samples = SAMPLE_RATE * MIN_INTERNAL_SILENCE_MS // 1_000
    gaps = np.diff(active) * HOP_LENGTH - FRAME_LENGTH
    groups = np.split(active, 1 + np.flatnonzero(gaps >= silence_samples))
    longest = max(groups, key=lambda group: group[-1] - group[0])
    return VowelRegion(
        start=int(longest[0]) * HOP_LENGTH,
        stop=min(sample_count, int(longest[-1]) * HOP_LENGTH + FRAME_LENGTH),
        candidates=len(groups),
    )


def segment_vowel(signal: np.ndarray, threshold_db: float) -> VowelRegion:
    return detect_vowel(short_time_energy_db(frames(signal)), signal.size, threshold_db)


def fft_magnitudes(
    signal_frames: np.ndarray, n_fft: int, *, window: np.ndarray | None = None
) -> np.ndarray:
    if window is None:
        window = np.hamming(FRAME_LENGTH)
    windowed = signal_frames * window
    return np.abs(np.fft.fft(windowed, n=n_fft, axis=1))


def recording_vectors(
    signal: np.ndarray,
    threshold_db: float,
    *,
    window: np.ndarray | None = None,
    normalize_rms: bool = False,
) -> tuple[VowelRegion, dict]:
    region = segment_vowel(signal, threshold_db)
    middle_start, middle_stop = region.middle
    middle = signal[middle_start:middle_stop]
    if normalize_rms:
        rms = np.sqrt(np.mean(middle**2))
        middle = middle / (rms + RMS_EPSILON)
    stable_frames = frames(middle)
    vectors = {
        n_fft: fft_magnitudes(stable_frames, n_fft, window=window).mean(axis=0)
        for n_fft in N_FFT_VALUES
    }
    return region, vectors

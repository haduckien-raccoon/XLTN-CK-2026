"""Bài 4 (phần của Nhi) · Hàm dùng chung cho train.ipynb và test.ipynb.

Nhận dạng 52 từ rời rạc KHÔNG phụ thuộc người nói bằng MFCC + GMM-HMM.

Nguyên tắc speaker-independent được giữ trong toàn bộ module:
- Tên thư mục người nói CHỈ dùng để chia train/validation/test theo nhóm người nói
  (GroupKFold / giữ riêng người nói). Không có đặc trưng, chuẩn hoá hay mô hình nào
  dùng nhãn người nói.
- Mọi chuẩn hoá đặc trưng (CMN/CMVN) tính trên từng utterance; StandardScaler toàn cục
  chỉ fit trên khung của tập huấn luyện.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import warnings
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from zipfile import ZipFile

import joblib
import librosa
import numpy as np
from hmmlearn.base import ConvergenceMonitor
from hmmlearn.hmm import GMMHMM
from scipy.fft import dct
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Đường dẫn tương đối (tính từ vị trí file này)
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent              # bai4/nhi
BAI4_DIR = HERE.parent                               # bai4
REPO_DIR = BAI4_DIR.parent
OUT_DIR = HERE / "outputs"
CACHE_DIR = OUT_DIR / "cache"
FIG_DIR = OUT_DIR / "figures"
MODEL_DIR = OUT_DIR / "models"
HYPERPARAM_CSV = HERE / "hyperparams_nhi.csv"

# hmmlearn in cảnh báo "Degenerate mixture covariance" qua logging; sàn min_covar đã xử lý
logging.getLogger("hmmlearn").setLevel(logging.ERROR)
# log(0) khi một thành phần Gauss có trọng số 0 -> -inf (hợp lệ, chỉ là cảnh báo)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="hmmlearn")

_TRAIN_CANDIDATES = (
    REPO_DIR / "data" / "bai4" / "train",            # quy ước ARCHITECTURE.MD
    BAI4_DIR / "Dataset_NhanDangTuRoiRac" / "train",  # bản dữ liệu đang có trong repo
)
TRAIN_DIR = next((p for p in _TRAIN_CANDIDATES if p.is_dir()), _TRAIN_CANDIDATES[-1])
EXAM_TEST_DIR = REPO_DIR / "data" / "bai4" / "test"  # tập thầy phát ở buổi thi

SEED = 42
WORD_IDS = tuple(range(1, 53))

# Nhóm F0 (giọng cao / giọng trầm) lấy từ EDA chung của nhóm
# (bai4/eda_outputs/eda_summary.json). CHỈ dùng để chia test có cân bằng giọng,
# không đưa vào mô hình.
_F0_FALLBACK = {"high": list("ABCDEFHLPT"), "low": list("GIJKMNOQRS")}


def ensure_dirs() -> None:
    for d in (OUT_DIR, CACHE_DIR, FIG_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = SEED) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)


# ----------------------------------------------------------------------------
# Dữ liệu và nhãn
# ----------------------------------------------------------------------------
def find_text_labels(train_dir: Path = TRAIN_DIR) -> Path:
    for d in (train_dir, train_dir.parent, BAI4_DIR / "Dataset_NhanDangTuRoiRac"):
        p = d / "TextLabels.docx"
        if p.is_file():
            return p
    raise FileNotFoundError("Không tìm thấy TextLabels.docx")


def read_text_labels(path: Path | None = None) -> dict[int, str]:
    """Đọc cặp (VC001, Chủ), ... từ bảng Word của thầy."""
    path = path or find_text_labels()
    with ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    paras = ["".join(t.text or "" for t in p.iter() if t.tag.endswith("}t")).strip()
             for p in root.iter() if p.tag.endswith("}p")]
    paras = [p for p in paras if p]
    labels = {}
    for key, word in zip(paras, paras[1:]):
        m = re.fullmatch(r"VC(\d{3})", key)
        if m and not re.fullmatch(r"VC\d{3}", word):
            labels[int(m[1])] = word
    if set(labels) != set(WORD_IDS):
        raise ValueError("TextLabels.docx phải có đủ VC001–VC052")
    return {k: labels[k] for k in WORD_IDS}


def parse_name(path: Path) -> tuple[str, int]:
    """'A01.wav' -> ('A', 1). Hai chữ số cuối là mã từ."""
    m = re.fullmatch(r"([A-Za-z][A-Za-z0-9]*?)(\d{2})", path.stem)
    if m is None or int(m[2]) not in WORD_IDS:
        raise ValueError(f"Tên WAV không đúng dạng <người nói><mã từ 01-52>: {path}")
    return m[1].upper(), int(m[2])


def list_wavs(directory: Path) -> list[Path]:
    paths = sorted(p for p in Path(directory).rglob("*")
                   if p.is_file() and p.suffix.lower() == ".wav"
                   and not any(part.startswith(".") or part == "__MACOSX"
                               for part in p.relative_to(directory).parts))
    if not paths:
        raise FileNotFoundError(f"Không có WAV trong {directory}")
    return paths


def load_corpus(directory: Path = TRAIN_DIR) -> dict:
    """Trả về dict: paths, speakers (CHỈ để chia nhóm), word_ids."""
    paths = list_wavs(directory)
    spk, wid = zip(*(parse_name(p) for p in paths))
    return {"paths": paths, "speakers": np.array(spk), "word_ids": np.array(wid)}


def f0_groups() -> dict[str, list[str]]:
    p = BAI4_DIR / "eda_outputs" / "eda_summary.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))["data"]
        return {"high": d["speakers_high_f0"], "low": d["speakers_low_f0"]}
    except Exception:
        return _F0_FALLBACK


def split_test_speakers(seed: int = SEED, n_per_group: int = 2) -> list[str]:
    """Chọn ngẫu nhiên (seed cố định) 2 người giọng cao + 2 người giọng trầm làm test nội bộ."""
    g = f0_groups()
    rng = np.random.default_rng(seed)
    pick = (rng.choice(sorted(g["high"]), n_per_group, replace=False).tolist()
            + rng.choice(sorted(g["low"]), n_per_group, replace=False).tolist())
    return sorted(pick)


def speaker_folds(speakers: np.ndarray, n_splits: int = 4, seed: int = SEED):
    """GroupKFold theo người nói (leave-speakers-out). Trả list (train_idx, val_idx)."""
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(gkf.split(np.zeros(len(speakers)), groups=speakers))


# ----------------------------------------------------------------------------
# Cấu hình đặc trưng
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatCfg:
    sr: int = 16000
    frame_ms: float = 25.0      # độ dài khung
    hop_ms: float = 10.0        # bước dịch khung
    n_mels: int = 40
    n_mfcc: int = 13            # số hệ số tĩnh, gồm C0
    n_deltas: int = 2           # 0: tĩnh, 1: +Δ, 2: +Δ+ΔΔ
    delta_width: int = 9
    pre_emph: float = 0.97
    vad: str = "trim"           # 'trim' (ngưỡng so với đỉnh) | 'rs' (năng lượng + ZCR) | 'none'
    top_db: float = 30.0        # ngưỡng của 'trim'
    margin_ms: float = 30.0     # chừa thêm hai đầu đoạn nói
    norm: str = "none"          # 'none' | 'cmn' | 'cmvn' (theo TỪNG utterance)

    @property
    def win(self) -> int:
        return int(round(self.sr * self.frame_ms / 1000))

    @property
    def hop(self) -> int:
        return int(round(self.sr * self.hop_ms / 1000))

    @property
    def n_fft(self) -> int:
        return int(max(512, 2 ** int(np.ceil(np.log2(self.win)))))

    @property
    def dim(self) -> int:
        return self.n_mfcc * (1 + self.n_deltas)

    def key(self) -> str:
        return hashlib.md5(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]


@dataclass(frozen=True)
class AugCfg:
    """Tăng cường dữ liệu CHỈ cho tập huấn luyện."""
    warp_alphas: tuple = ()          # hệ số uốn trục tần số (spectral warping), mỗi α là 1 bản sao
    specaug_copies: int = 0          # số bản sao che phổ (SpecAugment / AugMult)
    freq_masks: int = 2
    freq_width: int = 6              # tối đa số dải Mel bị che mỗi mặt nạ
    time_masks: int = 2
    time_width: int = 6              # tối đa số khung bị che mỗi mặt nạ
    mult_low: float = 0.0            # hệ số nhân AugMult cho vùng bị che (so với trung bình dải)
    mult_high: float = 0.5

    def key(self) -> str:
        return hashlib.md5(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]

    @property
    def n_copies(self) -> int:
        return len(self.warp_alphas) + self.specaug_copies


# ----------------------------------------------------------------------------
# Tiền xử lý tín hiệu
# ----------------------------------------------------------------------------
def load_wav(path: Path, sr: int = 16000) -> np.ndarray:
    """Đọc WAV, chuyển mono và resample về sr."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError(f"WAV rỗng/không hợp lệ: {path}")
    return y.astype(np.float64)


def remove_dc(y: np.ndarray) -> np.ndarray:
    return y - y.mean()


def peak_normalize(y: np.ndarray) -> np.ndarray:
    m = np.max(np.abs(y))
    return y / m if m > 0 else y


def pre_emphasis(y: np.ndarray, coef: float) -> np.ndarray:
    if coef <= 0:
        return y
    return np.append(y[0], y[1:] - coef * y[:-1])


def frame_energy_zcr(y: np.ndarray, win: int, hop: int):
    """Năng lượng ngắn hạn (dB) và tỉ lệ qua điểm 0 theo khung (căn giữa như librosa)."""
    rms = librosa.feature.rms(y=y, frame_length=win, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=win, hop_length=hop)[0]
    return 20 * np.log10(np.maximum(rms, 1e-8)), zcr


def vad_rabiner_sambur(y: np.ndarray, sr: int, win: int, hop: int,
                       itl_db: float = 6.0, itu_db: float = 14.0, zc_k: float = 2.0,
                       max_zc_ext_ms: float = 150.0):
    """Endpoint detection kiểu Rabiner–Sambur (năng lượng 2 ngưỡng + ZCR).

    - Nền nhiễu ước lượng từ 10% khung có năng lượng thấp nhất của CHÍNH file đó
      (không cần giả định đầu file là lặng).
    - Ngưỡng dưới ITL = nền + itl_db, ngưỡng trên ITU = nền + itu_db (không vượt đỉnh-10 dB).
    - Tìm vùng vượt ITU, nới ra hai bên tới khi năng lượng rơi dưới ITL; sau đó nới thêm
      tối đa max_zc_ext_ms nếu ZCR cao (phụ âm xát /s/, /x/, /h/ năng lượng thấp).
    Trả (start_sample, stop_sample).
    """
    e, z = frame_energy_zcr(y, win, hop)
    n = len(e)
    order = np.sort(e)
    noise = order[: max(1, n // 10)].mean()
    peak = order[-1]
    itu = min(noise + itu_db, peak - 10.0)
    itl = min(noise + itl_db, itu - 3.0)
    above = np.flatnonzero(e >= itu)
    if above.size == 0:
        return 0, len(y)
    s, t = above[0], above[-1]
    while s > 0 and e[s - 1] >= itl:
        s -= 1
    while t < n - 1 and e[t + 1] >= itl:
        t += 1
    zc_noise = z[np.argsort(e)[: max(1, n // 10)]]
    izct = zc_noise.mean() + zc_k * zc_noise.std()
    ext = int(round(max_zc_ext_ms / 1000 * sr / hop))
    lo = max(0, s - ext)
    cand = np.flatnonzero(z[lo:s] >= izct)
    if cand.size >= 3:
        s = lo + cand[0]
    hi = min(n, t + 1 + ext)
    cand = np.flatnonzero(z[t + 1:hi] >= izct)
    if cand.size >= 3:
        t = t + 1 + cand[-1]
    return int(s * hop), int(min(len(y), (t + 1) * hop))


def detect_speech(y: np.ndarray, cfg: FeatCfg) -> tuple[int, int]:
    """Biên đoạn tiếng nói (mẫu), đã cộng margin."""
    if cfg.vad == "none":
        return 0, len(y)
    if cfg.vad == "trim":
        _, (s, t) = librosa.effects.trim(y, top_db=cfg.top_db, frame_length=cfg.win,
                                         hop_length=cfg.hop)
    elif cfg.vad == "rs":
        s, t = vad_rabiner_sambur(y, cfg.sr, cfg.win, cfg.hop)
    else:
        raise ValueError(cfg.vad)
    m = int(cfg.sr * cfg.margin_ms / 1000)
    s, t = max(0, s - m), min(len(y), t + m)
    if t - s < cfg.win * 3:            # đoạn quá ngắn -> giữ cả file
        return 0, len(y)
    return int(s), int(t)


def preprocess(y: np.ndarray, cfg: FeatCfg):
    """DC removal -> VAD -> chuẩn hoá biên độ -> pre-emphasis.
    Trả (tín hiệu đã xử lý, (start, stop))."""
    y = remove_dc(y)
    s, t = detect_speech(y, cfg)
    seg = peak_normalize(y[s:t])
    seg = pre_emphasis(seg, cfg.pre_emph)
    if len(seg) < cfg.n_fft:
        seg = np.pad(seg, (0, cfg.n_fft - len(seg)))
    return seg, (s, t)


# ----------------------------------------------------------------------------
# Trích đặc trưng MFCC (+ tăng cường trong miền phổ)
# ----------------------------------------------------------------------------
def power_spectrogram(sig: np.ndarray, cfg: FeatCfg) -> np.ndarray:
    S = np.abs(librosa.stft(sig, n_fft=cfg.n_fft, hop_length=cfg.hop, win_length=cfg.win,
                            window="hamming", center=True)) ** 2
    return S


def warp_spectrum(S: np.ndarray, alpha: float, sr: int, f_hi_ratio: float = 0.85) -> np.ndarray:
    """Uốn trục tần số tuyến tính từng đoạn (spectral warping).

    Tần số f ở phổ mới lấy từ tần số nguồn g(f): g(f) = f/α khi f <= f0, đoạn còn lại
    nối tuyến tính để Nyquist giữ nguyên. α > 1 kéo formant lên (giọng 'ngắn' ống thanh
    quản hơn), α < 1 kéo xuống.
    """
    if alpha == 1.0:
        return S
    nyq = sr / 2
    freqs = np.linspace(0, nyq, S.shape[0])
    f0 = f_hi_ratio * nyq * min(alpha, 1.0)
    src = np.where(freqs <= f0, freqs / alpha,
                   f0 / alpha + (freqs - f0) * (nyq - f0 / alpha) / (nyq - f0))
    idx = src / nyq * (S.shape[0] - 1)
    lo = np.clip(np.floor(idx).astype(int), 0, S.shape[0] - 1)
    hi = np.clip(lo + 1, 0, S.shape[0] - 1)
    w = (idx - lo)[:, None]
    return (1 - w) * S[lo] + w * S[hi]


_MEL_CACHE: dict = {}


def _mel_fb(cfg: FeatCfg) -> np.ndarray:
    k = (cfg.sr, cfg.n_fft, cfg.n_mels)
    if k not in _MEL_CACHE:
        _MEL_CACHE[k] = librosa.filters.mel(sr=cfg.sr, n_fft=cfg.n_fft, n_mels=cfg.n_mels)
    return _MEL_CACHE[k]


def log_mel(S: np.ndarray, cfg: FeatCfg) -> np.ndarray:
    return librosa.power_to_db(_mel_fb(cfg) @ S)          # (n_mels, T)


def spec_mask_augmult(L: np.ndarray, aug: AugCfg, rng: np.random.Generator) -> np.ndarray:
    """Che phổ kiểu SpecAugment nhưng theo AugMult (Damania et al., 2022):
    vùng bị che KHÔNG gán 0 mà kéo về trung bình dải theo hệ số m ~ U(mult_low, mult_high).
    (Trong miền log-Mel, giá trị 0 không phải 'lặng' nên gán 0 sẽ tạo phổ giả.)"""
    L = L.copy()
    mu = L.mean(axis=1, keepdims=True)
    n_mels, T = L.shape
    m = rng.uniform(aug.mult_low, aug.mult_high)
    for _ in range(aug.freq_masks):
        f = rng.integers(0, aug.freq_width + 1)
        if f:
            f0 = rng.integers(0, n_mels - f + 1)
            L[f0:f0 + f] = mu[f0:f0 + f] + m * (L[f0:f0 + f] - mu[f0:f0 + f])
    for _ in range(aug.time_masks):
        t = rng.integers(0, min(aug.time_width, max(1, T // 5)) + 1)
        if t:
            t0 = rng.integers(0, T - t + 1)
            L[:, t0:t0 + t] = mu + m * (L[:, t0:t0 + t] - mu)
    return L


def mfcc_from_logmel(L: np.ndarray, cfg: FeatCfg) -> np.ndarray:
    """DCT-II (ortho) giống librosa.feature.mfcc, rồi thêm Δ, ΔΔ và chuẩn hoá utterance.
    Trả ma trận (T, dim)."""
    C = dct(L, axis=0, type=2, norm="ortho")[: cfg.n_mfcc]
    parts = [C]
    w = min(cfg.delta_width, C.shape[1] if C.shape[1] % 2 else C.shape[1] - 1)
    w = max(3, w)
    for order in range(1, cfg.n_deltas + 1):
        parts.append(librosa.feature.delta(C, width=w, order=order, mode="nearest"))
    X = np.concatenate(parts).T.astype(np.float64)
    return normalize_utt(X, cfg.norm)


def normalize_utt(X: np.ndarray, mode: str) -> np.ndarray:
    """CMN / CMVN theo TỪNG utterance (không dùng thông tin người nói)."""
    if mode == "none":
        return X
    X = X - X.mean(axis=0, keepdims=True)
    if mode == "cmvn":
        X = X / np.maximum(X.std(axis=0, keepdims=True), 1e-6)
    elif mode != "cmn":
        raise ValueError(mode)
    return X


def extract_features(path: Path, cfg: FeatCfg) -> np.ndarray:
    y = load_wav(path, cfg.sr)
    sig, _ = preprocess(y, cfg)
    return mfcc_from_logmel(log_mel(power_spectrogram(sig, cfg), cfg), cfg)


def extract_with_aug(path: Path, cfg: FeatCfg, aug: AugCfg, seed: int) -> list[np.ndarray]:
    """Các bản sao tăng cường của MỘT file huấn luyện (không gồm bản gốc)."""
    y = load_wav(path, cfg.sr)
    sig, _ = preprocess(y, cfg)
    S = power_spectrogram(sig, cfg)
    out = []
    for a in aug.warp_alphas:
        out.append(mfcc_from_logmel(log_mel(warp_spectrum(S, a, cfg.sr), cfg), cfg))
    rng = np.random.default_rng(seed)
    L = log_mel(S, cfg)
    for _ in range(aug.specaug_copies):
        out.append(mfcc_from_logmel(spec_mask_augmult(L, aug, rng), cfg))
    return out


def _file_seed(path: Path) -> int:
    return int(hashlib.md5(Path(path).name.encode()).hexdigest()[:8], 16) ^ SEED


def features_for(paths, cfg: FeatCfg, n_jobs: int = 8, cache: bool = True, tag: str = ""):
    """Trích đặc trưng cho danh sách file, có cache đĩa theo cấu hình."""
    ensure_dirs()
    names = "|".join(str(Path(p).relative_to(BAI4_DIR.parent)) if Path(p).is_relative_to(BAI4_DIR.parent)
                     else str(p) for p in paths)
    h = hashlib.md5((cfg.key() + names).encode()).hexdigest()[:12]
    fp = CACHE_DIR / f"feat_{tag}{h}.joblib"
    if cache and fp.exists():
        return joblib.load(fp)
    feats = joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(extract_features)(p, cfg) for p in paths)
    if cache:
        joblib.dump(feats, fp)
    return feats


def aug_features_for(paths, cfg: FeatCfg, aug: AugCfg, n_jobs: int = 8, cache: bool = True):
    """List (theo file) các list bản sao tăng cường."""
    ensure_dirs()
    names = "|".join(Path(p).name + Path(p).parent.name for p in paths)
    h = hashlib.md5((cfg.key() + aug.key() + names).encode()).hexdigest()[:12]
    fp = CACHE_DIR / f"aug_{h}.joblib"
    if cache and fp.exists():
        return joblib.load(fp)
    feats = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(extract_with_aug)(p, cfg, aug, _file_seed(p)) for p in paths)
    if cache:
        joblib.dump(feats, fp)
    return feats


# ----------------------------------------------------------------------------
# GMM-HMM trái -> phải
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class HMMCfg:
    n_states: int = 7
    n_mix: int = 3
    cov_type: str = "diag"
    n_iter: int = 30
    tol: float = 0.1
    p_stay: float = 0.8          # xác suất ở lại khởi tạo
    min_covar: float = 1e-3
    states_by_word: tuple = ()   # ((word_id, S), ...) nếu số trạng thái khác nhau theo từ

    def states_for(self, word: int) -> int:
        d = dict(self.states_by_word)
        return int(d.get(word, self.n_states))

    def key(self) -> str:
        return hashlib.md5(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]


class FullHistoryMonitor(ConvergenceMonitor):
    """Giữ toàn bộ log-likelihood qua các vòng EM (mặc định hmmlearn chỉ giữ 2 giá trị)."""

    def _reset(self):
        super()._reset()
        self.history = deque()
        self.full = []

    def report(self, log_prob):
        super().report(log_prob)
        self.full.append(float(log_prob))


class SafeGMMHMM(GMMHMM):
    """GMMHMM có bảo vệ số học: nếu sau bước M một trạng thái/thành phần không còn khung
    nào gán vào (occupancy = 0 -> 0/0 = NaN), giữ lại tham số của vòng trước cho phần đó
    thay vì để NaN lan ra làm hỏng cả mô hình."""

    def _do_mstep(self, stats):
        old = {k: getattr(self, k).copy() for k in ("transmat_", "weights_", "means_", "covars_")}
        super()._do_mstep(stats)
        t = self.transmat_
        bad = ~np.isfinite(t).all(axis=1) | ~np.isclose(t.sum(axis=1), 1.0)
        t[bad] = old["transmat_"][bad]
        w = self.weights_
        badw = ~np.isfinite(w).all(axis=1)
        w[badw] = old["weights_"][badw]
        for k in ("means_", "covars_"):
            a = getattr(self, k)
            badk = ~np.isfinite(a.reshape(a.shape[0], a.shape[1], -1)).all(axis=2)
            a[badk] = old[k][badk]
        if self.covariance_type == "diag":
            np.maximum(self.covars_, self.min_covar, out=self.covars_)


def fit_word_hmm(seqs: list[np.ndarray], n_states: int, cfg: HMMCfg, seed: int = SEED) -> GMMHMM:
    """Huấn luyện GMM-HMM trái->phải cho một từ.

    Khởi tạo: chia đều mỗi chuỗi thành n_states đoạn theo thời gian; mỗi trạng thái khởi
    tạo GMM bằng KMeans trên các khung của đoạn tương ứng. Bắt đầu ở trạng thái 0,
    chỉ được ở lại hoặc sang trạng thái kế tiếp, trạng thái cuối hấp thụ.
    """
    n_states = int(min(n_states, min(len(s) for s in seqs)))
    D = seqs[0].shape[1]
    M = cfg.n_mix
    model = SafeGMMHMM(n_components=n_states, n_mix=M, covariance_type=cfg.cov_type,
                   min_covar=cfg.min_covar, n_iter=cfg.n_iter, tol=cfg.tol,
                   random_state=seed, init_params="", params="tmcw", implementation="log")
    model.monitor_ = FullHistoryMonitor(cfg.tol, cfg.n_iter, False)
    start = np.zeros(n_states)
    start[0] = 1.0
    trans = np.diag(np.full(n_states, cfg.p_stay)) + np.diag(np.full(n_states - 1, 1 - cfg.p_stay), 1)
    trans[-1, -1] = 1.0
    segs = [np.array_split(s, n_states) for s in seqs]
    means = np.zeros((n_states, M, D))
    covs = np.zeros((n_states, M, D)) if cfg.cov_type == "diag" else np.zeros((n_states, M, D, D))
    for k in range(n_states):
        X = np.concatenate([sg[k] for sg in segs])
        var = np.maximum(X.var(axis=0), 1e-2)
        if M == 1 or len(X) < M * 2:
            c = np.repeat(X.mean(axis=0, keepdims=True), M, axis=0)
        else:
            c = KMeans(n_clusters=M, n_init=3, random_state=seed).fit(X).cluster_centers_
        means[k] = c
        covs[k] = var if cfg.cov_type == "diag" else np.diag(var)
    model.startprob_ = start
    model.transmat_ = trans
    model.means_ = means
    model.covars_ = covs
    model.weights_ = np.full((n_states, M), 1.0 / M)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(np.concatenate(seqs), [len(s) for s in seqs])
    return model


def score_many(model: GMMHMM, seqs: list[np.ndarray]) -> np.ndarray:
    """log P(X | λ) (thuật toán forward) cho từng chuỗi."""
    out = np.empty(len(seqs))
    for i, s in enumerate(seqs):
        try:
            out[i] = model.score(s)
        except Exception:
            out[i] = -np.inf
    out[~np.isfinite(out)] = -1e12
    return out


def n_free_params(model: GMMHMM) -> int:
    """Số tham số tự do của GMM-HMM trái->phải (dùng cho BIC)."""
    S, M = model.n_components, model.n_mix
    D = model.means_.shape[-1]
    cov = S * M * D if model.covariance_type == "diag" else S * M * D * (D + 1) // 2
    return S * M * D + cov + S * (M - 1) + (S - 1)


@dataclass
class Recognizer:
    """52 HMM + scaler toàn cục (fit trên train)."""
    scaler: StandardScaler
    models: dict
    feat_cfg: FeatCfg
    hmm_cfg: HMMCfg
    aug_cfg: AugCfg = field(default_factory=AugCfg)

    def scores(self, feats: list[np.ndarray]) -> np.ndarray:
        Z = [self.scaler.transform(f) for f in feats]
        return np.stack([score_many(self.models[w], Z) for w in WORD_IDS], axis=1)

    def predict(self, feats):
        return np.array(WORD_IDS)[self.scores(feats).argmax(axis=1)]


def _fit_one(word, seqs, n_states, hcfg, eval_seqs):
    m = fit_word_hmm(seqs, n_states, hcfg)
    sc = score_many(m, eval_seqs) if eval_seqs is not None else None
    return word, m, sc


def train_recognizer(feats, word_ids, fcfg: FeatCfg, hcfg: HMMCfg, aug_feats=None,
                     aug_cfg: AugCfg = AugCfg(), n_jobs: int = 8) -> Recognizer:
    """Huấn luyện 52 HMM. aug_feats (nếu có): list theo file các bản sao tăng cường."""
    train = list(feats)
    labels = list(word_ids)
    if aug_feats is not None:
        for copies, w in zip(aug_feats, word_ids):
            train.extend(copies)
            labels.extend([w] * len(copies))
    scaler = StandardScaler().fit(np.concatenate(train))
    Z = [scaler.transform(f) for f in train]
    labels = np.array(labels)
    res = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_fit_one)(w, [Z[i] for i in np.flatnonzero(labels == w)],
                                 hcfg.states_for(w), hcfg, None) for w in WORD_IDS)
    return Recognizer(scaler, {w: m for w, m, _ in res}, fcfg, hcfg, aug_cfg)


# ----------------------------------------------------------------------------
# Kiểm định chéo theo người nói (có cache kết quả)
# ----------------------------------------------------------------------------
def cv_scores(feats, word_ids, folds, hcfg: HMMCfg, aug_feats=None, n_jobs: int = 10,
              cache_key: str | None = None, force: bool = False):
    """Điểm log-likelihood ngoài fold (N x 52) và thời gian/EM của từng mô hình.

    Mỗi fold: fit scaler trên khung train (gồm bản tăng cường của người train), fit 52 HMM,
    chấm 208 WAV validation của người nói chưa thấy. Song song theo (fold, từ).
    """
    ensure_dirs()
    fp = CACHE_DIR / f"cv_{cache_key}.joblib" if cache_key else None
    if fp is not None and fp.exists() and not force:
        return joblib.load(fp)
    word_ids = np.asarray(word_ids)
    N = len(feats)
    scores = np.full((N, len(WORD_IDS)), np.nan)
    fold_of = np.zeros(N, dtype=int)
    jobs, meta = [], []
    for k, (tr, va) in enumerate(folds):
        fold_of[va] = k
        tr_seqs = [feats[i] for i in tr]
        tr_lab = list(word_ids[tr])
        if aug_feats is not None:
            for i in tr:
                tr_seqs.extend(aug_feats[i])
                tr_lab.extend([word_ids[i]] * len(aug_feats[i]))
        tr_lab = np.array(tr_lab)
        scaler = StandardScaler().fit(np.concatenate(tr_seqs))
        Ztr = [scaler.transform(s) for s in tr_seqs]
        Zva = [scaler.transform(feats[i]) for i in va]
        for w in WORD_IDS:
            jobs.append(joblib.delayed(_fit_one)(
                w, [Ztr[i] for i in np.flatnonzero(tr_lab == w)], hcfg.states_for(w), hcfg, Zva))
            meta.append((k, va))
    res = joblib.Parallel(n_jobs=n_jobs)(jobs)
    em = {}
    for (k, va), (w, m, sc) in zip(meta, res):
        scores[va, w - 1] = sc
        em[(k, w)] = {"history": list(getattr(m.monitor_, "full", [])),
                      "n_iter": int(m.monitor_.iter), "n_states": int(m.n_components)}
    out = {"scores": scores, "fold": fold_of, "em": em}
    if fp is not None:
        joblib.dump(out, fp)
    return out


def accuracy_from_scores(scores, word_ids) -> float:
    pred = np.array(WORD_IDS)[np.asarray(scores).argmax(axis=1)]
    return float((pred == np.asarray(word_ids)).mean())


def summarize_cv(res, word_ids, name: str = "") -> dict:
    pred = np.array(WORD_IDS)[res["scores"].argmax(axis=1)]
    correct = pred == np.asarray(word_ids)
    row = {"cau_hinh": name, "dung": int(correct.sum()), "tong": int(len(correct)),
           "acc_pct": 100 * correct.mean()}
    folds = sorted(set(res["fold"]))
    accs = [100 * correct[res["fold"] == k].mean() for k in folds]
    for k, a in zip(folds, accs):
        row[f"fold{k + 1}_pct"] = a
    row["std_fold"] = float(np.std(accs))
    return row


def mcnemar(correct_a, correct_b) -> tuple[int, int, float]:
    """Kiểm định McNemar chính xác (2 phía) cho 2 hệ trên cùng tập WAV."""
    from scipy.stats import binomtest
    a = np.asarray(correct_a, bool)
    b = np.asarray(correct_b, bool)
    n01 = int((~a & b).sum())   # A sai, B đúng
    n10 = int((a & ~b).sum())   # A đúng, B sai
    p = 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue
    return n01, n10, float(p)


# ----------------------------------------------------------------------------
# Lưu / nạp mô hình và siêu tham số
# ----------------------------------------------------------------------------
def save_recognizer(rec: Recognizer, path: Path, labels: dict, extra: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"labels": labels, "scaler": rec.scaler, "models": rec.models,
                 "feat_cfg": asdict(rec.feat_cfg), "hmm_cfg": asdict(rec.hmm_cfg),
                 "aug_cfg": asdict(rec.aug_cfg), "extra": extra or {}}, path, compress=3)


def load_recognizer(path: Path, feat_cfg: FeatCfg | None = None) -> tuple[Recognizer, dict, dict]:
    """Nạp gói mô hình. feat_cfg (đọc từ CSV) được kiểm tra khớp với cấu hình lúc huấn luyện."""
    b = joblib.load(path)
    fc = FeatCfg(**b["feat_cfg"])
    if feat_cfg is not None and feat_cfg != fc:
        raise ValueError(f"Cấu hình đặc trưng trong CSV khác mô hình {path.name}:\n{feat_cfg}\n{fc}")
    hc = dict(b["hmm_cfg"])
    hc["states_by_word"] = tuple(tuple(x) for x in hc.get("states_by_word", ()))
    ac = dict(b["aug_cfg"])
    ac["warp_alphas"] = tuple(ac.get("warp_alphas", ()))
    rec = Recognizer(b["scaler"], b["models"], fc, HMMCfg(**hc), AugCfg(**ac))
    return rec, b["labels"], b.get("extra", {})


FEAT_FIELDS = {f: type(getattr(FeatCfg(), f)) for f in FeatCfg.__dataclass_fields__}
HMM_FIELDS = {f: type(getattr(HMMCfg(), f)) for f in HMMCfg.__dataclass_fields__}


def write_hyperparams(rows: list[dict], path: Path = HYPERPARAM_CSV):
    """rows: dict(cau_hinh, nhom, tham_so, gia_tri, chon_o)."""
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cau_hinh", "nhom", "tham_so", "gia_tri", "chon_o"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def cfg_rows(stage: str, fcfg: FeatCfg, hcfg: HMMCfg, chon_o: dict, aug: AugCfg | None = None):
    rows = []
    for k, v in asdict(fcfg).items():
        rows.append({"cau_hinh": stage, "nhom": "feature", "tham_so": k, "gia_tri": json.dumps(v),
                     "chon_o": chon_o.get(k, "baseline")})
    for k, v in asdict(hcfg).items():
        rows.append({"cau_hinh": stage, "nhom": "hmm", "tham_so": k, "gia_tri": json.dumps(v),
                     "chon_o": chon_o.get(k, "baseline")})
    if aug is not None:
        for k, v in asdict(aug).items():
            rows.append({"cau_hinh": stage, "nhom": "aug", "tham_so": k, "gia_tri": json.dumps(v),
                         "chon_o": chon_o.get(k, "baseline")})
    return rows


def read_hyperparams(path: Path = HYPERPARAM_CSV) -> dict:
    """Đọc CSV -> {cau_hinh: {'feature': FeatCfg, 'hmm': HMMCfg, 'aug': AugCfg, 'post': {...}}}."""
    import csv
    raw: dict = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["cau_hinh"], {}).setdefault(r["nhom"], {})[r["tham_so"]] = json.loads(r["gia_tri"])
    out = {}
    for stage, groups in raw.items():
        d = {}
        if "feature" in groups:
            d["feature"] = FeatCfg(**groups["feature"])
        if "hmm" in groups:
            h = dict(groups["hmm"])
            h["states_by_word"] = tuple(tuple(x) for x in h.get("states_by_word", []))
            d["hmm"] = HMMCfg(**h)
        if "aug" in groups:
            a = dict(groups["aug"])
            a["warp_alphas"] = tuple(a.get("warp_alphas", []))
            d["aug"] = AugCfg(**a)
        for g, v in groups.items():
            if g not in ("feature", "hmm", "aug"):
                d[g] = v
        out[stage] = d
    return out


# ----------------------------------------------------------------------------
# Chọn số trạng thái theo BIC cho từng từ
# ----------------------------------------------------------------------------
def bic_select(seqs, candidates, hcfg: HMMCfg, penalty: float = 1.0):
    """Fit HMM với từng số trạng thái S ứng viên, trả (S tốt nhất, model, bảng BIC).

    BIC(S) = -2 log L + penalty * k(S) * ln(N_khung)  — nhỏ hơn là tốt hơn.
    """
    X = np.concatenate(seqs)
    lengths = [len(s) for s in seqs]
    N = len(X)
    rows, best = [], None
    for S in candidates:
        m = fit_word_hmm(seqs, S, hcfg)
        ll = float(m.score(X, lengths))
        k = n_free_params(m)
        bic = -2 * ll + penalty * k * np.log(N)
        rows.append({"S": int(m.n_components), "logL": ll, "k": k, "BIC": bic})
        if best is None or bic < best[0]:
            best = (bic, int(m.n_components), m)
    return best[1], best[2], rows


def _fit_bic(word, seqs, candidates, hcfg, penalty, eval_seqs):
    S, m, rows = bic_select(seqs, candidates, hcfg, penalty)
    sc = score_many(m, eval_seqs) if eval_seqs is not None else None
    return word, S, m, sc, rows


def cv_scores_bic(feats, word_ids, folds, hcfg: HMMCfg, candidates, penalty=1.0, aug_feats=None,
                  n_jobs: int = 10, cache_key: str | None = None, force: bool = False):
    """Như cv_scores nhưng số trạng thái của từng từ được chọn bằng BIC TRONG mỗi fold
    (chỉ nhìn dữ liệu train của fold đó)."""
    ensure_dirs()
    fp = CACHE_DIR / f"cvbic_{cache_key}.joblib" if cache_key else None
    if fp is not None and fp.exists() and not force:
        return joblib.load(fp)
    word_ids = np.asarray(word_ids)
    N = len(feats)
    scores = np.full((N, len(WORD_IDS)), np.nan)
    fold_of = np.zeros(N, dtype=int)
    jobs, meta = [], []
    for k, (tr, va) in enumerate(folds):
        fold_of[va] = k
        tr_seqs = [feats[i] for i in tr]
        tr_lab = list(word_ids[tr])
        if aug_feats is not None:
            for i in tr:
                tr_seqs.extend(aug_feats[i])
                tr_lab.extend([word_ids[i]] * len(aug_feats[i]))
        tr_lab = np.array(tr_lab)
        scaler = StandardScaler().fit(np.concatenate(tr_seqs))
        Ztr = [scaler.transform(s) for s in tr_seqs]
        Zva = [scaler.transform(feats[i]) for i in va]
        for w in WORD_IDS:
            jobs.append(joblib.delayed(_fit_bic)(
                w, [Ztr[i] for i in np.flatnonzero(tr_lab == w)], candidates, hcfg, penalty, Zva))
            meta.append((k, va))
    res = joblib.Parallel(n_jobs=n_jobs)(jobs)
    chosen, curves = {}, {}
    for (k, va), (w, S, m, sc, rows) in zip(meta, res):
        scores[va, w - 1] = sc
        chosen[(k, w)] = S
        curves[(k, w)] = rows
    out = {"scores": scores, "fold": fold_of, "chosen": chosen, "bic": curves}
    if fp is not None:
        joblib.dump(out, fp)
    return out


# ----------------------------------------------------------------------------
# Quản lý thí nghiệm kiểm định chéo
# ----------------------------------------------------------------------------
class Experiment:
    """Gom dữ liệu dev + fold theo người nói; chạy và lưu kết quả từng cấu hình."""

    def __init__(self, paths, word_ids, groups, folds, n_jobs=10, force=False):
        self.paths, self.y, self.groups, self.folds = list(paths), np.asarray(word_ids), np.asarray(groups), folds
        self.n_jobs, self.force = n_jobs, force
        self.results: dict = {}
        sig = "|".join(",".join(sorted(set(self.groups[va]))) for _, va in folds)
        self.fold_sig = hashlib.md5(sig.encode()).hexdigest()[:8]

    def feats(self, fcfg: FeatCfg):
        return features_for(self.paths, fcfg, n_jobs=self.n_jobs)

    def aug(self, fcfg: FeatCfg, aug: AugCfg | None):
        if aug is None or aug.n_copies == 0:
            return None
        return aug_features_for(self.paths, fcfg, aug, n_jobs=self.n_jobs)

    def run(self, name, fcfg: FeatCfg, hcfg: HMMCfg, aug: AugCfg | None = None, verbose=True):
        t0 = __import__("time").time()
        F = self.feats(fcfg)
        A = self.aug(fcfg, aug)
        key = f"{fcfg.key()}_{hcfg.key()}_{aug.key() if aug else 'noaug'}_{self.fold_sig}"
        res = cv_scores(F, self.y, self.folds, hcfg, aug_feats=A, n_jobs=self.n_jobs,
                        cache_key=key, force=self.force)
        return self._store(name, res, fcfg, hcfg, aug, t0, verbose)

    def run_bic(self, name, fcfg: FeatCfg, hcfg: HMMCfg, candidates, penalty=1.0,
                aug: AugCfg | None = None, verbose=True):
        t0 = __import__("time").time()
        F = self.feats(fcfg)
        A = self.aug(fcfg, aug)
        key = (f"{fcfg.key()}_{hcfg.key()}_{aug.key() if aug else 'noaug'}_{self.fold_sig}"
               f"_{'-'.join(map(str, candidates))}_{penalty}")
        res = cv_scores_bic(F, self.y, self.folds, hcfg, candidates, penalty, aug_feats=A,
                            n_jobs=self.n_jobs, cache_key=key, force=self.force)
        return self._store(name, res, fcfg, hcfg, aug, t0, verbose)

    def _store(self, name, res, fcfg, hcfg, aug, t0, verbose):
        row = summarize_cv(res, self.y, name)
        row["giay"] = round(__import__("time").time() - t0, 1)
        self.results[name] = {"res": res, "feat": fcfg, "hmm": hcfg, "aug": aug, "row": row}
        if verbose:
            print(f"{name:<28s} acc = {row['acc_pct']:.2f}% ({row['dung']}/{row['tong']})  "
                  f"[{row['giay']} s]", flush=True)
        return res

    def correct(self, name):
        s = self.results[name]["res"]["scores"]
        return np.array(WORD_IDS)[s.argmax(axis=1)] == self.y

    def pred(self, name):
        return np.array(WORD_IDS)[self.results[name]["res"]["scores"].argmax(axis=1)]

    def table(self, names=None):
        import pandas as pd
        names = names or list(self.results)
        df = pd.DataFrame([self.results[n]["row"] for n in names]).set_index("cau_hinh").round(2)
        return df.drop(columns=["giay"], errors="ignore")


# ----------------------------------------------------------------------------
# Thống kê tín hiệu cho EDA (chỉ mô tả, không dùng làm đặc trưng)
# ----------------------------------------------------------------------------
def eda_stats(path: Path, cfg: FeatCfg) -> dict:
    y = remove_dc(load_wav(path, cfg.sr))
    s, t = detect_speech(y, cfg)
    s_rs, t_rs = detect_speech(y, replace(cfg, vad="rs"))
    speech = y[s:t]
    noise = np.concatenate([y[:s], y[t:]])
    p_sp = float(np.mean(speech ** 2))
    p_no = float(np.mean(noise ** 2)) if len(noise) > cfg.sr * 0.05 else np.nan
    sig, _ = preprocess(y, cfg)
    S = power_spectrogram(sig, cfg)
    L = log_mel(S, cfg)
    return {"dur_s": len(y) / cfg.sr, "speech_s": (t - s) / cfg.sr, "lead_s": s / cfg.sr,
            "trail_s": (len(y) - t) / cfg.sr, "speech_rs_s": (t_rs - s_rs) / cfg.sr,
            "start_diff_ms": 1000 * (s_rs - s) / cfg.sr, "stop_diff_ms": 1000 * (t_rs - t) / cfg.sr,
            "rms_db": 10 * np.log10(p_sp + 1e-12),
            "snr_db": 10 * np.log10(p_sp / p_no) if p_no and np.isfinite(p_no) and p_no > 0 else np.nan,
            "ltas": L.mean(axis=1)}

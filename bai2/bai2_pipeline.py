"""
bai2_pipeline.py — Bài 2: nhận dạng nguyên âm không phụ thuộc người nói bằng MFCC (+ K-means).

Mô-đun dùng chung cho train.ipynb và test.ipynb. Các bước theo đúng thứ tự trong notebook:

    0. Tiền xử lý dữ liệu      : liệt kê tệp, đọc WAV (mono, 16 kHz), kiểm tra thuộc tính audio.
    0b. Feature extraction     : khung Hamming + 13 hệ số MFCC (librosa), luôn tính thêm c13 để dùng cho cải tiến.
    1. Speech segments detection: phân đoạn nguyên âm / khoảng lặng (vowel_segmentation.py) + bản đơn giản để so sánh.
    2. Vector đặc trưng        : 1/3 giữa vùng nguyên âm -> trung bình M khung -> trung bình theo người nói.
    3. So khớp                  : khoảng cách Euclid nhỏ nhất tới 5 mẫu (hoặc 5×K tâm).
    4. Nâng cao                 : K-means (K = 2..5) trên khung MFCC vùng ổn định của từng nguyên âm.
    5. Cải tiến                 : B1 (bỏ c0) và B7 (sliding template, độ lệch người nói có prior).
    Post processing             : bảng độ chính xác, ma trận nhầm lẫn có highlight, McNemar, xuất tệp.

Chỉ cần đặt tệp này cạnh vowel_segmentation.py và hai notebook.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.spatial.distance import cdist
from scipy.stats import binomtest
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold

from vowel_segmentation import (
    SPLITS, VOWELS, VADConfig, extract_features, frame_edges, histogram_threshold,
    read_audio, segment_signal, true_runs,
)

DEFAULT_DATA_DIR = Path("/media/thaonhi/D/MyUni/sem7/SpeechProcessing/XLTN-CK-2026/bai2/Dataset_vowels")
VOWEL_COLORS = {"a": "#d62728", "e": "#ff7f0e", "i": "#2ca02c", "o": "#1f77b4", "u": "#9467bd"}
K_LIST = (2, 3, 4, 5)          # các K của phần nâng cao
ALL_K = (1, *K_LIST)           # K = 1: cấu hình cơ sở (1 vector trung bình / nguyên âm)
SEEDS = (42, 7, 19, 73, 101)   # seed K-means (giống lần chạy trước)
MAIN_SEED = 42
SEG_COLUMNS = ["t_start", "t_end", "vowel_dur", "mid_start", "mid_end", "n_segments", "status", "T_energy_db"]


def dataset_dir() -> Path:
    """Thư mục chứa NguyenAmHuanLuyen-16k và NguyenAmKiemThu-16k (đổi bằng biến môi trường VOWEL_DATA_DIR)."""
    return Path(os.environ.get("VOWEL_DATA_DIR", DEFAULT_DATA_DIR))


# ============================================================
# Cấu hình
# ============================================================
@dataclass
class PreprocessConfig:
    target_sr: int = 16000      # MFCC dùng bộ lọc Mel phụ thuộc Fs -> mọi tệp phải cùng 16 kHz
    remove_dc: bool = False     # EDA cho thấy DC không đáng kể -> giữ nguyên như baseline
    # KHÔNG chuẩn hoá biên độ: VAD tự đặt ngưỡng theo từng tệp; ảnh hưởng âm lượng lên c0 xử lý ở phần cải tiến.


@dataclass
class MFCCConfig:
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    n_fft: int = 512
    n_mels: int = 40
    n_mfcc: int = 13
    window: str = "hamming"
    fmin: float = 0.0
    fmax: float | None = None

    def lengths(self, sr):
        win = int(round(self.frame_ms * sr / 1000))
        hop = int(round(self.hop_ms * sr / 1000))
        return win, hop, max(self.n_fft, win)


@dataclass
class PipelineConfig:
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    mfcc: MFCCConfig = field(default_factory=MFCCConfig)
    segmenter: str = "improved"   # "improved" (vowel_segmentation v4) | "simple" (1 ngưỡng, Chapter 6)
    n_folds: int = 4
    seeds: tuple = SEEDS
    kmeans_n_init: int = 10

    def to_dict(self):
        d = asdict(self)
        d["seeds"] = list(self.seeds)
        return d

    def to_json(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        known_vad = set(VADConfig.__dataclass_fields__)
        return cls(
            preprocess=PreprocessConfig(**d["preprocess"]),
            vad=VADConfig(**{k: v for k, v in d["vad"].items() if k in known_vad}),
            mfcc=MFCCConfig(**d["mfcc"]),
            segmenter=d.get("segmenter", "improved"),
            n_folds=int(d.get("n_folds", 4)),
            seeds=tuple(d.get("seeds", SEEDS)),
            kmeans_n_init=int(d.get("kmeans_n_init", 10)),
        )


# ============================================================
# 0. Tiền xử lý dữ liệu
# ============================================================
def list_split(data_dir, split) -> pd.DataFrame:
    """Liệt kê tệp WAV của 1 tập: người nói = tên thư mục, nhãn = tên tệp (a.wav ...), giới = ký tự thứ 3 của mã."""
    root = Path(data_dir) / SPLITS[split]
    if not root.is_dir():
        raise FileNotFoundError(f"Không thấy thư mục {root}. Đặt VOWEL_DATA_DIR hoặc sửa DEFAULT_DATA_DIR.")
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() != ".wav":
            continue
        stem = p.stem.strip().lower()
        vowel = stem[0] if stem[:1] in VOWELS and (len(stem) == 1 or not stem[1].isalpha()) else None
        spk = p.parent.name
        rows.append(dict(split=split, speaker=spk, vowel=vowel, gender=spk[2:3].upper() if len(spk) > 2 else "?",
                         file=f"{spk}/{p.name}", path=str(p)))
    df = pd.DataFrame(rows)
    bad = df[df.vowel.isna()]
    if len(bad):
        raise ValueError(f"Không đọc được nhãn từ tên tệp: {bad.file.tolist()[:5]}")
    return df


def check_coverage(files: pd.DataFrame) -> pd.DataFrame:
    """Bảng người nói × nguyên âm; báo lỗi nếu thiếu/trùng."""
    cov = pd.crosstab(files.speaker, files.vowel).reindex(columns=list(VOWELS), fill_value=0)
    if not cov.eq(1).all().all():
        raise ValueError("Mỗi người nói cần đúng 1 tệp cho mỗi nguyên âm:\n" + str(cov[~cov.eq(1).all(axis=1)]))
    return cov


def load_signal(path, pre: PreprocessConfig):
    """Đọc WAV -> (x, fs): mono, resample về target_sr nếu cần, (tuỳ chọn) bỏ DC. Không chuẩn hoá biên độ."""
    x, fs = read_audio(path)
    if fs != pre.target_sr:
        x = librosa.resample(x, orig_sr=fs, target_sr=pre.target_sr)
        fs = pre.target_sr
    if pre.remove_dc:
        x = x - x.mean()
    return x, fs


def audio_properties(files: pd.DataFrame) -> pd.DataFrame:
    """Thuộc tính audio từng tệp (đọc trực tiếp, trước tiền xử lý) để quyết định các bước tiền xử lý."""
    rows = []
    for path in files.path:
        x, fs = read_audio(path)
        peak = float(np.abs(x).max())
        rms = float(np.sqrt(np.mean(x ** 2)))
        rows.append(dict(sr=fs, duration_s=len(x) / fs, peak=peak, rms_db=20 * np.log10(rms + 1e-12),
                         dc=float(x.mean()), dc_over_rms=float(abs(x.mean()) / (rms + 1e-12)),
                         clip_frac=float(np.mean(np.abs(x) >= 0.999))))
    return pd.concat([files.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


# ============================================================
# 0b. Feature extraction: MFCC theo khung
# ============================================================
def mfcc_frames(x, fs, cfg: MFCCConfig, n_coef=None):
    """Ma trận MFCC (số khung × n_coef) và thời điểm tâm khung (giây). center=False: khung nằm trọn trong tín hiệu."""
    n_coef = n_coef or cfg.n_mfcc + 1
    win, hop, n_fft = cfg.lengths(fs)
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    C = librosa.feature.mfcc(
        y=np.asarray(x, dtype=np.float32), sr=fs, n_mfcc=n_coef, n_fft=n_fft, hop_length=hop,
        win_length=win, window=cfg.window, center=False, n_mels=cfg.n_mels, fmin=cfg.fmin, fmax=cfg.fmax,
    ).T.astype(np.float64)
    centers = (np.arange(len(C)) * hop + win / 2) / fs
    return C, centers


def coef_slice(drop_c0: bool, n_mfcc: int = 13) -> slice:
    """Baseline: c0..c12. Bỏ c0 (B1/B7): c1..c13 -> vẫn đủ 13 chiều như đề yêu cầu."""
    return slice(1, n_mfcc + 1) if drop_c0 else slice(0, n_mfcc)


# ============================================================
# 1. Speech segments detection
# ============================================================
def segment_simple(x, fs, vad: VADConfig):
    """Phân đoạn 'gốc' theo Chapter 6: 1 ngưỡng log-STE (histogram 2 mode), giữ đoạn liên tục dài nhất.
    Không có ngưỡng kép, không kiểm tra biên tích luỹ. Dùng để so sánh với bản cải tiến."""
    feat = extract_features(x, fs, vad.frame_ms, vad.hop_ms)
    e = feat["logste_db"].to_numpy()
    T, _ = histogram_threshold(e, vad.hist_bins, vad.hist_smooth_sigma, vad.peak_prominence_frac, vad.W)
    runs = true_runs(e > T)
    duration = len(x) / fs
    edges = frame_edges(feat["time_s"].to_numpy(), duration)
    status = "ok" if len(runs) == 1 else ("ok_multi_segment" if runs else "fallback_whole_file")
    a, b = max(runs, key=lambda r: r[1] - r[0]) if runs else (0, len(e))
    t0, t1 = float(edges[a]), float(edges[b])
    L = t1 - t0
    return dict(t_start=t0, t_end=t1, vowel_dur=L, mid_start=t0 + L / 3, mid_end=t0 + 2 * L / 3,
                n_segments=len(runs), status=status, T_energy_db=T)


def segment(x, fs, cfg: PipelineConfig, method=None):
    method = method or cfg.segmenter
    if method == "simple":
        return segment_simple(x, fs, cfg.vad)
    r = segment_signal(x, fs, cfg.vad)
    return {k: r[k] for k in SEG_COLUMNS}


# ============================================================
# 2. Trích vector đặc trưng (1/3 giữa, trung bình M khung)
# ============================================================
def stable_frame_mask(centers, mid_start, mid_end):
    """Khung có tâm nằm trong 1/3 giữa. Nếu đoạn quá ngắn không có khung nào: lấy khung gần tâm nhất."""
    m = (centers >= mid_start) & (centers <= mid_end)
    if not m.any():
        m = np.zeros(len(centers), bool)
        m[int(np.argmin(np.abs(centers - (mid_start + mid_end) / 2)))] = True
    return m


@dataclass
class FeatureSet:
    files: pd.DataFrame          # 1 dòng / tệp: nhãn, người nói, biên phân đoạn, số khung M ...
    frames: list                 # mỗi phần tử: (M × 14) MFCC c0..c13 của các khung 1/3 giữa
    vectors: np.ndarray          # (số tệp × 14): trung bình M khung = vector của 1 nguyên âm của 1 người nói
    all_frames: list             # MFCC của toàn tệp (để EDA)
    centers: list                # thời điểm tâm khung (giây)

    def subset(self, idx):
        idx = np.asarray(idx)
        return FeatureSet(self.files.iloc[idx].reset_index(drop=True), [self.frames[i] for i in idx],
                          self.vectors[idx], [self.all_frames[i] for i in idx], [self.centers[i] for i in idx])


def extract_split(data_dir, split, cfg: PipelineConfig, segmenter=None, files=None, seg_table=None) -> FeatureSet:
    """Chạy Tiền xử lý -> Bước 1 -> Feature extraction -> Bước 2a–2c cho mọi tệp của 1 tập.
    seg_table: bảng biên phân đoạn đã có (cùng thứ tự với files) để khỏi phân đoạn lại."""
    files = list_split(data_dir, split) if files is None else files.reset_index(drop=True)
    rows, frames, all_frames, centers_list = [], [], [], []
    for i, path in enumerate(files.path):
        x, fs = load_signal(path, cfg.preprocess)
        if seg_table is None:
            seg = segment(x, fs, cfg, segmenter)
        else:
            seg = {k: seg_table.iloc[i][k] for k in SEG_COLUMNS}
        C, centers = mfcc_frames(x, fs, cfg.mfcc)
        m = stable_frame_mask(centers, seg["mid_start"], seg["mid_end"])
        frames.append(C[m])
        all_frames.append(C)
        centers_list.append(centers)
        rows.append(dict(seg, n_frames=int(m.sum()), duration_s=len(x) / fs,
                         rms_db=float(10 * np.log10(np.mean(x ** 2) + 1e-12))))
    out = pd.concat([files, pd.DataFrame(rows)], axis=1)
    vectors = np.stack([f.mean(axis=0) for f in frames])
    return FeatureSet(out, frames, vectors, all_frames, centers_list)


# ============================================================
# Biến thể (baseline + cải tiến)
# ============================================================
@dataclass(frozen=True)
class Variant:
    name: str
    drop_c0: bool
    speaker_norm_train: bool   # True: tạo mẫu trên khung đã trừ độ lệch (trung bình) của từng người nói tạo mẫu
    label: str


VARIANTS = {
    "B0": Variant("B0", False, False, "Baseline · c0–c12"),
    "B1": Variant("B1", True, False, "B1 · bỏ c0 (c1–c13)"),
    "B7": Variant("B7", True, True, "B7 · sliding template (c1–c13, mẫu chuẩn hoá người nói + prior)"),
}


# ============================================================
# Bước 2d + Nâng cao: tạo mẫu (K = 1: trung bình; K ≥ 2: K-means)
# ============================================================
@dataclass
class Model:
    variant: str
    sl: tuple                  # (start, stop) của hệ số dùng
    centers: dict              # k -> (C (5k × d), nhãn (5k,))
    m_pop: np.ndarray          # độ lệch người nói trung bình của tập tạo mẫu (0 với B0/B1)
    speakers: list
    seed: int

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"C_{k}": c for k, (c, _) in self.centers.items()}
        arrays.update({f"L_{k}": lab.astype("U1") for k, (_, lab) in self.centers.items()})
        np.savez(path, m_pop=self.m_pop, sl=np.array(self.sl), variant=np.array(self.variant),
                 speakers=np.array(self.speakers), seed=np.array(self.seed), **arrays)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        ks = sorted(int(n.split("_")[1]) for n in z.files if n.startswith("C_"))
        return cls(str(z["variant"]), tuple(int(v) for v in z["sl"]),
                   {k: (z[f"C_{k}"], z[f"L_{k}"].astype(str)) for k in ks},
                   z["m_pop"], [str(s) for s in z["speakers"]], int(z["seed"]))


def fit_model(fs: FeatureSet, variant: Variant, ks=ALL_K, seed=MAIN_SEED, n_init=10, n_mfcc=13) -> Model:
    sl = coef_slice(variant.drop_c0, n_mfcc)
    V = fs.vectors[:, sl]
    F = [f[:, sl] for f in fs.frames]
    labels = fs.files.vowel.to_numpy()
    speakers = fs.files.speaker.to_numpy()
    m_pop = np.zeros(V.shape[1])
    if variant.speaker_norm_train:
        # Tập tạo mẫu biết mã người nói -> trừ độ lệch cepstral của từng người (trung bình 5 vector nguyên âm).
        spk_mean = pd.DataFrame(V).groupby(speakers).mean()
        off = spk_mean.loc[speakers].to_numpy()
        m_pop = spk_mean.mean().to_numpy()
        V = V - off
        F = [f - o for f, o in zip(F, off)]
    centers = {}
    for k in ks:
        C, lab = [], []
        for v in VOWELS:
            mask = labels == v
            if k == 1:   # 2c-2d: trung bình theo người nói rồi trung bình nhiều người nói
                c = pd.DataFrame(V[mask]).groupby(speakers[mask]).mean().mean().to_numpy()[None, :]
            else:        # nâng cao: K-means trên mọi khung vùng ổn định của nguyên âm v
                X = np.vstack([F[i] for i in np.flatnonzero(mask)])
                c = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X).cluster_centers_
            C.append(c)
            lab += [v] * len(c)
        centers[k] = (np.vstack(C), np.array(lab))
    return Model(variant.name, (sl.start, sl.stop), centers, m_pop, sorted(set(speakers)), seed)


# ============================================================
# Bước 3: so khớp Euclid
# ============================================================
def vowel_distances(model: Model, vectors, k, offset=None):
    """Khoảng cách Euclid nhỏ nhất từ mỗi vector tới các tâm của từng nguyên âm: (n × 5)."""
    V = vectors[:, slice(*model.sl)] - (model.m_pop if offset is None else offset)
    C, lab = model.centers[k]
    D = cdist(V, C)
    return np.stack([D[:, lab == v].min(axis=1) for v in VOWELS], axis=1)


def predict_files(model: Model, fs: FeatureSet, ks=ALL_K) -> pd.DataFrame:
    """Nhận dạng từng tệp độc lập (đúng giả định của đề)."""
    parts = []
    for k in ks:
        D = vowel_distances(model, fs.vectors, k)
        order = np.sort(D, axis=1)
        pred = np.array(VOWELS)[D.argmin(axis=1)]
        parts.append(pd.DataFrame(dict(
            file=fs.files.file, speaker=fs.files.speaker, gender=fs.files.gender, true_label=fs.files.vowel,
            variant=model.variant, k=k, predicted_label=pred, is_correct=pred == fs.files.vowel.to_numpy(),
            margin=order[:, 1] - order[:, 0], **{f"d_{v}": D[:, j] for j, v in enumerate(VOWELS)},
        )))
    return pd.concat(parts, ignore_index=True)


# ============================================================
# 5. B7 – chế độ nhiều tệp cùng người (giả định thêm)
# ============================================================
def adapt_speaker(model: Model, vectors, k, tau, max_iter=10):
    """EM cứng: o = (Σ(x_f − μ_ŷf) + τ·m_pop) / (n + τ). Trả về (nhãn dự đoán, độ lệch o).
    Với n = 1 nghiệm trùng với predict_files (prior chỉ co o về m_pop, không đổi argmin)."""
    V = vectors[:, slice(*model.sl)]
    C, lab = model.centers[k]
    o = model.m_pop.copy()
    prev = None
    for _ in range(max_iter):
        j = cdist(V - o, C).argmin(axis=1)
        pred = lab[j]
        if prev is not None and np.array_equal(pred, prev):
            break
        prev = pred
        o = ((V - C[j]).sum(axis=0) + tau * model.m_pop) / (len(V) + tau)
    return pred, o


def arrival_orders(n_random=10, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    return [list(VOWELS)] + [list(rng.permutation(VOWELS)) for _ in range(n_random)]


def simulate_arrivals(model: Model, fs: FeatureSet, k, tau, orders) -> pd.DataFrame:
    """Mỗi người nói: tệp thứ n được chấm khi chỉ mới thấy n tệp đầu (không nhãn) của người đó."""
    rows = []
    for spk, g in fs.files.groupby("speaker"):
        by_vowel = {v: i for i, v in zip(g.index, g.vowel)}
        for oi, order in enumerate(orders):
            idx = [by_vowel[v] for v in order if v in by_vowel]
            for n in range(1, len(idx) + 1):
                pred, _ = adapt_speaker(model, fs.vectors[idx[:n]], k, tau)
                t = fs.files.vowel[idx[n - 1]]
                rows.append(dict(speaker=spk, order=oi, n=n, file=fs.files.file[idx[n - 1]], true_label=t,
                                 predicted_label=pred[-1], is_correct=pred[-1] == t))
    return pd.DataFrame(rows)


# ============================================================
# Validation theo người nói
# ============================================================
def speaker_folds(fs: FeatureSet, n_folds=4):
    return list(GroupKFold(n_splits=n_folds).split(fs.vectors, groups=fs.files.speaker))


def cross_validate(fs: FeatureSet, variants, cfg: PipelineConfig, ks=ALL_K, seeds=None,
                   taus=None, keep_models=False):
    """GroupKFold theo người nói. Trả về DataFrame dự đoán (variant, seed, fold, k, file, ...).
    Nếu taus != None: chạy thêm mô phỏng nhiều tệp cùng người cho B7 (DataFrame thứ 2)."""
    seeds = seeds or cfg.seeds
    preds, adaptive = [], []
    orders = arrival_orders()
    for fold, (fit_idx, val_idx) in enumerate(speaker_folds(fs, cfg.n_folds), start=1):
        fit_fs, val_fs = fs.subset(fit_idx), fs.subset(val_idx)
        for name in variants:
            for seed in seeds:
                model = fit_model(fit_fs, VARIANTS[name], ks, seed, cfg.kmeans_n_init, cfg.mfcc.n_mfcc)
                preds.append(predict_files(model, val_fs, ks).assign(seed=seed, fold=fold))
                if taus is not None and VARIANTS[name].speaker_norm_train:
                    for k in ks:
                        for tau in taus:
                            adaptive.append(simulate_arrivals(model, val_fs, k, tau, orders)
                                            .assign(variant=name, seed=seed, fold=fold, k=k, tau=tau))
    pred = pd.concat(preds, ignore_index=True)
    return (pred, pd.concat(adaptive, ignore_index=True)) if taus is not None else pred


def accuracy_table(pred: pd.DataFrame, by=("variant", "k")) -> pd.DataFrame:
    """Độ chính xác (%) trung bình ± std giữa các seed, và số tệp đúng ở seed chính."""
    by = list(by)
    per_seed = pred.groupby(by + ["seed"]).is_correct.agg(["sum", "size"]).reset_index()
    per_seed["pct"] = 100 * per_seed["sum"] / per_seed["size"]
    out = per_seed.groupby(by).agg(mean_pct=("pct", "mean"), std_pct=("pct", "std"), total_files=("size", "first"))
    main = per_seed[per_seed.seed == MAIN_SEED].set_index(by)["sum"].rename("correct_seed42")
    return out.join(main).reset_index()


def mcnemar(base_correct, new_correct):
    """McNemar chính xác (nhị thức) trên các tệp ghép cặp. Trả về (sửa được, làm sai, p)."""
    b = np.asarray(base_correct, bool)
    n = np.asarray(new_correct, bool)
    fixed, broken = int((~b & n).sum()), int((b & ~n).sum())
    p = 1.0 if fixed + broken == 0 else float(binomtest(fixed, fixed + broken, 0.5).pvalue)
    return fixed, broken, p


def paired(pred, a, b, seed=MAIN_SEED):
    """Ghép cặp dự đoán của 2 cấu hình (variant, k) trên cùng tệp."""
    def pick(v, k):
        return pred[(pred.variant == v) & (pred.k == k) & (pred.seed == seed)].set_index("file").is_correct
    x, y = pick(*a), pick(*b)
    return x, y.reindex(x.index)


def choose_best(acc: pd.DataFrame, variants, ks, simplicity=("B0", "B1", "B7")):
    """Chọn (variant, K) có độ chính xác trung bình theo seed cao nhất; đồng hạng -> biến thể đơn giản hơn, K nhỏ hơn."""
    sub = acc[acc.variant.isin(variants) & acc.k.isin(ks)].copy()
    sub["rank_simple"] = sub.variant.map({v: i for i, v in enumerate(simplicity)})
    sub = sub.sort_values(["mean_pct", "rank_simple", "k"], ascending=[False, True, True])
    return sub.iloc[0]


# ============================================================
# Post processing: ma trận nhầm lẫn + đồ thị
# ============================================================
def confusion(true, pred) -> pd.DataFrame:
    m = pd.crosstab(pd.Categorical(true, VOWELS), pd.Categorical(pred, VOWELS), dropna=False)
    m.index = [f"/{v}/" for v in VOWELS]
    m.columns = [f"/{v}/" for v in VOWELS]
    return m


def _highlights(matrix):
    M = matrix.to_numpy()
    diag = np.diag(M)
    off = M.copy()
    np.fill_diagonal(off, -1)
    row_err = M.sum(axis=1) - diag
    return diag, off, row_err


def plot_confusion(matrix: pd.DataFrame, title, ax=None):
    """Highlight: viền xanh = nguyên âm đúng nhiều nhất, viền đỏ = cặp nhầm nhiều nhất, nhãn đỏ = sai nhiều nhất."""
    M = matrix.to_numpy()
    diag, off, row_err = _highlights(matrix)
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.6, 4.8), layout="constrained")
    else:
        fig = ax.figure
    im = ax.imshow(M, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, int(M[i, j]), ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "black", fontsize=11)
    for i in np.flatnonzero(diag == diag.max()):
        ax.add_patch(Rectangle((i - .5, i - .5), 1, 1, fill=False, ec="green", lw=3))
    if off.max() > 0:
        for i, j in zip(*np.nonzero(off == off.max())):
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="red", lw=3))
    ax.set_xticks(range(5), matrix.columns)
    ax.set_yticks(range(5), matrix.index)
    if row_err.max() > 0:
        for i in np.flatnonzero(row_err == row_err.max()):
            ax.get_yticklabels()[i].set_color("red")
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn đúng")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return fig


def describe_confusion(matrix: pd.DataFrame) -> str:
    diag, off, row_err = _highlights(matrix)
    names = list(matrix.index)
    best = ", ".join(names[i] for i in np.flatnonzero(diag == diag.max()))
    text = f"Viền xanh: {best} nhận dạng đúng nhiều nhất ({int(diag.max())} tệp mỗi nhãn)."
    if off.max() > 0:
        pairs = ", ".join(f"{names[i]} → {names[j]}" for i, j in zip(*np.nonzero(off == off.max())))
        worst = ", ".join(names[i] for i in np.flatnonzero(row_err == row_err.max()))
        text += (f" Viền đỏ: cặp nhầm nhiều nhất {pairs} ({int(off.max())} tệp mỗi cặp)."
                 f" Nhãn đỏ: {worst} bị nhận dạng sai nhiều nhất ({int(row_err.max())} tệp mỗi nhãn).")
    else:
        text += " Không có tệp nào bị nhận dạng sai."
    return text


def plot_templates(model: Model, k=1, title=None, ax=None):
    """5 vector đặc trưng MFCC (K = 1) hoặc 5×K tâm trên cùng 1 đồ thị."""
    C, lab = model.centers[k]
    idx = np.arange(*model.sl)
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    else:
        fig = ax.figure
    for v in VOWELS:
        for r, c in enumerate(C[lab == v]):
            ax.plot(idx, c + model.m_pop, marker="o", ms=3, color=VOWEL_COLORS[v], alpha=1 if k == 1 else .75,
                    label=f"/{v}/" if r == 0 else None)
    ax.set_xticks(idx, [f"c{i}" for i in idx])
    ax.set_xlabel("Hệ số MFCC")
    ax.set_ylabel("Giá trị")
    ax.axhline(0, color="0.8", lw=.8)
    ax.legend(ncols=5, fontsize=9)
    ax.set_title(title or f"{VARIANTS[model.variant].label} · {len(C)} vector đặc trưng")
    return fig


def plot_segmentation_compare(path, cfg: PipelineConfig, ax=None):
    """Dạng sóng + log-STE; biên của phân đoạn gốc (1 ngưỡng) và phân đoạn cải tiến."""
    x, fs = load_signal(path, cfg.preprocess)
    feat = extract_features(x, fs, cfg.vad.frame_ms, cfg.vad.hop_ms)
    simple, improved = segment(x, fs, cfg, "simple"), segment(x, fs, cfg, "improved")
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 2.8), layout="constrained")
    t = np.arange(len(x)) / fs
    ax.plot(t, x / (np.abs(x).max() + 1e-12), color="0.65", lw=.5)
    e = feat.logste_db.to_numpy()
    sc = lambda v: (v - e.min()) / (e.max() - e.min() + 1e-12) * 2 - 1
    ax.plot(feat.time_s, sc(e), color="k", lw=.9, label="log-STE")
    ax.axhline(sc(simple["T_energy_db"]), color="C3", ls="--", lw=.8, label="ngưỡng T_E")
    ax.axvspan(improved["t_start"], improved["t_end"], color="C2", alpha=.18, label="cải tiến")
    ax.axvspan(improved["mid_start"], improved["mid_end"], color="C2", alpha=.35, label="1/3 giữa (cải tiến)")
    for tt in (simple["t_start"], simple["t_end"]):
        ax.axvline(tt, color="C3", lw=1.4)
    ax.plot([], [], color="C3", lw=1.4, label="biên gốc (1 ngưỡng)")
    ax.set_yticks([])
    ax.set_xlim(0, t[-1])
    ax.set_title(f"{Path(path).parent.name}/{Path(path).name}", fontsize=9)
    return ax, simple, improved


def boxplot(ax, groups, labels):
    """Boxplot tương thích mọi phiên bản matplotlib (tham số labels/tick_labels đã đổi tên ở 3.9)."""
    ax.boxplot([np.asarray(g, dtype=float) for g in groups])
    ax.set_xticks(range(1, len(labels) + 1), labels)
    return ax

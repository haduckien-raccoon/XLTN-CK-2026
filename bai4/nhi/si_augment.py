"""Tạo bản sao train, lưu MFCC theo cấu hình và kiểm tra nguồn nhiễu."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache

import joblib
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from si_common import Augment, SEED, digest, write_bundle
from si_frontend import extract, raw_frontend
from word_audio import read_text_labels, read_waveform, training_records
from word_v4 import _augment_train, _mix_noise, _noise_bank, _pack


@dataclass
class Data:
    root: object
    labels: dict
    cache: object
    files: tuple
    speakers: np.ndarray
    truth: np.ndarray
    signature: str

    @classmethod
    def load(cls, root, text_labels, cache, manifest):
        records = training_records(root)
        paths, speakers, words = zip(*records, strict=True)
        files = tuple(path.relative_to(root).as_posix() for path in paths)
        metadata = [(file, path.stat().st_size, path.stat().st_mtime_ns) for file, path in zip(files, paths, strict=True)]
        labels = read_text_labels(text_labels)
        signature = digest([metadata, labels, manifest])
        return cls(root, labels, cache, files, np.asarray(speakers), np.asarray(words), signature)

    def indices(self, speakers):
        return np.flatnonzero(np.isin(self.speakers, list(speakers)))


    def originals(self, frontend):
        raw = raw_frontend(frontend)
        return _originals(self.root, self.files, self.signature, self.cache, raw)

    def waves(self, audio):
        return _waves(self.root, self.files, self.signature, self.cache, audio.sample_rate)


@lru_cache(maxsize=2)
def _waves(root, files, signature, directory, sample_rate):
    from word_audio import FeatureConfig

    key = digest([signature, sample_rate])
    cache = directory / "mfcc" / f"wav-{key}.joblib"
    if not cache.is_file():
        audio = FeatureConfig(sample_rate=sample_rate)
        write_bundle(cache, _pack([read_waveform(root / name, audio) for name in files]))
    return joblib.load(cache, mmap_mode="r")


@lru_cache(maxsize=3)
def _originals(root, files, signature, directory, frontend):
    key = digest([signature, asdict(frontend)])
    cache = directory / "mfcc" / f"original-{key}.joblib"
    if not cache.is_file():
        waves = _waves(root, files, signature, directory, frontend.audio.sample_rate)
        features, segments = zip(*(extract(waves[i], frontend, name) for i, name in enumerate(files)), strict=True)
        write_bundle(cache, (_pack(features), segments))
    return joblib.load(cache, mmap_mode="r")


def _speed_name(factor):
    return f"speed{factor:g}"


@lru_cache(maxsize=6)
def _speeds(root, files, signature, directory, frontend, speed):
    key = digest([signature, asdict(frontend), speed])
    cache = directory / "mfcc" / f"{_speed_name(speed)}-{key}.joblib"
    if not cache.is_file():
        waves = _waves(root, files, signature, directory, frontend.audio.sample_rate)
        ratio = Fraction(1) / Fraction(str(speed))
        features = [extract(resample_poly(waves[i], ratio.numerator, ratio.denominator), frontend, name)[0]
                    for i, name in enumerate(files)]
        write_bundle(cache, _pack(features))
    return joblib.load(cache, mmap_mode="r")


@dataclass
class Samples:
    features: object
    indices: np.ndarray
    kinds: np.ndarray
    noise_donors: tuple


def augmented(data, indices, frontend, config, seed_id, *, factors=None):
    raw = raw_frontend(frontend)
    originals, segments = data.originals(raw)
    waves = data.waves(raw.audio)
    # Theo thuật toán V4, danh sách WAV đầu vào của noise bank chỉ thuộc split fit.
    from types import SimpleNamespace

    corpus = SimpleNamespace(files=data.files, speakers=data.speakers, truth=data.truth,
                             audio=waves, features=originals, segments=segments)
    if factors is None:
        key = digest([data.signature, asdict(raw), asdict(config), indices.tolist(), seed_id])
        cache = data.cache / "mfcc" / f"fit-{key}.joblib"
        if cache.is_file():
            return joblib.load(cache, mmap_mode="r")

    if factors is not None:
        from si_frontend import from_spectrum, spectrum

    def features(index, waveform, source):
        if factors is None or factors[index] == 1.0:
            return extract(waveform, raw, source)[0]
        power, normalized = spectrum(waveform, raw, source)
        return from_spectrum(power, normalized, raw, factors[index], source)

    original = [originals[i] if factors is None or factors[i] == 1.0
                else features(i, waves[i], data.files[i]) for i in indices]
    if config == Augment():
        copied, kinds = [], []
        speed_features = {s: _speeds(data.root, data.files, data.signature, data.cache, raw, s)
                          for s in config.speeds} if factors is None else {}
        suffixes = {" @ 0.9×": "speed0.9", " @ 1.1×": "speed1.1", " + nền": "noise20"}

        def baseline_extract(index, wave, source):
            kind = suffixes[source[len(data.files[index]):]]
            copied.append(index)
            kinds.append(kind)
            if kind.startswith("speed") and speed_features:
                return speed_features[float(kind[5:])][index]
            return features(index, wave, source)

        original_map = dict(zip(indices, original, strict=True))
        recipe = SimpleNamespace(features=raw.audio)
        sequences, words, _, audit = _augment_train(corpus, indices, recipe, "V4-Both", seed_id,
                                                   original_features=original_map, augmented_features=baseline_extract)
        used = np.r_[indices, copied]
        if not np.array_equal(data.truth[used], words):
            raise ValueError("Thứ tự nhãn tăng cường lệch khỏi V10.")
        donors = tuple(row["donor_speaker"] for row in audit)
    else:
        sequences, copied, kinds, donors = _variants(corpus, data, indices, raw, config, seed_id, features, original, factors)
        used = np.r_[indices, copied]
    if set(donors) - set(data.speakers[indices]):
        raise RuntimeError("Phát hiện nguồn nhiễu ngoài tập fit.")
    samples = Samples(_pack(sequences), used, np.asarray(["orig"] * len(indices) + kinds), tuple(donors))
    if factors is None:
        write_bundle(cache, samples)
        return joblib.load(cache, mmap_mode="r")
    return samples


def _variants(corpus, data, indices, frontend, config, seed_id, features, original, factors):
    pool = _noise_bank(corpus, indices, frontend.audio)
    donor_speakers = corpus.speakers[[clip[0] for clip in pool]]
    choices = {s: np.flatnonzero(donor_speakers != s) for s in set(corpus.speakers[indices])}
    rng = np.random.default_rng(np.random.SeedSequence([SEED, seed_id]))
    sos = butter(4, 150, fs=frontend.audio.sample_rate, output="sos")
    noises = [(f"noise{db}", db, False) for db in config.noise_db]
    noises += [(f"low{db}", db, True) for db in config.low_noise_db]
    ratios = {s: Fraction(1) / Fraction(str(s)) for s in config.speeds}
    speed_features = {s: _speeds(data.root, data.files, data.signature, data.cache, frontend, s)
                      for s in config.speeds} if factors is None else {}
    sequences, copied, kinds, donors = list(original), [], [], []
    for index in indices:
        wave, source = corpus.audio[index], corpus.files[index]
        for speed, ratio in ratios.items():
            seq = (speed_features[speed][index] if speed_features else
                   features(index, resample_poly(wave, ratio.numerator, ratio.denominator), source))
            sequences.append(seq)
            copied.append(index)
            kinds.append(_speed_name(speed))
        if not noises:
            continue
        available = choices[corpus.speakers[index]]
        region = corpus.segments[index]
        candidates = rng.choice(available, size=min(10, len(available)), replace=False)
        for kind, db, low_pass in noises:
            for item in candidates:
                donor, start, stop = pool[item]
                clip = corpus.audio[donor][start:stop]
                if low_pass:
                    clip = sosfiltfilt(sos, clip)
                mixed = _mix_noise(wave, clip, region.start, region.stop, db)
                if mixed is not None:
                    sequences.append(features(index, mixed[0], source))
                    copied.append(index)
                    kinds.append(kind)
                    donors.append(corpus.speakers[donor])
                    break
            else:
                raise ValueError(f"Không có nền hợp lệ cho {source}, bản sao {kind}.")
    return sequences, copied, kinds, donors

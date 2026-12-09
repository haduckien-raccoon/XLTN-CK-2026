"""Gói v14 theo kế hoạch v2 và kiểm tra suy luận độc lập từng WAV."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from si_common import BAI4, EM, TRIAL, WORD_IDS, atomic_write, digest, source_manifest, write_bundle
from si_evaluation import rank
from si_stack import load_bundle as load_v1, predict_one as predict_v1
from si_v2.acoustic import Utterance, fuse, score_member
from si_v2.silence import fit_silence, refine
from si_v2.training import Expert, cache_path, core_model, expert_name, module_hash
from word_audio import N_MFCC, read_waveform
from word_evaluation import write_csv


@dataclass(frozen=True)
class Recipe:
    members: tuple[Expert, ...] = (Expert(),)
    fusion: str = "mean"


def recipe_name(recipe):
    experts = " + ".join(expert_name(e) for e in recipe.members)
    return experts if len(recipe.members) == 1 else f"{recipe.fusion} [{experts}]"


def manifest_v2():
    manifest = source_manifest()
    directory = Path(__file__).parent
    paths = [*sorted(directory.glob("*.py")), BAI4 / "Huong_phat_trien" / "CODEX_PLAN_bai4_SI_v2.md"]
    manifest["sources"].update({p.relative_to(BAI4).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths})
    return manifest


def fit_member(data, directory, fold, expert):
    core = core_model(data, directory, fold, expert)
    if not expert.pad_ms:
        return {**core, "expert": expert, "sil": None, "sil_em": None}
    spec = expert.fit_spec()
    path = cache_path(directory, data, "members", module_hash("training.py"), module_hash("silence.py"),
                      module_hash("acoustic.py"), fold.fit, fold.seed_id, asdict(spec))
    if path.is_file():
        return {**joblib.load(path), "expert": expert}
    recognizer = core["recognizer"]
    sil = fit_silence(data, directory, fold, spec, recognizer)
    history = None
    if spec.refine:
        recognizer, history = refine(data, fold, spec, recognizer, sil)
    result = {**core, "recognizer": recognizer, "expert": spec, "sil": sil, "sil_em": history}
    write_bundle(path, result)
    return {**result, "expert": expert}


def make_bundle(data, directory, fold, recipe, *, status="", fitted=None):
    manifest = manifest_v2()
    members = [fit_member(data, directory, fold, e) for e in recipe.members] if fitted is None else fitted
    fit_speakers = "".join(sorted(set(data.speakers[fold.train_indices])))
    for member in members:
        if set(member["train_speakers"]) - set(fit_speakers) or set(member["noise_donors"]) - set(member["train_speakers"]):
            raise RuntimeError("Có người nói hoặc nguồn nhiễu nằm ngoài split fit.")
    return {"version": 14, "plan_version": 2, "word_ids": WORD_IDS, "labels": data.labels,
            "n_features": N_MFCC, "train_speakers": fit_speakers, "recipe": recipe, "members": members,
            "trial": TRIAL, "em": EM, "manifest": manifest, "code_hash": digest(manifest["sources"]),
            "selection_status": status}


def load_bundle(path):
    bundle = joblib.load(Path(path))
    if bundle.get("plan_version") is None:
        return load_v1(path)
    if (bundle.get("version") != 14 or bundle.get("plan_version") != 2 or bundle.get("n_features") != N_MFCC
            or tuple(bundle.get("word_ids", ())) != WORD_IDS or tuple(bundle.get("labels", ())) != WORD_IDS
            or not bundle.get("members")):
        raise ValueError(f"Sai cấu trúc gói v14 theo kế hoạch v2: {path}")
    if bundle["code_hash"] != digest(manifest_v2()["sources"]):
        raise ValueError("Hash mã nguồn của gói khác phiên bản hiện tại. Hãy dùng mã nguồn đi kèm gói.")
    return bundle


def predict_one(wav, bundle):
    if bundle.get("plan_version") is None:
        return predict_v1(wav, bundle)
    path = Path(wav)
    first = bundle["members"][0]["expert"].config.frontend.audio
    wave = read_waveform(path, first)
    sample = Utterance(wave, path)
    points = [score_member(member, sample) for member in bundle["members"]]
    result = points[0] if len(points) == 1 else fuse(points, bundle["recipe"].fusion)
    if result.shape != (52,) or not np.isfinite(result).all():
        raise RuntimeError(f"Thiếu 52 điểm hữu hạn tại {path}.")
    return result


def predict_files(paths, bundle, test_dir, directory):
    rows = []
    with threadpool_limits(limits=1):
        for path in paths:
            started = perf_counter()
            order = rank(predict_one(path, bundle))
            rows.append({"file": path.relative_to(test_dir).as_posix(), "predicted_id": f"{order[0]:02d}",
                         "predicted_label": bundle["labels"][order[0]], "top5_ids": " ".join(f"{i:02d}" for i in order),
                         "ms": 1000 * (perf_counter() - started)})
    if not rows:
        raise ValueError("Cần ít nhất một WAV để xuất dự đoán.")
    atomic_write(directory / "predictions.csv", lambda path: write_csv(path, rows))
    return rows


def compliance_check(paths, bundle):
    folders = {}
    for path in sorted(paths):
        folders.setdefault(path.parent, []).append(path)
    if len(folders) < 4 or sum(map(len, folders.values())) < 40:
        raise ValueError("Compliance cần ít nhất 40 WAV thuộc ít nhất bốn người nói.")
    sample = [paths[i] for i in range(max(map(len, folders.values()))) for paths in folders.values() if len(paths) > i][:40]
    maximum = 0.0
    with threadpool_limits(limits=1):
        alone = [predict_one(path, bundle) for path in sample]

        def check(i, seen):
            nonlocal maximum
            expected = alone[i]
            error = float(np.max(abs(seen - expected)))
            if not np.isfinite(error) or error > 1e-6 or expected.argmax() != seen.argmax():
                raise RuntimeError(f"Vi phạm compliance ở {sample[i]}, sai số {error:.8g}.")
            maximum = max(maximum, error)

        seeds = (42, 43, 44)
        for seed in seeds:
            for i in np.random.default_rng(seed).permutation(len(sample)):
                check(i, predict_one(sample[i], bundle))
        with TemporaryDirectory(prefix="bai4-si-v2-") as folder:
            for i, path in enumerate(sample):
                name = Path(folder) / uuid4().hex / f"{uuid4().hex}.wav"
                name.parent.mkdir()
                copyfile(path, name)
                check(i, predict_one(name, bundle))
    return {"passed": True, "wav_count": len(sample), "speaker_count": len({p.parent for p in sample}),
            "max_abs_error": maximum, "seeds": list(seeds)}

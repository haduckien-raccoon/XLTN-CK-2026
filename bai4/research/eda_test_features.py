"""Matched train/test acoustic audit, with diagnostic functions from eda_b4.ipynb."""

import ast
from collections import Counter
from hashlib import sha256
from functools import lru_cache
from importlib.metadata import version
import json
from pathlib import Path
import sys
import warnings

import joblib
import librosa
import numpy as np
import pandas as pd
from scipy.ndimage import binary_closing, label as cc_label
import soundfile as sf
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
BAI4 = ROOT / 'bai4'
OUT = BAI4 / 'eda_test_outputs'
CACHE = BAI4 / 'outputs/eda_test/cache'
sys.path.insert(0, str(BAI4 / 'kien'))
from word_audio import FeatureConfig, extract_waveform_features, filename_label, read_text_labels
from word_feature_cache import normalize

SR, FL, HL, N_FFT = 16000, 400, 160, 512
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
CONFIG = FeatureConfig(adaptive_vad=True, wcmn_strength=0.0)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


@lru_cache(maxsize=1)
def old_helpers():
    """Reuse exact train-EDA definitions, without running its probes or parameter sweeps."""
    notebook = json.loads((BAI4 / 'eda_b4.ipynb').read_text())
    wanted = {'spec_stats', 'frame_energy', 'vad_v2', 'f0_track', 'formants', 'seg_sse'}
    nodes = []
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if not any(f'def {name}(' in source for name in wanted):
            continue
        tree = ast.parse(source)
        nodes.extend(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted)
    assert {node.name for node in nodes} == wanted
    env = {'np': np, 'librosa': librosa, 'SR': SR, 'FL': FL, 'HL': HL, 'N_FFT': N_FFT,
           'FREQS': FREQS, 'HOP_MS': 10, 'binary_closing': binary_closing, 'cc_label': cc_label}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(BAI4 / 'eda_b4.ipynb'), 'exec'), env)
    return env


def extract_one(path, split):
    helpers = old_helpers()
    audio, native_sr = sf.read(path, dtype='float32', always_2d=True)
    info = sf.info(path)
    assert native_sr == SR, f'Unexpected sample rate: {path}'
    assert np.isfinite(audio).all() and len(audio) > 0
    wave = audio.mean(axis=1)
    speaker, word = filename_label(path)
    duration = len(wave) / SR
    peak = float(np.abs(wave).max())
    rms = float(np.sqrt(np.mean(wave.astype(float)**2)))
    specs = helpers['spec_stats'](wave)
    cut = helpers['vad_v2'](wave)
    ds, de = max(0, cut[0] * HL), min(len(wave), cut[1] * HL)
    with threadpool_limits(limits=1):
        raw, segment = extract_waveform_features(wave, CONFIG, path)
        weighted = normalize(raw, 'v4')
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='With fmin=.*')
            f0, voiced = helpers['f0_track'](wave, cut)
        valid_f0 = np.isfinite(f0) & voiced
        pitch = float(np.median(f0[valid_f0])) if valid_f0.any() else np.nan
        formant = [np.nan, np.nan]
        if 47 <= word <= 51:
            try:
                formant = helpers['formants'](wave, cut)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                pass
        sse = helpers['seg_sse'](raw[:, 1:13], 16)
    explained = 1 - sse / max(sse[0], 1e-12)
    ks = {f'k{int(frac*100)}': int(np.flatnonzero(explained >= frac)[0] + 1)
          if np.any(explained >= frac) else 16 for frac in (.6, .7, .8)}
    outside = np.r_[wave[:segment.start], wave[segment.stop:]].astype(float)
    speech = wave[segment.start:segment.stop].astype(float)
    noise_rms = np.sqrt(np.mean(outside**2)) if len(outside) else np.nan
    speech_rms = np.sqrt(np.mean(speech**2))
    energy = helpers['frame_energy'](wave, (150, 4000))
    p10, p99 = np.percentile(energy, [10, 99])
    active = (energy - p10) / (p99 - p10 + 1e-9) > .45
    times = np.arange(len(energy)) * HL
    kept = (times >= segment.start) & (times < segment.stop)
    a, b = segment.start, segment.stop
    intersection = max(0, min(b, de) - max(a, ds))
    union = max(b, de) - min(a, ds)
    differences = np.abs(np.diff(wave.astype(float)))
    row = {'split': split, 'file': path.relative_to(BAI4 / 'Dataset_NhanDangTuRoiRac' / split).as_posix(),
           'speaker': speaker, 'word_id': word, 'native_sr': native_sr, 'channels': info.channels,
           'subtype': info.subtype, 'duration_s': duration, 'peak_dbfs': 20 * np.log10(peak + 1e-12),
           'rms_dbfs': 20 * np.log10(rms + 1e-12), 'dc': float(wave.mean()),
           'clipped_samples': int((np.abs(wave) >= .9999).sum()),
           'zero_fraction': float((wave == 0).mean()), 'sha256': digest(path),
           'pcm_sha256': sha256(audio.tobytes()).hexdigest(),
           'snr_proxy_db': float(specs['snr_db']), 'spectral_floor_db': float(specs['floor_db']),
           'silence_lf_share': float(specs['sil_lf_share']),
           'speech_rms_dbfs': float(20 * np.log10(speech_rms + 1e-12)),
           'outside_rms_dbfs': float(20 * np.log10(noise_rms + 1e-12)),
           'speech_outside_contrast_db': float(20 * np.log10((speech_rms+1e-12)/(noise_rms+1e-12))),
           'prod_start_s': a / SR, 'prod_stop_s': b / SR, 'prod_speech_s': (b-a) / SR,
           'prod_speech_ratio': (b-a)/len(wave), 'prod_frames': len(raw), 'vad_fallback': bool(segment.used_fallback),
           'diag_start_s': ds / SR, 'diag_stop_s': de / SR, 'diag_speech_s': (de-ds)/SR,
           'prod_diag_iou': intersection/max(union, 1), 'start_shift_ms': 1000*(a-ds)/SR,
           'stop_shift_ms': 1000*(b-de)/SR,
           'active_outside_prod_pct': 100 * float((active & ~kept).sum()) / max(int(active.sum()), 1),
           'f0_median_hz': pitch, 'voiced_ratio': float(voiced.mean()),
           'F1_hz': float(formant[0]), 'F2_hz': float(formant[1]),
           'max_step_to_rms': float(differences.max()/(rms+1e-12)) if len(differences) else 0.0, **ks}
    return {'row': row, 'raw': raw, 'weighted': weighted, 'f0': f0, 'voiced': voiced,
            'ltas_sil': specs['ltas_sil'], 'ltas_sp': specs['ltas_sp']}


def prepare(jobs=4):
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    items = [(path, split) for split in ('train', 'test')
             for path in sorted((BAI4 / 'Dataset_NhanDangTuRoiRac' / split).rglob('*.wav'))]
    assert Counter(split for _, split in items) == {'train': 1040, 'test': 260}
    inventory = [{'split': split, 'file': p.relative_to(BAI4 / 'Dataset_NhanDangTuRoiRac' / split).as_posix(),
                  'sha256': digest(p)} for p, split in items]
    key = {'inputs': inventory, 'extractor_sha256': digest(Path(__file__)),
           'train_notebook_sha256': digest(BAI4 / 'eda_b4.ipynb'),
           'sources': {name: digest(BAI4 / 'kien' / name) for name in ('word_audio.py', 'word_feature_cache.py')},
           'versions': {name: version(name) for name in ('numpy','scipy','librosa','soundfile','scikit-learn','joblib')}}
    fingerprint = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    target = CACHE / f'features-{fingerprint[:20]}.joblib'
    write_json(OUT / 'feature_manifest.json', {**key, 'fingerprint': fingerprint, 'cache': str(target.relative_to(ROOT))})
    if target.is_file():
        print('Using matched acoustic EDA cache:', target, flush=True)
        records = joblib.load(target)
    else:
        print('Extracting matched acoustic metrics for 1,040 train + 260 test WAV...', flush=True)
        with joblib.parallel_config(backend='loky', inner_max_num_threads=1):
            records = joblib.Parallel(n_jobs=jobs, verbose=5, batch_size=8)(
                joblib.delayed(extract_one)(path, split) for path, split in items)
        joblib.dump(records, target, compress=3)
    labels = read_text_labels(BAI4 / 'Dataset_NhanDangTuRoiRac/TextLabels.docx')
    df = pd.DataFrame([r['row'] for r in records])
    df['word'] = df.word_id.map(labels)
    df.to_csv(OUT / 'acoustic_files.csv', index=False, encoding='utf-8-sig')
    return records, df


if __name__ == '__main__':
    # Import under the stable module name so process workers can unpickle cached helpers.
    from eda_test_features import prepare as run_prepare
    run_prepare()

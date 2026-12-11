"""Fixed diagnostic contrasts. Official checkpoints and test results stay frozen."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from threadpoolctl import threadpool_limits

from eda_test_features import BAI4, ROOT, OUT, CONFIG, digest, old_helpers, write_json


def summarize(name, scores, files, baseline):
    from word_audio import filename_label
    truth = np.array([filename_label(Path(file))[1] for file in files])
    order = np.argsort(-scores, axis=1, kind='stable') + 1
    ok = order[:, 0] == truth
    before = baseline == truth
    return {'diagnostic': name, 'correct': int(ok.sum()), 'total': len(ok), 'accuracy_pct': 100*float(ok.mean()),
            'top3_pct': 100*float((order[:, :3] == truth[:, None]).any(1).mean()),
            'top5_pct': 100*float((order[:, :5] == truth[:, None]).any(1).mean()),
            'fixed': int((~before & ok).sum()), 'broken': int((before & ~ok).sum()),
            'net': int(ok.sum() - before.sum())}


def e5a():
    sys.path.insert(0, str(BAI4 / 'nhi'))
    import si_stack
    from si_frontend import extract
    from word_audio import read_waveform, wav_paths

    checkpoint = BAI4 / 'nhi/outputs/si_v14_vtln/refit/model_e5a_vtln.joblib'
    checksum = digest(checkpoint)
    bundle = si_stack.load_bundle(checkpoint)
    config = bundle['config']
    paths = wav_paths(BAI4 / 'Dataset_NhanDangTuRoiRac/test')
    files = [p.relative_to(BAI4 / 'Dataset_NhanDangTuRoiRac/test').as_posix() for p in paths]
    configs = [replace(config, vtln_weight=w) for w in (0.0, .5, 1.0)]
    scores = {w: [] for w in (0.0, .5, 1.0)}
    alphas = []
    original = si_stack.choose_warp

    def record_alpha(*args, **kwargs):
        result = original(*args, **kwargs)
        alphas.append(result[0])
        return result

    si_stack.choose_warp = record_alpha
    try:
        with threadpool_limits(limits=1):
            for i, path in enumerate(paths):
                wave = read_waveform(path, config.frontend.audio)
                raw, _ = extract(wave, config.frontend, path)
                result = si_stack.predict_variants(wave, raw, bundle['base'], bundle['warped'], configs, path)
                for spec in configs:
                    scores[spec.vtln_weight].append(result[spec])
                if (i+1) % 52 == 0:
                    print(f'E5a diagnostic: {i+1}/260 WAV', flush=True)
    finally:
        si_stack.choose_warp = original
    assert digest(checkpoint) == checksum and len(alphas) == 260
    scores = {w: np.asarray(value) for w, value in scores.items()}
    saved = pd.read_csv(BAI4 / 'nhi/outputs/si_v14_vtln/test/test_details.csv').set_index('file')
    expected = saved.loc[files, 'predicted_id'].to_numpy()
    assert np.array_equal(scores[.5].argmax(1) + 1, expected)
    target = OUT / 'diagnostics'
    target.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(target / 'e5a_scores.npz', files=np.asarray(files), scores=scores[.5],
                        base_scores=scores[0.0], warped_scores=scores[1.0], alpha=np.asarray(alphas))
    rows = [summarize(f'E5a VTLN w={weight:g}', points, files, expected) for weight, points in scores.items()]
    pd.DataFrame(rows).to_csv(target / 'e5a_branch_diagnostic.csv', index=False, encoding='utf-8-sig')
    write_json(target / 'e5a_check.json', {'original_predictions_match': True, 'model_sha256': checksum,
               'model_unchanged': True, 'note': 'Fixed branch ablation only; no weight selection on test.'})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def crop_features(wave, start, stop):
    from word_audio import complete_mfcc
    samples = np.array(wave, dtype=np.float32, copy=True)
    samples -= samples.mean()
    normalized = samples[start:stop]
    normalized /= np.max(np.abs(normalized))
    signal = librosa.effects.preemphasis(normalized, coef=CONFIG.pre_emphasis)
    pad = max(0, CONFIG.n_fft-len(signal))
    if pad:
        normalized, signal = np.pad(normalized, (0,pad)), np.pad(signal, (0,pad))
    mfcc = librosa.feature.mfcc(y=signal, sr=16000, n_mfcc=13, n_mels=CONFIG.n_mels,
                               n_fft=CONFIG.n_fft, win_length=400, hop_length=160, window='hamming')
    return complete_mfcc(mfcc, normalized, CONFIG, 'fixed VAD diagnostic')


def v10():
    sys.path.insert(0, str(BAI4 / 'kien'))
    from word_audio import extract_waveform_features
    from word_feature_cache import normalize
    from word_hmm import load_model

    manifest = json.loads((OUT / 'feature_manifest.json').read_text())
    records = [r for r in joblib.load(ROOT / manifest['cache']) if r['row']['split'] == 'test']
    files = [r['row']['file'] for r in records]
    checkpoint = BAI4 / 'kien/outputs/v10/model.joblib'
    checksum = digest(checkpoint)
    recognizer, _, _ = load_model(checkpoint)
    saved = np.load(BAI4 / 'outputs/test_kien_2026-12-11/V10/scores.npz')
    assert list(saved['files']) == files
    official = saved['scores']
    before = official.argmax(1) + 1
    variants = {'V10 official adaptive VAD': [], 'V10 diagnostic VAD EDA v2': [],
                'V10 diagnostic trim 30dB': [], 'V10 diagnostic gain x4': []}
    for i, record in enumerate(records):
        row = record['row']
        path = BAI4 / 'Dataset_NhanDangTuRoiRac/test' / row['file']
        wave, _ = sf.read(path, dtype='float32')
        s, t = round(row['diag_start_s']*16000), round(row['diag_stop_s']*16000)
        variants['V10 official adaptive VAD'].append(record['weighted'])
        variants['V10 diagnostic VAD EDA v2'].append(normalize(crop_features(wave, s, t), 'v4'))
        raw, _ = extract_waveform_features(wave, replace(CONFIG, adaptive_vad=False), path)
        variants['V10 diagnostic trim 30dB'].append(normalize(raw, 'v4'))
        gained, _ = extract_waveform_features(wave*4, CONFIG, path)
        variants['V10 diagnostic gain x4'].append(normalize(gained, 'v4'))
    tables, points = [], {}
    with threadpool_limits(limits=1):
        for name, features in variants.items():
            result = np.concatenate([recognizer.score_both(features[i:i+52])[int(recognizer.require_final_state)]
                                     for i in range(0,260,52)])
            points[name] = result
            tables.append(summarize(name, result, files, before))
    np.testing.assert_allclose(points['V10 official adaptive VAD'], official, rtol=1e-12, atol=1e-8)
    assert np.array_equal(points['V10 diagnostic gain x4'].argmax(1), official.argmax(1))
    assert digest(checkpoint) == checksum
    target = OUT / 'diagnostics'
    target.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(target / 'v10_frontend_scores.npz', files=np.asarray(files),
                        **{f'scores_{i}': points[name] for i,name in enumerate(variants)})
    pd.DataFrame(tables).to_csv(target / 'v10_frontend_diagnostic.csv', index=False, encoding='utf-8-sig')
    write_json(target / 'v10_check.json', {'original_scores_match': True, 'model_sha256': checksum,
               'model_unchanged': True, 'gain_x4_top1_invariant': True,
               'gain_x4_max_score_difference': float(np.max(abs(points['V10 diagnostic gain x4']-official))),
               'note': 'VAD settings copied from train EDA and existing trim fallback. No sweep or model selection on test.'})
    print(pd.DataFrame(tables).to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('e5a','v10'))
    args = parser.parse_args()
    (e5a if args.model == 'e5a' else v10)()

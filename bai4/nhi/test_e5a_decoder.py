"""Independent decoder checks: enumerated paths, hmmlearn, and WAV invariance."""

import itertools
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from e5a_decoder import (BAI4, FORWARD_MODEL, _raw_scores, infer, load_bundle,
                         predict_one, viterbi_words)
from si_frontend import apply_cmn, extract
from si_sat import subtract_bias
from si_stack import load_bundle as load_forward
from word_audio import read_waveform, wav_paths


class ViterbiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)
        cls.bundle = load_bundle()
        cls.paths = wav_paths(BAI4 / 'Dataset_NhanDangTuRoiRac/test')

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_score_against_exhaustive_paths(self):
        rng = np.random.default_rng(5)
        emissions = rng.normal(size=(6, 3))
        transition = np.array([[.7, .3, 0.], [0., .4, .6], [0., 0., 1.]])
        values = []
        for states in itertools.product(range(3), repeat=6):
            if states[0] or any(transition[a, b] == 0 for a, b in zip(states[:-1], states[1:])):
                continue
            value = sum(emissions[t, s] for t, s in enumerate(states))
            value += sum(np.log(transition[a, b]) for a, b in zip(states[:-1], states[1:]))
            values.append(value)
        score = viterbi_words(emissions, np.array([0, 3]), np.log(transition.diagonal()),
                              np.log(np.r_[transition.diagonal(1), 1.]))[0]
        self.assertAlmostEqual(score, max(values), places=10)
        self.assertNotAlmostEqual(score, np.logaddexp.reduce(values), places=5)

    def test_all_52_word_scores_against_hmmlearn(self):
        config = self.bundle['config']
        path = self.paths[0]
        raw, _ = extract(read_waveform(path, config.frontend.audio), config.frontend, path)
        for name in ('base', 'warped'):
            branch = self.bundle[name]
            rec = branch['banks'][0][0]
            x = rec.scaler.transform(apply_cmn(raw, config.frontend, branch['mean_target']))
            for bias in branch['prior'][0]:
                shifted = subtract_bias(x, bias)
                expected = [hmm.decode(shifted, algorithm='viterbi')[0] for hmm in rec.models.values()]
                np.testing.assert_allclose(_raw_scores(rec, shifted), expected, atol=1e-6, rtol=1e-10)

    def test_acoustic_checkpoint_and_config_unchanged(self):
        old = load_forward(FORWARD_MODEL)
        for key in ('base', 'warped', 'config', 'train_speakers', 'labels', 'manifest', 'code_hash'):
            self.assertEqual(joblib.hash(old[key]), joblib.hash(self.bundle[key]), key)
        with self.assertRaises(ValueError):
            predict_one(self.paths[0], old)

    def test_40_wavs_shuffle_and_rename(self):
        by_speaker = {}
        for path in self.paths:
            by_speaker.setdefault(path.parent, []).append(path)
        paths = [group[i] for i in range(8) for group in by_speaker.values()]
        self.assertEqual(len(paths), 40)
        baseline = [predict_one(path, self.bundle) for path in paths]
        for seed in (42, 43, 44):
            for i in np.random.default_rng(seed).permutation(len(paths)):
                np.testing.assert_allclose(predict_one(paths[i], self.bundle), baseline[i], atol=1e-9, rtol=0)
        with TemporaryDirectory() as folder:
            for i, path in enumerate(paths):
                target = Path(folder) / f'unlabelled_{i}' / 'recording.wav'
                target.parent.mkdir()
                shutil.copyfile(path, target)
                np.testing.assert_allclose(predict_one(target, self.bundle), baseline[i], atol=1e-9, rtol=0)

    def test_paths_reconstruct_winning_recognition_score(self):
        for i in np.random.default_rng(42).choice(len(self.paths), size=5, replace=False):
            decoded = infer(self.paths[i], self.bundle, trace=True)
            self.assertEqual(decoded['predicted_id'], int(decoded['scores'].argmax()) + 1)
            weight = self.bundle['config'].vtln_weight
            a, b = decoded['branches']
            reconstructed = (1 - weight) * (a['viterbi'] + a['penalty']) / len(a['path'])
            reconstructed += weight * (b['viterbi'] + b['penalty']) / len(b['path'])
            self.assertAlmostEqual(reconstructed, decoded['scores'].max(), places=7)


if __name__ == '__main__':
    unittest.main(verbosity=2)

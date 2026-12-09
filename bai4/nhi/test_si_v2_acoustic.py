"""Kiểm tra đơn vị V10 với pad=0 và forward ghép sil–từ–sil."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hmmlearn import _hmmc
import numpy as np
from scipy.io.wavfile import write
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from si_common import BASELINE, WORD_IDS
from si_frontend import apply_cmn, extract
from si_stack import predict_one as predict_v1
from si_v2.runtime import Recipe, predict_one
from si_v2.silence import composite_scores
from si_v2.training import Expert, initialize_word
from word_audio import read_waveform
from word_hmm import WordRecognizer


class AcousticTest(unittest.TestCase):
    def test_pad_zero_without_silence_equals_v10(self):
        sr = BASELINE.frontend.audio.sample_rate
        axis = np.arange(sr // 2) / sr
        wave = np.r_[np.zeros(sr // 8), 0.7 * np.sin(2 * np.pi * 300 * axis), np.zeros(sr // 8)]
        with TemporaryDirectory() as directory, threadpool_limits(limits=1):
            path = Path(directory) / "sample.wav"
            write(path, sr, (wave * 32767).astype(np.int16))
            samples = read_waveform(path, BASELINE.frontend.audio)
            x = apply_cmn(extract(samples, BASELINE.frontend)[0], BASELINE.frontend)
            scaler = StandardScaler().fit(x)
            z = scaler.transform(x)
            hmm = initialize_word([z], 5, Expert())
            recognizer = WordRecognizer(scaler, {word: hmm for word in WORD_IDS})
            first = {"config": BASELINE, "base": {"mean_target": None, "banks": {0: [recognizer]},
                                                 "prior": None}, "warped": None}
            second = {"plan_version": 2, "recipe": Recipe(),
                      "members": [{"expert": Expert(), "recognizer": recognizer, "sil": None}]}
            np.testing.assert_allclose(predict_one(path, second), predict_v1(path, first), rtol=0, atol=1e-6)

    def test_composite_terminal_score(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(32, 39))
        with threadpool_limits(limits=1):
            model = initialize_word([x], 5, Expert())
            sil = GaussianMixture(2, covariance_type="diag", random_state=42).fit(x)
            recognizer = WordRecognizer(StandardScaler().fit(x), {word: model for word in WORD_IDS})
            sil_score = sil.score_samples(x)
            emission = np.column_stack([sil_score, model._compute_log_likelihood(x), sil_score])
            trans = np.zeros((7, 7))
            trans[0, :2] = [0.95, 0.05]
            trans[1:-1, 1:-1] = model.transmat_
            trans[-2, -2:] = [0.95, 0.05]
            trans[-1, -1] = 1.0
            _, lattice = _hmmc.forward_log(np.eye(1, 7).ravel(), trans, emission)
            correct = np.logaddexp(lattice[-1, -2], lattice[-1, -1])
            np.testing.assert_allclose(composite_scores(recognizer, x, sil, 0.95), correct, rtol=0, atol=1e-8)


if __name__ == "__main__":
    unittest.main()

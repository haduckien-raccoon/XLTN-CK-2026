"""E5a inference with Viterbi scores, including VTLN search and MAP alignment.

The acoustic checkpoint and original Forward experiment remain reproducible.
This module is the decoder used by test_v14.ipynb, not a plotting-only decoder.
"""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

from hmmlearn import _hmmc
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from si_common import BAI4, WORD_IDS, atomic_write, write_bundle
from si_frontend import apply_cmn, extract, from_spectrum, spectrum
from si_sat import bias_terms, map_penalty, subtract_bias
from si_stack import FACTORS, _bank_parameters, load_bundle as load_acoustic_bundle
from word_audio import read_waveform
from word_evaluation import write_csv

OUTPUT_DIR = BAI4 / 'nhi/outputs/si_v14_viterbi'
MODEL_PATH = OUTPUT_DIR / 'refit/model_e5a_viterbi.joblib'
FORWARD_MODEL = BAI4 / 'nhi/outputs/si_v14_vtln/refit/model_e5a_vtln.joblib'


@njit(cache=True)
def viterbi_words(emissions, bounds, stay, advance):
    """Max-product in log space; initial state 0, any terminal state allowed."""
    scores = np.empty(len(bounds) - 1)
    for i in range(len(scores)):
        start, stop = bounds[i], bounds[i + 1]
        lattice = np.full(stop - start, -np.inf)
        lattice[0] = emissions[0, start]
        for t in range(1, len(emissions)):
            for s in range(min(t, len(lattice) - 1), 0, -1):
                lattice[s] = max(lattice[s] + stay[start + s],
                                 lattice[s - 1] + advance[start + s - 1]) + emissions[t, start + s]
            lattice[0] += stay[start] + emissions[t, start]
        scores[i] = np.max(lattice)
    return scores


def _raw_scores(recognizer, standardized, columns=None):
    selected = WORD_IDS if columns is None else [WORD_IDS[col] for col in columns]
    models = tuple(recognizer.models[w] for w in selected)
    first, second, constant, bounds, stay, advance = _bank_parameters(models)
    components = standardized @ first + standardized**2 @ second + constant
    # Sum the GMM components within a state; maximize over HMM state paths.
    emissions = np.logaddexp(components[:, ::2], components[:, 1::2])
    return viterbi_words(emissions, bounds, stay, advance)


def _first_pass(recognizer, standardized, prior, columns=None):
    return np.stack([_raw_scores(recognizer, subtract_bias(standardized, mean), columns)
                     for mean in prior[0]])


def _map_candidate(hmm, x, mean, variance, log_weight, config, terms):
    """Viterbi-state MAP bias updates; GMM responsibility is conditional on that state.

    No Forward score or Forward/Backward state posterior is used at inference.
    Acoustic training remains Baum-Welch, as in the original fitted checkpoint.
    """
    component, target_precision, precision, *_ = terms
    prior_precision = config.tau / variance
    bias = mean.copy()
    for _ in range(config.map_iterations):
        adjusted = component + target_precision @ bias - .5 * (precision @ bias**2)
        emission = np.logaddexp(adjusted[:, :, 0], adjusted[:, :, 1])
        _, states = _hmmc.viterbi(hmm.startprob_, hmm.transmat_, emission)
        frames = np.arange(len(x))
        responsibilities = np.exp(adjusted[frames, states] - emission[frames, states, None])
        occupancy = np.zeros(hmm.weights_.shape)
        np.add.at(occupancy, states, responsibilities)
        denominator = np.einsum('sk,skd->d', occupancy, precision) + prior_precision
        numerator = np.einsum('tk,tkd->d', responsibilities,
                              target_precision[frames, states]) + prior_precision * mean
        bias = numerator / denominator
    adjusted = component + target_precision @ bias - .5 * (precision @ bias**2)
    emission = np.logaddexp(adjusted[:, :, 0], adjusted[:, :, 1])
    score, _ = _hmmc.viterbi(hmm.startprob_, hmm.transmat_, emission)
    penalty = map_penalty(bias, mean, variance, log_weight, config.tau)
    return float(score + penalty), bias, float(penalty)


def _score_branch(raw, branch, config):
    recognizer = branch['banks'][0][0]
    x = recognizer.scaler.transform(apply_cmn(raw, config.frontend, branch['mean_target']))
    prior = branch['prior']
    if prior is None:
        return _raw_scores(recognizer, x), [dict(bias=None, penalty=0., component=None) for _ in WORD_IDS]
    likelihoods = _first_pass(recognizer, x, prior)
    means, variances, weights = prior
    penalties = np.array([map_penalty(m, m, v, w, config.tau)
                          for m, v, w in zip(*prior, strict=True)])
    candidates = likelihoods + penalties[:, None]
    components = candidates.argmax(axis=0)
    scores = candidates.max(axis=0)
    records = [dict(bias=means[c].copy(), penalty=float(penalties[c]), component=int(c))
               for c in components]
    shortlist = np.unique(np.argsort(-likelihoods, axis=1, kind='stable')[:, :config.top_k])
    for col in shortlist:
        hmm = recognizer.models[WORD_IDS[col]]
        terms = bias_terms(hmm, x)
        options = [_map_candidate(hmm, x, m, v, w, config, terms)
                   for m, v, w in zip(means, variances, weights, strict=True)]
        selected = int(np.argmax([option[0] for option in options]))
        score, bias, penalty = options[selected]
        scores[col] = score
        records[col] = dict(bias=bias, penalty=penalty, component=selected)
    return scores, records


def choose_warp(wave, raw, base, config, columns, source):
    power, normalized = spectrum(wave, config.frontend, source)
    recognizer = base['banks'][0][0]
    best = -np.inf
    chosen = (1., raw)
    for factor in FACTORS:
        sequence = raw if factor == 1. else from_spectrum(power, normalized, config.frontend, factor, source)
        x = recognizer.scaler.transform(apply_cmn(sequence, config.frontend, base['mean_target']))
        if base['prior'] is None:
            score = _raw_scores(recognizer, x, columns).max()
        else:
            score = _first_pass(recognizer, x, base['prior'], columns).max()
        objective = score / len(sequence) - .15 * ((factor - 1.) / .05)**2
        if objective > best:
            best, chosen = objective, (factor, sequence)
    return chosen


def _trace(raw, branch, config, word, record, branch_score):
    recognizer = branch['banks'][0][0]
    hmm = recognizer.models[word]
    x = recognizer.scaler.transform(apply_cmn(raw, config.frontend, branch['mean_target']))
    shifted = x if record['bias'] is None else subtract_bias(x, record['bias'])
    score, states = hmm.decode(shifted, algorithm='viterbi')
    np.testing.assert_allclose(score + record['penalty'], branch_score, atol=1e-6, rtol=1e-10)
    assert len(states) == len(raw) and states[0] == 0 and np.isin(np.diff(states), [0, 1]).all()
    emissions = hmm._compute_log_likelihood(shifted)
    direct = np.log(hmm.startprob_[states[0]]) + emissions[np.arange(len(states)), states].sum()
    direct += np.log(hmm.transmat_[states[:-1], states[1:]]).sum()
    np.testing.assert_allclose(direct, score, atol=1e-7)
    return dict(path=states, n_states=hmm.n_components, viterbi=float(score),
                penalty=record['penalty'], branch_score_per_frame=float(branch_score / len(raw)),
                prior_component=record['component'])


def infer(wav, bundle, *, trace=False):
    if bundle.get('decoder') != 'viterbi':
        raise ValueError('Cần gói E5a Viterbi; chạy freeze_viterbi() trước.')
    config = bundle['config']
    wave = read_waveform(Path(wav), config.frontend.audio)
    raw, segment = extract(wave, config.frontend, wav)
    base_scores, base_records = _score_branch(raw, bundle['base'], config)
    columns = np.argsort(-base_scores, kind='stable')[:3]
    alpha, warped = choose_warp(wave, raw, bundle['base'], config, columns, wav)
    warp_scores, warp_records = _score_branch(warped, bundle['warped'], config)
    weight = config.vtln_weight
    scores = (1. - weight) * base_scores / len(raw) + weight * warp_scores / len(warped)
    if scores.shape != (52,) or not np.isfinite(scores).all():
        raise ValueError(f'Cần 52 điểm Viterbi hữu hạn: {wav}')
    if not trace:
        return scores
    word = WORD_IDS[int(scores.argmax())]
    branches = [_trace(raw, bundle['base'], config, word, base_records[word - 1], base_scores[word - 1]),
                _trace(warped, bundle['warped'], config, word, warp_records[word - 1], warp_scores[word - 1])]
    np.testing.assert_allclose((1. - weight) * branches[0]['branch_score_per_frame'] +
                              weight * branches[1]['branch_score_per_frame'], scores[word - 1], atol=1e-9)
    return dict(scores=scores, predicted_id=word, alpha=float(alpha), branches=branches,
                wave=wave, raw=raw, segment=segment)


def predict_one(wav, bundle):
    return infer(wav, bundle)


def freeze_viterbi(source=FORWARD_MODEL, target=MODEL_PATH):
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError('Giữ riêng checkpoint Forward gốc để đối chiếu.')
    bundle = load_acoustic_bundle(source)
    config = bundle['config']
    if config.sat != 'map' or config.bank_tau != 0 or not config.vtln_weight or not bundle['warped']:
        raise ValueError('Bộ giải mã này yêu cầu E5a SAT-MAP, một bank, VTLN bật.')
    for branch in (bundle['base'], bundle['warped']):
        if len(branch['banks'][0]) != 1:
            raise ValueError('E5a cần một recognizer mỗi nhánh.')
        for hmm in branch['banks'][0][0].models.values():
            np.testing.assert_array_equal(hmm.startprob_, np.eye(1, hmm.n_components)[0])
            np.testing.assert_allclose(hmm.transmat_, np.diag(hmm.transmat_.diagonal()) +
                                       np.diag(hmm.transmat_.diagonal(1), 1), atol=0, rtol=0)
            assert hmm.n_mix == 2
    bundle.update(decoder='viterbi', decoder_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  acoustic_source_sha256=sha256(source.read_bytes()).hexdigest(),
                  selection_status='E5a Viterbi: acoustic weights/config inherited; no test tuning',
                  decoder_note='Viterbi word scores, VTLN search and Viterbi-state MAP bias; original acoustic EM unchanged. Historical Forward CV metrics do not describe this decoder.')
    write_bundle(target, bundle)
    return target


def load_bundle(path=MODEL_PATH):
    bundle = load_acoustic_bundle(path)
    if bundle.get('decoder') != 'viterbi' or bundle.get('decoder_source_sha256') != sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('Sai phiên bản decoder Viterbi; đóng gói lại từ checkpoint acoustic gốc.')
    return bundle


def predict_files(paths, bundle, test_dir, directory):
    rows = []
    with threadpool_limits(limits=1):
        for i, path in enumerate(paths):
            started = perf_counter()
            scores = predict_one(path, bundle)
            order = np.asarray(WORD_IDS)[np.argsort(-scores, kind='stable')[:5]]
            rows.append(dict(file=path.relative_to(test_dir).as_posix(), predicted_id=f'{order[0]:02d}',
                             predicted_label=bundle['labels'][order[0]],
                             top5_ids=' '.join(f'{w:02d}' for w in order), ms=1000 * (perf_counter() - started)))
            if (i + 1) % 52 == 0:
                print(f'Viterbi: {i + 1} WAV', flush=True)
    if not rows:
        raise ValueError('Cần ít nhất một WAV.')
    atomic_write(Path(directory) / 'predictions.csv', lambda p: write_csv(p, rows))
    return rows

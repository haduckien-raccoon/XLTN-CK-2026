"""Bank chung và hai bank MAP theo cụm giọng từ người nói train."""

from copy import deepcopy

import numpy as np
from sklearn.cluster import KMeans

from si_common import HIGH, SEED
from word_v7 import _joint_posteriors


def cluster_speakers(original_features, speakers):
    keys = sorted(set(speakers))
    centers = np.stack([np.concatenate([f[:, 1:13] for f, s in zip(original_features, speakers, strict=True)
                                       if s == speaker]).mean(axis=0) for speaker in keys])
    ids = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit_predict(centers)
    groups = ["".join(s for s, i in zip(keys, ids, strict=True) if i == k) for k in (0, 1)]
    agree = sum((s in HIGH) == (i == 0) for s, i in zip(keys, ids, strict=True))
    return dict(zip(keys, ids, strict=True)), {"groups": groups, "f0_agreement": int(max(agree, len(keys) - agree)), "speakers": len(keys)}


def map_banks(recognizer, sequences, words, assignments, taus):
    """Giữ chuyển trạng thái, mix và phương sai, cập nhật mean theo occupancy."""
    standardized = [recognizer.scaler.transform(x) for x in sequences]
    banks = {tau: [recognizer, deepcopy(recognizer), deepcopy(recognizer)] for tau in taus}
    for group in (0, 1):
        for word, model in recognizer.models.items():
            occupancy = np.zeros(model.means_.shape[:2])
            totals = np.zeros_like(model.means_)
            for i in np.flatnonzero((words == word) & (assignments == group)):
                x = standardized[i]
                gamma = _joint_posteriors(model, x)
                occupancy += gamma.sum(axis=0)
                totals += np.einsum("tsm,td->smd", gamma, x)
            for tau, branches in banks.items():
                branches[group + 1].models[word].means_ = (totals + tau * model.means_) / (occupancy[:, :, None] + tau)
    return banks

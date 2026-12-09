"""Regularized fMLLR using frozen HMM posteriors and causal adaptation scopes."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits


DIM = 39
REFRESH = 8
MINIMUM = {"B0":np.inf,"B1":5,"B2":5,"B3":12,"B4":12}
PROPERTIES = {"B0":0,"B1":39,"B2":78,"B3":546,"B4":1560}
QUANTILES = (.40,.65)
RIDGES = (.25,1.)


@dataclass(frozen=True)
class Adaptation:
    family: str
    tactic: str
    ridge: float
    quantile: float
    threshold: float


def confidence(scores, lengths):
    points = scores.max(axis=1)
    best = np.sort(points,axis=1)[:,-2:]
    return (best[:,1]-best[:,0])/lengths


def sufficient(hmm, data):
    """Frame weights for the quadratic M-step of diagonal Gaussian fMLLR."""
    _, posterior = hmm.score_samples(data)
    mu, var = hmm.means_,hmm.covars_
    inv = 1./var
    shape = mu.shape
    precision = inv.reshape(-1,DIM)
    slopes = (mu*inv).reshape(-1,DIM)
    constant = -.5*(np.log(2*np.pi*var)+mu**2*inv).sum(-1)+np.log(hmm.weights_)
    score = -.5*data**2@precision.T + data@slopes.T
    logp = score.reshape(len(data),*shape[:2])+constant
    mass = np.exp(logp-logsumexp(logp,axis=2,keepdims=True))*posterior[:,:,None]
    return mass.reshape(len(data),-1)@precision, mass.reshape(len(data),-1)@slopes


def blocks(family):
    if family=="B3":
        return [np.arange(j,j+13) for j in (0,13,26)]
    return [np.arange(DIM)]


def fit_affine(x, precision, moment, frames, family, ridge):
    """One auxiliary maximum-likelihood update including the log-Jacobian."""
    p = precision/frames
    m = moment/frames
    matrix = np.eye(DIM)
    bias = np.zeros(DIM)
    p0 = p.sum(0)
    v0 = m.sum(0)
    px = (p*x).sum(0)
    if family=="B1":
        bias = (v0-px)/(p0+ridge)
    elif family=="B2":
        curvature = (p*x*x).sum(0)+ridge-px**2/(p0+ridge)
        linear = (m*x).sum(0)+ridge-px*v0/(p0+ridge)
        scale = (linear+np.sqrt(linear**2+4*curvature))/(2*curvature)
        scale = np.clip(scale,.75,1.25)
        matrix = np.diag(scale)
        bias = (v0-px*scale)/(p0+ridge)
    else:
        for ids in blocks(family):
            aug = np.column_stack([x[:,ids],np.ones(len(x))])
            target = np.column_stack([np.eye(len(ids)),np.zeros(len(ids))])
            quadratic = np.einsum("dit,tj->dij",p[:,ids].T[:,None,:]*aug.T[None,:,:],aug,optimize=True)
            linear = m[:,ids].T@aug

            def objective(flat):
                a = flat.reshape(target.shape)
                left = a[:,:-1]
                sign, logdet = np.linalg.slogdet(left)
                if sign<=0 or not np.isfinite(logdet):
                    return 1e20+np.square(a-target).sum(), (2*(a-target)).ravel()
                fitted = np.einsum("dij,dj->di",quadratic,a)
                delta = a-target
                value = .5*np.sum(a*fitted)-np.sum(a*linear)-logdet + .5*ridge*np.square(delta).sum()
                gradient = fitted-linear+ridge*delta
                gradient[:,:-1] -= np.linalg.inv(left).T
                return value,gradient.ravel()

            result = minimize(objective,target.ravel(),jac=True,method="L-BFGS-B",
                              options={"maxiter":18,"ftol":1e-8})
            affine = result.x.reshape(target.shape)
            matrix[np.ix_(ids,ids)],bias[ids] = affine[:,:-1],affine[:,-1]
    bias = np.clip(bias,-.5,.5)
    singular = np.linalg.svd(matrix,compute_uv=False)
    sign, logdet = np.linalg.slogdet(matrix)
    if not np.isfinite(singular).all() or sign<=0 or singular.min()<.65 or singular.max()>1.45:
        return None
    changed = x@matrix.T+bias
    delta = matrix-np.eye(DIM)
    # Validate the actual auxiliary objective including the safety clipping.
    difference = .5*np.sum(p*(changed**2-x**2))-np.sum(m*(changed-x))-logdet
    difference += .5*ridge*(np.square(delta).sum()+np.square(bias).sum())
    if not np.isfinite(difference) or difference>1e-8:
        return None
    return matrix,bias


def adaptation_windows(groups,order,mode):
    for who in sorted(set(groups)):
        idx = np.flatnonzero(groups==who)
        idx = idx[np.argsort(order[idx],kind="stable")]
        if mode=="batch":
            yield idx,idx
        elif mode=="online":
            for i in range(REFRESH,len(idx),REFRESH):
                yield idx[:i],idx[i:i+REFRESH]


def fit_window(indices, scores, lengths, sequences, models, spec, cache, transformed=None):
    gaps = confidence(scores,lengths)
    accepted = indices[gaps[indices]>=spec.threshold]
    if len(accepted)<MINIMUM[spec.family]:
        return None
    ranked = np.argsort(-scores.max(1)[accepted],axis=1,kind="stable")
    obs, all_precision, all_moments = [],[],[]
    mass = 0.
    for rank,i in enumerate(accepted):
        words = ranked[rank,:3] if spec.tactic=="T3" else ranked[rank,:1]
        probability = softmax(scores[i].max(0)[words]/lengths[i]/.7)
        if spec.tactic=="T2":
            probability *= np.clip(1+gaps[i]/max(.1,spec.threshold),1,3)
        data = sequences[i]
        precision,moment = np.zeros_like(data),np.zeros_like(data)
        for word,w in zip(words,probability,strict=True):
            bank = int(scores[i,:,word].argmax())
            key = (int(i),bank,int(word))
            if transformed is None:
                if key not in cache:
                    cache[key] = sufficient(models[bank][int(word)+1],data)
                p,m = cache[key]
            else:
                p,m = sufficient(models[bank][int(word)+1],transformed[i])
            precision += w*p
            moment += w*m
        mass += len(data)*probability.sum()
        obs.append(data)
        all_precision.append(precision)
        all_moments.append(moment)
    return fit_affine(np.concatenate(obs),np.concatenate(all_precision),np.concatenate(all_moments),
                      mass,spec.family,spec.ridge)


def transformed(seq,affine):
    return seq@affine[0].T+affine[1]


def adapt(sequences, models, engine, baseline, speaker, order, mode, spec, cache=None,
          *, score_fn=None, return_features=False):
    output = baseline.copy()
    used = np.zeros(len(sequences),dtype=bool)
    lengths = np.asarray([len(x) for x in sequences])
    if spec.family=="B0" or mode=="inductive":
        return (output, used, sequences) if return_features else (output, used)
    if score_fn is None:
        from r05_inputs import score_sequences

        score_fn = score_sequences
    updates, rows = [],[]
    moments = {} if cache is None else cache
    with threadpool_limits(limits=1):
        for history,future in adaptation_windows(speaker,order,mode):
            fit = fit_window(history,baseline,lengths,sequences,models,spec,moments)
            if fit is None:
                continue
            if spec.tactic=="T4":
                previous = {i:transformed(sequences[i],fit) for i in history}
                new = baseline.copy()
                new[history] = score_fn(engine,list(previous.values()))
                refined = fit_window(history,new,lengths,sequences,models,spec,moments,previous)
                if refined is not None:
                    fit = refined
            for i in future:
                updates.append(transformed(sequences[i],fit))
                rows.append(i)
    if rows:
        idx = np.asarray(rows)
        points = score_fn(engine,updates)
        if spec.tactic=="T5":
            enough = confidence(points,lengths[idx]) >= confidence(baseline[idx],lengths[idx])+.05
            idx,points = idx[enough],points[enough]
            updates = [x for x, keep in zip(updates, enough, strict=True) if keep]
        output[idx] = points
        used[idx] = True
    if return_features:
        features = list(sequences)
        if rows:
            for i, x in zip(idx, updates, strict=True):
                features[i] = x
        return output, used, features
    return output,used

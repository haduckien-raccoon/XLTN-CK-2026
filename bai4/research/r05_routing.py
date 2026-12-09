"""Score calibration and regularized speaker bank routing."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax, xlogy
import torch
from torch.nn import functional as F

from r05_inputs import context_values

SIMPLE = ("A1","A2","A3","A4")
TEMPERATURES = (.25,.75,2.)
RIDGES = (.03,.20)
DRO_RATES = (.05,.2)


@dataclass
class Routing:
    points: np.ndarray
    design: np.ndarray
    temperature_targets: dict


def bank_scale(training,mode):
    per_frame = training[f"{mode}_scores"]/training["frames"][:,None,None]
    return np.maximum(np.median(per_frame.std(axis=2),axis=0), 1e-3)


def representation(data, mode, scale, order=None):
    raw = data[f"{mode}_scores"]/data["frames"][:,None,None]
    calibrated = (raw-raw.mean(axis=2,keepdims=True))/scale[None,:,None]
    margin = np.sort(calibrated,axis=2)[:,:,-1]-np.sort(calibrated,axis=2)[:,:,-2]
    confidence = softmax(calibrated/.45,axis=2)
    entropy = -np.sum(xlogy(confidence,confidence),axis=2)/np.log(calibrated.shape[2])
    top = raw.max(axis=2)
    top -= top.mean(axis=1,keepdims=True)
    args = (np.ones(len(raw)),data["speaker"],data["arrival"] if order is None else order,mode)
    preferred = context_values(top,*args)
    certainty = -context_values(entropy,*args)
    size = np.column_stack([data[f"{mode}_distance"], np.ones(len(raw))])
    distance = -size
    global_bank = np.broadcast_to(np.asarray([0,0,1]), distance.shape)
    design = np.stack([distance,preferred,certainty,top,margin,global_bank],axis=-1)
    design -= design.mean(axis=1,keepdims=True)
    return Routing(calibrated,design,{"A2":distance,"A3":preferred,"A4":certainty})


def fusion(points, weights):
    return np.einsum("nbw,nb->nw",points,weights)


def simple(routing, kind, temperature=1.):
    if kind=="A1":
        weight = np.full(routing.points.shape[:2],1/3)
    else:
        weight = softmax(routing.temperature_targets[kind]/temperature,axis=1)
    return fusion(routing.points,weight),weight


def fit_gate(routing, truth, speaker, ridge, eta):
    # The six coefficients are shared between banks. Only a global-bank indicator differs.
    spread = np.maximum(routing.design.std(axis=(0,1)),1e-6)
    design = torch.as_tensor(routing.design/spread,dtype=torch.float64)
    points = torch.as_tensor(routing.points,dtype=torch.float64)
    label = torch.as_tensor(truth.astype(np.int64)-1)
    groups, idx = np.unique(speaker,return_inverse=True)
    mask = torch.as_tensor(np.eye(len(groups))[idx].T,dtype=torch.float64)
    mask = mask/mask.sum(dim=1,keepdim=True)
    coeff = torch.nn.Parameter(torch.zeros(design.shape[-1],dtype=torch.float64))
    optim = torch.optim.Adam([coeff],lr=.035)
    logits = torch.zeros(len(groups),dtype=torch.float64)
    for _ in range(110):
        optim.zero_grad(set_to_none=True)
        weights = torch.softmax(design@coeff,dim=1)
        scores = torch.einsum("nbw,nb->nw",points,weights)*3.
        group_loss = mask@F.cross_entropy(scores,label,reduction="none")
        with torch.no_grad():
            logits += eta*group_loss.detach()
            logits -= logits.max()
        q = torch.softmax(logits,dim=0)
        loss = torch.dot(group_loss,q)+ridge*coeff.square().sum()
        loss.backward()
        optim.step()
    if not torch.isfinite(coeff).all():
        raise ValueError("Learned routing produced non-finite coefficients.")
    return (coeff.detach().numpy()/spread,
            {str(person):float(w) for person,w in zip(groups,q.tolist(),strict=True)})


def fitted(routing, coef):
    weight = softmax(routing.design@coef,axis=1)
    return fusion(routing.points,weight),weight

"""Build label-blind routing features under inductive, online and batch CMN."""

import argparse
from pathlib import Path

from joblib import load
import numpy as np
import torch

from common import digest, fingerprint, read_json, write_json, write_npz
from r01_inputs import FOLDS, add_inputs, outer_record
from r03_features import tasks
from r03_inputs import load_trained, model_key, setup
from r04_data import pack
from r04_engine import BANKS, BankedHMM, tensors
from r04_train import bank_scores
import v12
from word_audio import WORD_IDS
from word_v12 import fit_clusters

PROTOCOLS = ("inductive", "online", "batch")
SEED = 42


def parameters(model):
    banks = v12.banks(model)
    counts = np.asarray([x.n_components for x in banks["global"].values()])
    words, width = len(counts), int(counts.max())
    mu = np.zeros((3, words, width, 2, 39))
    variance = np.ones(mu.shape[1:])
    weights = np.full(mu.shape[1:-1], .5)
    stay = np.zeros((words, width))
    for j,(word,k) in enumerate(zip(WORD_IDS,counts,strict=True)):
        h = banks["global"][word]
        variance[j,:k], weights[j,:k] = h.covars_, h.weights_
        stay[j,:k-1] = np.log(h.transmat_.diagonal()[:-1]/h.transmat_.diagonal(1))
        for b,key in enumerate(BANKS):
            mu[b,j,:k] = banks[key][word].means_
    return mu, variance, weights, stay, counts


def arrival(speakers, seed=SEED):
    order = np.zeros(len(speakers),dtype=int)
    for j,person in enumerate(sorted(set(speakers))):
        visits = np.flatnonzero(speakers==person)
        order[np.random.default_rng(np.random.SeedSequence([seed,j])).permutation(visits)] = np.arange(len(visits))
    return order


def context_values(vec, size, speakers, order, mode, minimum=1, fallback=None):
    output = np.asarray(vec).copy()
    for who in sorted(set(speakers)):
        idx = np.flatnonzero(speakers==who)
        idx = idx[np.argsort(order[idx],kind="stable")]
        weighted = vec[idx] * size[idx,None]
        if mode=="batch":
            output[idx] = weighted.sum(0)/size[idx].sum()
        elif mode=="online":
            cumulative = np.cumsum(weighted,axis=0)
            mass = np.cumsum(size[idx])
            for i,row in enumerate(idx):
                if i>=minimum:
                    output[row] = cumulative[i-1]/mass[i-1]
                elif fallback is not None:
                    output[row] = fallback
        elif fallback is not None:
            output[idx] = fallback
    return output


def prepare_query(part, model, clusters, mode, order):
    raw = [part["features"][i] for i in range(len(part["file"]))]
    sizes = np.asarray([len(x) for x in raw])
    means = np.asarray([x.mean(axis=0) for x in raw])
    speaker = part["speaker"]
    norm = model["common"].normalization
    cmn = context_values(means,sizes,speaker,order,mode,norm["n_min"],norm["train_mu"])
    # V12 N1 subtracts the CMN point before the inherited train scaler.
    if norm["mode"] != "N1":
        raise ValueError("R05 requires the frozen N1 normalization.")
    x = [model["common"].scaler.transform(seq-center) for seq,center in zip(raw,cmn,strict=True)]
    static = context_values(means[:,1:13],sizes,speaker,order,mode)
    distance = ((clusters["scaler"].transform(static)[:,None]-clusters["centers"][None])**2).mean(axis=-1)
    return x, distance


def score_sequences(engine, seq):
    # Labels deliberately omitted from the scorer.
    dummy = {"word_id":np.ones(len(seq),dtype=np.int64), "speaker":np.zeros(len(seq)), "file":tuple(range(len(seq)))}
    sample = pack(seq,dummy,engine.anchor_mean.device,engine.anchor_mean.dtype)
    return bank_scores(engine,sample)


def location(args):
    previous = setup(args)
    _, baseline, _, feature_id, _, _, hmm_root = previous
    key = {"baseline":read_json(baseline/"manifest.json")["run_id"], "features":feature_id,
           "oof_checkpoints":hmm_root.name,"source":digest(Path(__file__)), "seed":SEED,
           "torch":torch.__version__,"device":args.device}
    root = args.output.resolve()/"r05"/"inputs"/fingerprint(key)[:20]
    write_json(root/"manifest.json",key)
    return previous,root


def path_for(root, excluded, group):
    return root/("outer" if not excluded else model_key(excluded))/f"group{group}.npz"


def partition(previous, excluded, group):
    _, baseline, paths, feature_id, calibration, old_models, hmm_root = previous
    record, reference, checksum = outer_record(paths[group-1],group,feature_id,baseline)
    if excluded:
        trained, model, source = load_trained(hmm_root,calibration,old_models,excluded)
        if group not in excluded or set(record["validation"]["speaker"]) & set(source["train_speakers"]):
            raise ValueError("A held speaker was used to fit its V12 checkpoint.")
        return trained["train"], record["validation"], model, parameters(model), source["model_sha256"], None
    model_path = baseline/f"fold{group}"/"model.joblib"
    source = read_json(model_path.parent/"fit.json")
    if digest(model_path)!=source["model_sha256"]:
        raise ValueError("Outer baseline checkpoint changed.")
    path = baseline/"internals/folds-1-2-3-4-5"/f"fold{group}"/"parameters.npz"
    return record["train"], record["validation"], load(model_path), tensors(path,WORD_IDS), checksum, reference


def get(path):
    meta = read_json(path.with_suffix(".json"))
    if meta["sha256"] != digest(path):
        raise ValueError("R05 input cache checksum failed.")
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def build(args):
    previous, root = location(args)
    print(f"R05 inputs · {root}",flush=True)
    for excluded,group in tasks():
        path = path_for(root,excluded,group)
        if path.with_suffix(".json").exists():
            get(path)
            continue
        train, val, model, arrays, checksum, frozen = partition(previous,excluded,group)
        clusters = fit_clusters(train,2)
        scorer = BankedHMM(arrays,"M0",device=args.device,dtype=torch.float32)
        order = arrival(val["speaker"])
        meta = {"file_id":np.asarray(val["file"]), "truth":val["word_id"],"speaker":val["speaker"],
                "frames":np.diff(val["features"].boundaries),"arrival":order}
        for mode in PROTOCOLS:
            seq, distance = prepare_query(val,model,clusters,mode,order)
            points = score_sequences(scorer,seq)
            if mode=="batch" and frozen is not None:
                reference = frozen["bank_scores"].transpose(1,0,2)
                if not np.allclose(points,reference,atol=.03,rtol=0) or not np.array_equal(
                    points.max(1).argmax(1), reference.max(1).argmax(1),
                ):
                    raise ValueError("Batch A0 disagrees with V12-D1.")
                points = reference
            meta[f"{mode}_scores"],meta[f"{mode}_distance"] = points,distance
        write_npz(path,**meta)
        write_json(path.with_suffix(".json"),{"sha256":digest(path),"baseline_checkpoint":checksum,
                                             "excluded_groups":list(excluded),"evaluation_group":group})
        print(f"{path.parent.name}/{path.stem} · 3 protocols",flush=True)


def arguments(**kwargs):
    parser = argparse.ArgumentParser(description=__doc__,**kwargs)
    add_inputs(parser)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


if __name__=="__main__":
    args = arguments().parse_args()
    torch.set_num_threads(args.jobs)
    torch.set_float32_matmul_precision("highest")
    build(args)

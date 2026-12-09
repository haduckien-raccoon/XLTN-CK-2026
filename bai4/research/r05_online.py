"""Test sensitivity to online arrival order while keeping R05 settings fixed."""

from pathlib import Path

import numpy as np
import torch

from common import read_json, write_csv
from r01_inputs import FOLDS
from r04_engine import BankedHMM
from r05 import metrics
from r05_adapt import Adaptation, adapt
from r05_inputs import arguments, arrival, fit_clusters, partition, prepare_query, score_sequences
from r03_inputs import setup
import v12

METHODS = ("B2","T4","T-selected")


def evaluate(args):
    previous = setup(args)
    root = args.run.resolve()
    if read_json(root/"manifest.json")["folds"] != list(FOLDS):
        raise ValueError("Use the complete five-fold R05 run.")
    totals = []
    for seed in args.seeds:
        speaker,truth,base = [],[],[]
        output = {"A0":[],"B2":[],"T4":[],"T-selected":[]}
        for fold in FOLDS:
            target = root/f"fold{fold}"/"online"
            settings = read_json(target/"selected.json")["adaptation"]
            train,val,frozen,arrays,_,_ = partition(previous,(),fold)
            index = arrival(val["speaker"],seed)
            x,_ = prepare_query(val,frozen,fit_clusters(train,2),"online",index)
            bank = list(v12.banks(frozen).values())
            engine = BankedHMM(arrays,"M0",device=args.device,dtype=torch.float32)
            points = score_sequences(engine,x)
            speaker.append(val["speaker"])
            truth.append(val["word_id"])
            base.append(points.max(1).argmax(1)+1)
            output["A0"].append(points.max(1))
            for name in METHODS:
                spec = Adaptation(**settings[name])
                value,_ = adapt(x,bank,engine,points,val["speaker"],index,"online",spec)
                output[name].append(value.max(1))
        for name,parts in output.items():
            totals.append({"seed":seed,"method":name,**metrics(np.concatenate(parts),np.concatenate(truth),
                          np.concatenate(base),np.concatenate(speaker))})
        print(f"R05 Online seed {seed} · " + " · ".join(f"{x['method']}={x['correct']}" for x in totals[-4:]),
              flush=True)
    write_csv(root/"online_order.csv",totals)


if __name__=="__main__":
    parser = arguments()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[43,44])
    args = parser.parse_args()
    if args.jobs<1 or len(set(args.seeds))!=len(args.seeds):
        parser.error("Use positive jobs and distinct seeds.")
    torch.set_num_threads(args.jobs)
    torch.set_float32_matmul_precision("highest")
    evaluate(args)

"""Nested evaluation of R05 bank routing, fMLLR, test-time adaptation and Group DRO."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score
import torch

from common import digest, fingerprint, read_json, write_csv, write_json, write_npz
from r01_inputs import FOLDS
from r03_inputs import next_group
from r04_engine import BankedHMM
import r05_adapt as fm
import r05_inputs as inputs
import r05_routing as routing
import v12


def stack(blocks):
    return {key:np.concatenate([d[key] for d in blocks]) for key in blocks[0]}


def split(root, fold):
    held = next_group(fold)
    def get(g,excluded):
        return inputs.get(inputs.path_for(root,excluded,g))
    meta = stack([get(g,(fold,held,g)) for g in FOLDS if g not in (fold,held)])
    tune = get(held,(fold,held))
    train = stack([get(g,(fold,g)) for g in FOLDS if g!=fold])
    outer = get(fold,())
    a,b,c,d = [set(x["speaker"]) for x in (meta,tune,train,outer)]
    if len(a)!=12 or len(b)!=4 or len(c)!=16 or len(d)!=4 or a&b or a|b!=c or c&d:
        raise ValueError("R05 speakers must be disjoint in both layers.")
    return meta,tune,train,outer


def metrics(scores, gold, base, speaker):
    ranks = np.argsort(-scores,axis=1,kind="stable")+1
    ok, old = ranks[:,0]==gold,base==gold
    plus, minus = int((ok&~old).sum()),int((~ok&old).sum())
    accuracy = [float(ok[speaker==g].mean()) for g in sorted(set(speaker))]
    return {"correct":int(ok.sum()),"n":len(gold),"accuracy":float(ok.mean()),
            "fixed":plus,"broken":minus,"net_gain":plus-minus,"changed":int((ranks[:,0]!=base).sum()),
            "speaker_macro_accuracy":float(np.mean(accuracy)),"worst_speaker":min(accuracy),
            "bottom_quartile_speaker_accuracy":float(np.mean(sorted(accuracy)[:max(1,len(accuracy)//4)])),
            "top3":float((ranks[:,:3]==gold[:,None]).any(1).mean()),
            "top5":float((ranks[:,:5]==gold[:,None]).any(1).mean()),
            "macro_f1":float(f1_score(gold,ranks[:,0],labels=np.arange(1,53),average="macro",zero_division=0)),
            **{f"{g}_correct":int(ok[speaker==g].sum()) for g in ("I","K")}}


def prefer(row):
    return row["net_gain"],-row["broken"],row["worst_speaker"],-row["changed"]


def assess(scores, data, mode):
    reference = data[f"{mode}_scores"].max(1).argmax(1)+1
    return metrics(scores,data["truth"],reference,data["speaker"])


def choose_routing(meta, validation, mode):
    scale = routing.bank_scale(meta,mode)
    learning = routing.representation(meta,mode,scale)
    dev = routing.representation(validation,mode,scale)
    baseline = validation[f"{mode}_scores"].max(1)
    rows = [{"method":"A0","setting":{},"metrics":assess(baseline,validation,mode)}]
    trials = {}
    for name in routing.SIMPLE:
        current = []
        for temp in ((1.,) if name=="A1" else routing.TEMPERATURES):
            result,_ = routing.simple(dev,name,temp)
            current.append({"method":name,"setting":{"temperature":temp},"metrics":assess(result,validation,mode)})
        rows.extend(current)
        trials[name] = max(current,key=lambda row:prefer(row["metrics"]))
    gates = []
    for ridge in routing.RIDGES:
        coeff,_ = routing.fit_gate(learning,meta["truth"],meta["speaker"],ridge,0.)
        points,_ = routing.fitted(dev,coeff)
        gates.append({"method":"A5","setting":{"ridge":ridge,"eta":0.},"metrics":assess(points,validation,mode)})
    rows.extend(gates)
    trials["A5"] = max(gates,key=lambda row:prefer(row["metrics"]))
    dro = []
    for eta in routing.DRO_RATES:
        ridge = trials["A5"]["setting"]["ridge"]
        coeff,_ = routing.fit_gate(learning,meta["truth"],meta["speaker"],ridge,eta)
        points,_ = routing.fitted(dev,coeff)
        dro.append({"method":"A5-DRO","setting":{"ridge":ridge,"eta":eta},"metrics":assess(points,validation,mode)})
    rows.extend(dro)
    trials["A5-DRO"] = max(dro,key=lambda row:(row["metrics"]["worst_speaker"],prefer(row["metrics"])))
    trials["A-selected"] = max([rows[0],*(trials[key] for key in (*routing.SIMPLE,"A5"))],
                               key=lambda row:prefer(row["metrics"]))
    return trials,rows


def apply_routing(training, query, mode, chosen):
    scale = routing.bank_scale(training,mode)
    learning = routing.representation(training,mode,scale)
    current = routing.representation(query,mode,scale)
    results, weights, seconds, coefficients = {},{},{},{}
    for name,row in chosen.items():
        design,method = row["setting"],row["method"]
        if method in ("A5","A5-DRO"):
            coef,speaker_weight = routing.fit_gate(learning,training["truth"],training["speaker"],**design)
            coefficients[name] = {"coefficients":coef.tolist(),"training_speaker_weights":speaker_weight}
        tick = perf_counter()
        if method=="A0":
            value,weight = query[f"{mode}_scores"].max(1), np.zeros(current.points.shape[:2])
        elif method in routing.SIMPLE:
            value,weight = routing.simple(current,method,design["temperature"])
        else:
            value,weight = routing.fitted(current,coef)
        seconds[name] = perf_counter()-tick
        results[name],weights[name] = value,weight
    return results,weights,seconds,coefficients


def adaptation_source(previous, excluded, group, mode, data, device):
    train,val,frozen,arrays,_,_ = inputs.partition(previous,excluded,group)
    if not np.array_equal(val["file"],data["file_id"]):
        raise ValueError("R05 MFCC files differ from its scores.")
    seq,_ = inputs.prepare_query(val,frozen,inputs.fit_clusters(train,2),mode,data["arrival"])
    engine = BankedHMM(arrays,"M0",device=device,dtype=torch.float32)
    models = list(v12.banks(frozen).values())
    return seq,models,engine


def choose_adaptation(training, development, mode, source):
    base = development[f"{mode}_scores"]
    if mode=="inductive":
        skip = fm.Adaptation("B0","T1",1.,0.,0.)
        return {m:skip for m in ("B1","B2","B3","B4","T1","T2","T3","T4","T5","T-selected")},[]
    margin = fm.confidence(training[f"{mode}_scores"],training["frames"])
    cutoffs = {q:float(np.quantile(margin,q)) for q in fm.QUANTILES}
    seq,models,engine = source
    experiments, rows, cache, evaluated = {},[],{},{}
    def test(spec):
        if spec not in evaluated:
            points, used = fm.adapt(seq,models,engine,base,development["speaker"],development["arrival"],mode,spec,cache)
            evaluated[spec] = {"setting":asdict(spec),"metrics":assess(points.max(1),development,mode),
                               "accepted":int(used.sum())}
            rows.append(evaluated[spec])
        return spec
    for family in ("B1","B2","B3","B4"):
        grid = [test(fm.Adaptation(family,"T1",l,q,cutoffs[q]))
                for l in (fm.RIDGES if family in ("B1","B2") else (1.,)) for q in fm.QUANTILES]
        experiments[family] = max(grid,key=lambda spec:prefer(evaluated[spec]["metrics"]))
    base_spec = max([experiments["B1"],experiments["B2"]],key=lambda spec:prefer(evaluated[spec]["metrics"]))
    for tactic in ("T1","T2","T3","T4","T5"):
        experiments[tactic] = test(fm.Adaptation(base_spec.family,tactic,base_spec.ridge,
                                                 base_spec.quantile,base_spec.threshold))
    winner = max([experiments[f"T{i}"] for i in range(1,6)],key=lambda spec:prefer(evaluated[spec]["metrics"]))
    experiments["T-selected"] = winner if evaluated[winner]["metrics"]["net_gain"]>0 else fm.Adaptation("B0","T1",1.,0.,0.)
    return experiments,rows


def evaluate_fold(args, previous, cache, target, fold):
    if (target/"metrics.json").exists():
        return
    meta,tune,train,part = split(cache,fold)
    cal = next_group(fold)
    print(f"outer fold{fold} · nested R05",flush=True)
    rows = []
    for mode in inputs.PROTOCOLS:
        path = target/mode
        selected,route_trials = choose_routing(meta,tune,mode)
        route,weights,elapsed,coeff = apply_routing(train,part,mode,selected)
        source_dev = None if mode=="inductive" else adaptation_source(previous,(fold,cal),cal,mode,tune,args.device)
        adapted,adapt_trials = choose_adaptation(meta,tune,mode,source_dev)
        if mode!="inductive":
            seq,models,engine = adaptation_source(previous,(),fold,mode,part,args.device)
        reference = part[f"{mode}_scores"]
        points = {"A0":reference.max(1),"B0":reference.max(1),**route}
        used = {"A0":0,"B0":0,**{k:len(part["truth"]) if selected[k]["method"]!="A0" else 0 for k in route}}
        fitted = {}
        for name,spec in adapted.items():
            if spec not in fitted:
                start = perf_counter()
                if mode=="inductive":
                    value,accepted = reference,np.zeros(len(reference),dtype=bool)
                else:
                    value,accepted = fm.adapt(seq,models,engine,reference,part["speaker"],part["arrival"],mode,spec)
                fitted[spec] = value.max(1),int(accepted.sum()),perf_counter()-start
            points[name],used[name],elapsed[name] = fitted[spec]
        for name,value in points.items():
            row = {"fold":fold,"protocol":mode,"method":name,**assess(value,part,mode),
                   "adapted_or_routed":used[name],"extra_ms_per_wav":1000*elapsed.get(name,0.)/len(value)}
            rows.append(row)
        write_npz(path/"scores.npz",**points,truth=part["truth"],speaker=part["speaker"],
                  arrival=part["arrival"],file_id=part["file_id"])
        write_npz(path/"bank_weights.npz",**weights)
        write_json(path/"selected.json",{"routing":selected,"coefficients":coeff,
                                         "adaptation":{k:asdict(v) for k,v in adapted.items()}})
        write_json(path/"inner.json",{"routing":route_trials,"adaptation":adapt_trials})
        print(f"fold{fold} {mode} · A0 {assess(points['A0'],part,mode)['correct']} · "
              f"A-selected {assess(points['A-selected'],part,mode)['correct']} · "
              f"T-selected {assess(points['T-selected'],part,mode)['correct']}",flush=True)
    write_json(target/"metrics.json",rows)


def report(root,folds):
    rows = [row for f in folds for row in read_json(root/f"fold{f}"/"metrics.json")]
    summary,speakers,predictions = [],[],[]
    for mode in inputs.PROTOCOLS:
        files = []
        for fold in folds:
            with np.load(root/f"fold{fold}"/mode/"scores.npz",allow_pickle=False) as data:
                files.append(dict(data))
        merged = stack(files)
        truth,speaker = merged["truth"],merged["speaker"]
        base = merged["A0"].argmax(1)+1
        for method,scores in merged.items():
            if method in ("truth","speaker","arrival","file_id"):
                continue
            chosen = [r for r in rows if r["protocol"]==mode and r["method"]==method]
            result = metrics(scores,truth,base,speaker)
            prediction = scores.argmax(1)+1
            summary.append({"protocol":mode,"method":method,**result,
                            "adapted_or_routed":sum(r["adapted_or_routed"] for r in chosen),
                            "extra_ms_per_wav":float(np.mean([r["extra_ms_per_wav"] for r in chosen]))})
            for who in sorted(set(speaker)):
                idx = speaker==who
                speakers.append({"protocol":mode,"method":method,"speaker":str(who),
                                 **metrics(scores[idx],truth[idx],base[idx],speaker[idx])})
            predictions.extend({"protocol":mode,"method":method,"file_id":str(f),"speaker":str(s),
                                "arrival":int(a),"truth":int(y),"prediction":int(p)}
                               for f,s,a,y,p in zip(merged["file_id"],speaker,merged["arrival"],truth,prediction,strict=True))
    write_csv(root/"summary.csv",summary)
    write_csv(root/"by_fold.csv",rows)
    write_csv(root/"by_speaker.csv",speakers)
    write_csv(root/"predictions.csv",predictions)


if __name__=="__main__":
    parser = inputs.arguments()
    parser.add_argument("--folds",type=int,nargs="+",choices=FOLDS,default=FOLDS)
    args = parser.parse_args()
    if args.jobs<1 or len(set(args.folds))!=len(args.folds):
        parser.error("Use positive jobs and distinct folds.")
    torch.set_num_threads(args.jobs)
    torch.set_float32_matmul_precision("highest")
    previous,cache = inputs.location(args)
    key = {"input_cache":cache.name,"folds":sorted(args.folds),"device":args.device,
           "code":{p.name:digest(p) for p in map(Path,(__file__,fm.__file__,routing.__file__))}}
    root = args.output.resolve()/"r05"/"runs"/fingerprint(key)[:20]
    write_json(root/"manifest.json",key)
    print(f"R05 · {root}",flush=True)
    for fold in sorted(args.folds):
        evaluate_fold(args,previous,cache,root/f"fold{fold}",fold)
    report(root,sorted(args.folds))
    print(f"R05 · results {root/'summary.csv'}",flush=True)

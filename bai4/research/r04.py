"""Verify P06 parity, screen on inner speakers, and evaluate R04 on outer folds."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from common import atomic_file, digest, fingerprint, write_csv, write_json, write_npz, read_json
from r01_inputs import FOLDS, add_inputs
import r04_data as data
import r04_engine as engine
import r04_train as train

ARMS = ("M0", "MMI-raw", "MMI-reg", "MMI-hard", "MMI-B2", "MMI-B3", "MMI-balanced", "MMI-selected",
        "D1-CE", "Policy")


def verify(args, device):
    resolved = data.resolve(args, require_graph=False)
    checks = engine.small_forward_check()
    rows, entries = [], []
    for fold in args.folds:
        record, prior, model, arrays, params = data.partition(resolved, fold, False)
        samples = data.prepared_validation(record, model, device, torch.float64)
        frozen = engine.BankedHMM(arrays, "M0", device=device, dtype=torch.float64)
        frozen.verify()
        banks = train.bank_scores(frozen, samples, batch_size=16)
        baseline = prior["bank_scores"].transpose(1,0,2)
        if not np.array_equal(prior["bank_names"], engine.BANKS):
            raise ValueError("HMM bank order differs from V12.")
        maximum = float(np.max(np.abs(baseline - banks)))
        predicted = train.decisions(banks)
        original = prior["scores"].argmax(axis=1) + 1
        if maximum > 1e-7 or not np.array_equal(predicted, original):
            raise ValueError(f"V12 parity failed at fold {fold}: {maximum:.4g}")
        real = engine.BankedHMM(arrays, "M5", device=device, dtype=torch.float64)
        x, length, truth = samples.batch(slice(0, 4))
        torch.nn.functional.cross_entropy(real(x,length,True).amax(dim=1),truth).backward()
        gradients = {name: float(param.grad.norm()) for name, param in real.named_parameters()
                     if param.grad is not None and torch.isfinite(param.grad).all()}
        if set(gradients) != set(engine.PARAMETERS["M5"]):
            raise ValueError("Real-scale backpropagation returned missing or non-finite gradients.")
        rows.extend({"fold": fold, "filename": key, "truth": int(y), "v12": int(a), "torch": int(b)}
                    for key,y,a,b in zip(samples.file, prior["truth"], original, predicted, strict=True))
        entries.append({"fold": fold, "parameters_sha256": params, "max_abs_bank_score_error": maximum,
                        "correct": int((predicted==prior["truth"]).sum()), "n": len(predicted),
                        "gradient_l2_norms": gradients})
        print(f"parity fold{fold} · {entries[-1]['correct']}/208 · maximum error {maximum:.2e}", flush=True)
    if set(args.folds) == set(FOLDS) and sum(x["correct"] for x in entries) != 941:
        raise ValueError("Frozen V12 accuracy has changed.")
    target = args.output / "r04" / ("parity-" + "-".join(map(str, sorted(args.folds))))
    write_csv(target / "predictions.csv", rows)
    write_json(target / "summary.json", {"engine_sha256": digest(Path(engine.__file__)), "device": str(device),
                                         "torch": torch.__version__, **checks, "folds": entries})
    return target


def run_key(args, resolved, device):
    key = {"baseline": read_json(resolved[1] / "manifest.json")["run_id"], "r03_run": resolved[-2].name,
           "code": {p.name: digest(p) for p in map(Path, (__file__, data.__file__, engine.__file__, train.__file__))},
           "torch": torch.__version__, "device": str(device), "seed": train.SEED, "folds": args.folds,
           "probe_updates": args.probe_updates, "probe_epochs": args.probe_epochs,
           "max_epochs": args.max_epochs, "shallow_outer_ablation": True}
    if device.type == "cuda" and engine.forward_cuda is not None:
        key["code"]["r04_cuda.py"] = digest(Path(__file__).with_name("r04_cuda.py"))
    root = args.output / "r04" / "runs" / fingerprint(key)[:20]
    write_json(root / "manifest.json", key)
    return root


def tune(args, device, fold, root, resolved):
    target = root / f"fold{fold}" / "inner"
    if (target / "selected.json").exists():
        return read_json(target / "selected.json")
    protocol = resolved[0]
    record, prior, frozen, arrays, param_hash = data.partition(resolved, fold, True)
    valid = data.prepared_validation(record, frozen, device, torch.float32)
    samples = data.prepared_train(record, frozen, protocol, device)
    graph, difficulty, graph_hash = data.graph_and_difficulty(resolved, record, fold, True, device)
    gap = train.train_margin(arrays, samples)
    check = train.bank_scores(engine.BankedHMM(arrays, "M0", device=device, dtype=torch.float32), valid)
    err = float(np.max(np.abs(check.max(axis=1)-prior["scores"])))
    if err > .03 or not np.array_equal(train.decisions(check), prior["scores"].argmax(axis=1)+1):
        raise ValueError(f"Inner float32 initialization differs from V12 in fold {fold}.")
    candidates, results, rows, traces = train.screen(arrays, samples, valid, prior, graph, difficulty, gap["margin"], fold,
                                                   args.probe_updates, args.probe_epochs)
    selected = {}
    for name, cfg in candidates.items():
        row = results[cfg]
        selected[name] = {"trial": asdict(cfg), "epoch": row["epoch"], "updates_per_epoch": args.probe_updates,
                          "inner": row}
    for name in ("MMI-selected", "D1-CE"):
        cfg = candidates[name]
        _, history, best, exposure = train.fit(arrays, samples, cfg, graph, difficulty, gap["margin"], args.max_epochs, None,
                                               fold, valid, prior)
        selected[name].update(epoch=best["epoch"], updates_per_epoch=None, inner=best)
        write_csv(target / f"{name}-promotion.csv", history)
        write_json(target / f"{name}-audited-exposure.json", exposure)
    primary = selected["MMI-selected"]
    # An explicit no-change choice is selected from inner validation only.
    selected["Policy"] = primary if primary["inner"]["net_gain"] > 0 else None
    write_csv(target / "screen.csv", rows)
    write_json(target / "screen_epochs.json", traces)
    write_json(target / "input.json", {"parameters_sha256": param_hash, "graph_sha256": graph_hash,
                                      "train_speakers": sorted(set(samples.speaker)),
                                      "validation_speakers": sorted(set(valid.speaker)),
                                      "float32_max_d1_error": err, **gap})
    write_json(target / "selected.json", selected)
    print(f"inner {fold} · {len(rows)} trials · MMI promoted {primary['epoch']} epoch(s), "
          f"gain {primary['inner']['net_gain']:+d}", flush=True)
    return selected


def save_model(path, fitted, base_model, selection):
    source = base_model["common"]
    norm = {key: value.tolist() if isinstance(value, np.ndarray) else value
            for key,value in source.normalization.items()}
    artifact = {"format": "r04-v12-pytorch-v1", "state_dict": {k:t.detach().cpu() for k,t in fitted.state_dict().items()},
                "selection": selection, "scaler_mean": source.scaler.mean_.tolist(),
                "scaler_scale": source.scaler.scale_.tolist(), "normalization": norm}
    atomic_file(path, lambda staged: torch.save(artifact, staged))
    return torch.load(path, weights_only=True, map_location=fitted.anchor_mean.device)


def evaluate(args, device, fold, root, resolved, selection):
    target = root / f"fold{fold}" / "outer"
    if (target / "summary.json").is_file():
        return
    protocol = resolved[0]
    record, prior, frozen, arrays, param_hash = data.partition(resolved, fold, False)
    valid = data.prepared_validation(record, frozen, device, torch.float32)
    sample = data.prepared_train(record, frozen, protocol, device)
    graph, difficulty, graph_hash = data.graph_and_difficulty(resolved, record, fold, False, device)
    gap = train.train_margin(arrays, sample)
    base = prior["bank_scores"].transpose(1,0,2)
    modes, stats, trained = {"M0": base}, [{"mode":"M0", **train.metrics(base, prior),
                                          "fit_seconds":0.0, "bytes":None}], {}
    for name in ARMS[1:]:
        row = selection[name]
        elapsed, size = 0., None
        if row is None:
            points = base
        else:
            config = train.Trial(**row["trial"])
            ident = (config, row["epoch"], row["updates_per_epoch"])
            if ident not in trained:
                start = perf_counter()
                fitted, history, _, exposure = train.fit(arrays, sample, config, graph, difficulty, gap["margin"],
                                                         row["epoch"], row["updates_per_epoch"], fold)
                points = train.bank_scores(fitted, valid)
                elapsed = perf_counter()-start
                filename = target / f"{name}.pt"
                artifact = save_model(filename, fitted, frozen, row)
                reloaded = engine.BankedHMM(arrays, config.family, device=device, dtype=sample.x.dtype)
                reloaded.load_state_dict(artifact["state_dict"])
                reloaded.verify()
                retest = train.bank_scores(reloaded, valid)
                if not np.array_equal(train.decisions(retest), train.decisions(points)):
                    raise ValueError("Reloaded R04 checkpoint changed predictions.")
                size = filename.stat().st_size
                write_csv(target / f"{name}-history.csv", history)
                write_json(target / f"{name}-speaker-exposure.json", exposure)
                trained[ident] = (points, elapsed, size)
            else:
                points, elapsed, size = trained[ident]
        modes[name] = points
        stats.append({"mode":name, **train.metrics(points, prior), "fit_seconds":elapsed, "bytes":size})
    write_npz(target / "scores.npz", **modes, truth=prior["truth"], speaker=prior["speaker"], filenames=prior["filenames"])
    write_json(target / "summary.json", {"rows": stats, "input": {"parameters_sha256": param_hash,
               "graph_sha256": graph_hash, "train_speakers": sorted(set(sample.speaker)),
               "validation_speakers": sorted(set(valid.speaker)), **gap}})
    print(f"outer {fold} · " + " · ".join(f"{x['mode']}={x['correct']}" for x in stats), flush=True)


def report(root, folds):
    blocks, rows = [], []
    for fold in folds:
        target = root / f"fold{fold}" / "outer"
        with np.load(target / "scores.npz", allow_pickle=False) as cache:
            blocks.append(dict(cache))
        rows.extend({"fold":fold, **line} for line in read_json(target / "summary.json")["rows"])
    values = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    prior = {**values, "scores": values["M0"].max(axis=1)}
    totals = []
    for name in ARMS:
        totals.append({"mode":name, **train.metrics(values[name], prior)})
    write_csv(root / "summary.csv", totals)
    write_csv(root / "by_fold.csv", rows)
    by_speaker = []
    for who in sorted(set(values["speaker"])):
        mask = values["speaker"]==who
        for name in ARMS:
            by_speaker.append({"speaker":str(who), "mode":name,
                               **train.metrics(values[name][mask], {k:v[mask] for k,v in prior.items()})})
    write_csv(root / "by_speaker.csv", by_speaker)
    write_npz(root / "predictions.npz", **{name:train.decisions(values[name]) for name in ARMS},
              truth=values["truth"], speaker=values["speaker"], filenames=values["filenames"])
    print(f"Results · {root/'summary.csv'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "run"))
    add_inputs(parser)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    parser.add_argument("--r03", type=Path)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--probe-updates", type=int, default=24)
    parser.add_argument("--probe-epochs", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=8)
    args = parser.parse_args()
    if (min(args.jobs,args.probe_updates,args.probe_epochs,args.max_epochs) < 1 or args.max_epochs > 30
            or args.probe_epochs > 30 or len(args.folds) != len(set(args.folds))):
        parser.error("Use positive counts, at most 30 epochs and distinct folds.")
    args.output = args.output.resolve()
    args.folds = sorted(args.folds)
    torch.set_num_threads(args.jobs)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if args.stage == "verify":
        verify(args, device)
    else:
        target = args.output / "r04" / "parity-1-2-3-4-5" / "summary.json"
        if not target.exists() or read_json(target)["engine_sha256"] != digest(Path(engine.__file__)):
            raise ValueError("Run full R04 parity verification before fine-tuning.")
        resolved = data.resolve(args)
        root = run_key(args, resolved, device)
        print(f"R04 · {root}", flush=True)
        if device.type == "cuda" and engine.forward_cuda is not None:
            from r04_cuda import verify_cuda

            write_json(root / "cuda_gradient.json", verify_cuda(engine.forward_log))
        for fold in args.folds:
            selection = tune(args, device, fold, root, resolved)
            evaluate(args, device, fold, root, resolved, selection)
        report(root, args.folds)

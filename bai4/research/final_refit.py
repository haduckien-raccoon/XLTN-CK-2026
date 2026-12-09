"""Refit the V12 acoustic anchor on all 20 frozen training speakers."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from joblib import load
import numpy as np

from common import HERE, digest, fingerprint, read_json, save_model, versions, write_json
from r01_inputs import add_inputs
from run import prepare
import v12
from word_audio import read_text_labels, find_text_labels
from word_evaluation import export_em_history


def refit(args):
    protocol = read_json(HERE / "protocol.json")
    _, feature_id = prepare(args.train.resolve(), args.output.resolve(), protocol)
    cache = args.output / "features" / feature_id[:20]
    source = cache / read_json(cache / "manifest.json")["full_refit_only"]
    labels = read_text_labels(find_text_labels(args.train))
    record = load(source)
    train = record["train"]
    original = train["copy_type"] == "orig"
    speakers = sorted(set(train["speaker"]))
    classes = Counter(zip(train["speaker"][original], train["word_id"][original], strict=True))
    counts = {str(key): int((train["copy_type"] == key).sum()) for key in np.unique(train["copy_type"])}
    if len(speakers) != 20 or len(classes) != 1040 or set(classes.values()) != {1} or set(counts.values()) != {1040}:
        raise ValueError("The full acoustic refit requires the frozen 20-speaker corpus.")
    key = {"feature_id": feature_id, "protocol": protocol, "full_feature_sha256": digest(source),
           "acoustic_code": {p.name: digest(p) for p in (*v12.SOURCE_FILES, Path(v12.__file__))},
           "libraries": versions(("hmmlearn", "joblib", "numpy", "scikit-learn"))}
    target = args.output.resolve() / "final" / "anchor" / fingerprint(key)[:20]
    model_path, manifest_path = target / "acoustic.joblib", target / "manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if manifest["inputs"] != key or manifest["acoustic_sha256"] != digest(model_path):
            raise ValueError("Existing full-corpus acoustic checkpoint failed integrity checks.")
        return target
    start = perf_counter()
    print(f"20-speaker V12 refit · {target}", flush=True)
    model = v12.fit(train, protocol, args.jobs)
    seconds = perf_counter() - start
    save_model(model_path, {"model": model, "labels": labels, "feature_config": v12.recipe(protocol).features})
    reloaded = load(model_path)["model"]
    for bank, group in v12.banks(model).items():
        for w, hmm in group.items():
            after = v12.banks(reloaded)[bank][w]
            for attr in ("means_", "covars_", "weights_", "startprob_", "transmat_"):
                np.testing.assert_array_equal(getattr(hmm, attr), getattr(after, attr))
    export_em_history(target, model["common"], labels)
    write_json(manifest_path, {"inputs": key, "acoustic_sha256": digest(model_path), "speakers": speakers,
                               "copy_counts": counts, "fit_seconds": seconds})
    print(f"Full refit verified · {manifest_path}", flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use at least one worker.")
    refit(args)

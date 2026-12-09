"""Exercise checkpoint and input invariants through the Bài 4 deployment CLI."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hmmlearn.base import BaseHMM
from joblib import hash as object_hash
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from common import digest, read_json, write_json
import final_deploy as cli
import r05_adapt as fm
from word_audio import WORD_IDS, wav_paths


def fingerprint_files(model):
    return {path.name: digest(path) for path in (model, model.with_suffix(".json"))}


def prediction_rows(directory):
    with (directory / "test_predictions.csv").open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def run_cli(model, test_dir, target, label_action, protocol=None):
    result = {}
    original_load, original_predict, original_label = cli.load_checkpoint, cli.predict, cli.filename_label

    def load(path):
        bundle, info = original_load(path)
        result["bundle"] = bundle
        result["before"] = object_hash(bundle, hash_name="sha1")
        return bundle, info

    def predict(bundle, raw, speakers, order, mode):
        scores, used = original_predict(bundle, raw, speakers, order, mode)
        result.update(raw=raw, scores=scores, used=used, mode=mode)
        return scores, used

    def label(path):
        if label_action == "unlabeled" or "scores" not in result:
            raise AssertionError("The reference reader must be used only after scoring labeled files.")
        speaker, truth = original_label(path)
        return speaker, truth % len(WORD_IDS) + 1 if label_action == "changed" else truth

    argv = ["final_deploy.py", "--model", str(model), "--test-dir", str(test_dir), "--output-dir", str(target)]
    if label_action == "unlabeled":
        argv.append("--unlabeled")
    if protocol is not None:
        argv.extend(("--protocol", protocol))
    disk = fingerprint_files(model)
    with (patch.object(cli, "load_checkpoint", side_effect=load), patch.object(cli, "predict", side_effect=predict),
          patch.object(cli, "filename_label", side_effect=label), patch.object(sys, "argv", argv),
          patch.object(fm, "fit_affine", wraps=fm.fit_affine) as affine):
        cli.main()
    assert disk == fingerprint_files(model), f"CLI {target.name} modified a checkpoint file."
    assert result["before"] == object_hash(result["bundle"], hash_name="sha1"), f"CLI {target.name} modified its bundle."
    result["rows"] = prediction_rows(target)
    result["metrics"] = read_json(target / "test_metrics.json")
    assert result["metrics"]["protocol"] == result["mode"]
    result["affine_calls"] = affine.call_count
    return result


def audit(model, test_dir, output):
    paths = wav_paths(test_dir)
    disk = fingerprint_files(model)
    output.mkdir(parents=True, exist_ok=True)
    blocked = AssertionError("A train-time estimator was fit during deployment.")
    with (patch.object(BaseHMM, "fit", side_effect=blocked), patch.object(StandardScaler, "fit", side_effect=blocked),
          patch.object(StandardScaler, "fit_transform", side_effect=blocked), patch.object(KMeans, "fit", side_effect=blocked)):
        default = run_cli(model, test_dir, output / "default", "original")
        changed = run_cli(model, test_dir, output / "changed_labels", "changed")
        unlabeled = run_cli(model, test_dir, output / "without_labels", "unlabeled")
        for alternate in (changed, unlabeled):
            np.testing.assert_array_equal(alternate["scores"], default["scores"])
            assert [r["predicted_id"] for r in alternate["rows"]] == [r["predicted_id"] for r in default["rows"]]
        true_ids = {r["file"]: r["true_id"] for r in default["rows"]}
        assert all(true_ids[r["file"]] != r["true_id"] for r in changed["rows"])
        assert all("true_id" not in r for r in unlabeled["rows"])
        assert "accuracy" not in unlabeled["metrics"]
        assert default["mode"] == "inductive" and default["metrics"]["method"] == "R05-A1"

        # Compare every WAV against exactly the same row of the full folder.
        bundle = default["bundle"]
        initial_bundle = default["before"]
        with patch.object(fm, "fit_affine", side_effect=AssertionError("Inductive used test adaptation.")):
            for idx, raw in enumerate(default["raw"]):
                scores, used = cli.predict(bundle, [raw], np.asarray(["isolated"]), np.asarray([len(paths) - idx]), "inductive")
                np.testing.assert_array_equal(scores[0], default["scores"][idx], err_msg=str(paths[idx]))
                assert not used.any()
        assert initial_bundle == object_hash(bundle, hash_name="sha1")

        # Exercise filename parsing and audio extraction on a real standalone
        # WAV as well as on the already-extracted MFCC sequences above.
        with TemporaryDirectory(prefix="one-wav-", dir=output) as tmp:
            single = Path(tmp)
            index = len(paths) // 2
            copyfile(paths[index], single / "clip.wav")
            standalone = run_cli(model, single, output / "one_wav", "unlabeled")
        np.testing.assert_array_equal(standalone["raw"][0], default["raw"][index])
        np.testing.assert_array_equal(standalone["scores"][0], default["scores"][index])
        assert standalone["rows"][0]["predicted_id"] == default["rows"][index]["predicted_id"]

        online = run_cli(model, test_dir, output / "online", "unlabeled", "online")
        batch = run_cli(model, test_dir, output / "batch", "unlabeled", "batch")
    assert disk == fingerprint_files(model)
    assert all(r["affine_calls"] == 0 and not r["used"].any() for r in (default, changed, unlabeled, standalone))
    report = {"status": "PASS", "wav_count": len(paths), "score_columns": len(WORD_IDS),
              "default_protocol": default["mode"], "default_method": default["metrics"]["method"],
              "label_invariance": {"changed_references": len(true_ids), "unlabeled_label_reader_called": False,
                                   "score_comparison": "exact", "maximum_absolute_difference": 0.0},
              "single_file_invariance": {"isolated_wavs": len(paths), "standalone_cli_wav": paths[index].relative_to(test_dir).as_posix(),
                                         "score_comparison": "exact", "maximum_absolute_difference": 0.0},
              "checkpoint": {"files_sha256_before_and_after": disk, "loaded_bundle_hash_unchanged": True},
              "train_fit_blocked": ["BaseHMM.fit", "StandardScaler.fit", "StandardScaler.fit_transform", "KMeans.fit"],
              "adaptation": {mode: {"affine_calls": run["affine_calls"], "adapted_wavs": int(run["used"].sum())}
                             for mode, run in (("inductive", default), ("online", online), ("batch", batch))}}
    write_json(output / "audit.json", report)
    print(f"Audit passed · {len(paths)} WAV · {output / 'audit.json'}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    audit(args.model, args.test_dir, args.output_dir)

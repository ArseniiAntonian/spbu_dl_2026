import argparse
from copy import copy
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from data import CLASSES, DEFAULT_ARCHIVE, archive_sha256
from predict import Predictor, calibrated_thresholds


class CalibrationEnsemble:
    def __init__(self, predictions, presence, available):
        self.predictions = predictions
        self.presence = presence
        self.available = np.any(available, axis=0)

    def batches(self, archive, split, indices, batch_size, out_size):
        if split != "train" or out_size != 160:
            raise ValueError("The cache is only for training-archive calibration at 160 pixels")
        count = len(self.predictions)
        for begin in range(0, len(indices), batch_size):
            take = slice(begin, begin + batch_size)
            probs = sum(np.asarray(member[take], dtype=np.float32) for member in self.predictions) / count
            confidence = sum(member[take] for member in self.presence) / count
            yield indices[take], torch.from_numpy(probs), confidence


def main(args):
    if len(args.checkpoint) > 4:
        raise ValueError("Provide at most four distinct model candidates")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.cache / "split.json").read_text())
    digest = archive_sha256(args.archive)
    if digest != metadata["archive_sha256"]:
        raise ValueError("The calibration split belongs to a different archive")
    cal = np.asarray(metadata["calibration"])
    predictions, presences, available = [], [], []
    args.no_flip, args.blend = False, None
    for i, checkpoint in enumerate(args.checkpoint):
        print(f"Preparing calibration predictions for {checkpoint}", flush=True)
        member_args = copy(args)
        member_args.checkpoint = [checkpoint]
        predictor = Predictor(member_args, digest)
        probs = np.lib.format.open_memmap(
            args.output / f"cal_probabilities_{i}.npy", mode="w+", dtype=np.float16,
            shape=(len(cal), len(CLASSES), 160, 160),
        )
        presence = np.empty((len(cal), len(CLASSES)), dtype=np.float32)
        offset = 0
        for ids, p, c in predictor.batches(args.archive, "train", cal, args.batch, 160):
            take = slice(offset, offset + len(ids))
            probs[take], presence[take] = p.numpy(), c
            offset += len(ids)
        probs.flush()
        predictions.append(probs)
        presences.append(presence)
        available.append(predictor.available)
        del predictor
    results = []
    args.combined_confidence = True
    for number in range(1, len(args.checkpoint) + 1):
        for group in combinations(range(len(args.checkpoint)), number):
            ensemble = CalibrationEnsemble(
                [predictions[i] for i in group], [presences[i] for i in group], [available[i] for i in group],
            )
            thresholds, score = calibrated_thresholds(ensemble, args, cal)
            names = [str(args.checkpoint[i]) for i in group]
            results.append({
                "checkpoints": names, "calibration_estimated_dice": score,
                "thresholds": thresholds, "dino_inference_sizes": args.dino_inference_sizes,
            })
            print(f"{score:.6f}  {' + '.join(names)}", flush=True)
    results.sort(key=lambda result: (-result["calibration_estimated_dice"], len(result["checkpoints"])))
    pending = args.output / "ranked.part"
    pending.write_text(json.dumps(results, indent=2), encoding="utf-8")
    pending.replace(args.output / "ranked.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--cache", type=Path, default=Path("outputs/cache"))
    parser.add_argument("--output", type=Path, default=Path("outputs/v2_selection"))
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--dino-inference-sizes", type=int, nargs="+", default=[280, 392])
    main(parser.parse_args())

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from data import CLASS_NAMES, CLASSES, DEFAULT_ARCHIVE, Paintings, archive_sha256, rle_encode
from features import cache_path, device_for, encode, encode_from_prefix, encode_prefix, encoder_for
from models import TunedDino, build_model, resize
from train import batch_tensors


PIXEL_CUTOFFS = np.array([0.24, 0.30, 0.36, 0.42, 0.48, 0.54, 0.60, 0.67])
PRESENCE_CUTOFFS = np.array([0.20, 0.32, 0.44, 0.54, 0.62, 0.70, 0.77, 0.84, 0.90, 0.95, 1.10])
MIN_AREA = 0.00035
CLASSES_N = len(CLASSES)
CONFIDENCE_RULES = ("presence", "joint", "pixels")


class Predictor:
    def __init__(self, args, digest):
        self.device = device_for(args.device)
        self.members, self.encoder = [], None
        self.flip = not args.no_flip
        self.cache = args.cache
        blend = args.blend or [1.] * len(args.checkpoint)
        if len(blend) != len(args.checkpoint) or min(blend) <= 0:
            raise ValueError("Provide one positive blend weight per checkpoint")
        self.available = np.zeros(CLASSES_N, dtype=bool)
        for path, weight in zip(args.checkpoint, blend):
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["archive_sha256"] != digest:
                raise ValueError(f"Wrong archive for {path}")
            size, architecture = state["size"], state["architecture"]
            tuned = state.get("tuned_tail", False)
            if architecture == "dino" and self.encoder is None:
                self.encoder = encoder_for(self.device, args.weights)
            model = build_model(architecture, CLASSES_N)
            kind = "tail" if tuned else architecture
            if tuned:
                model = TunedDino(model, self.encoder)
            model = model.to(self.device)
            model.load_state_dict(state["model"])
            sizes = (args.dino_inference_sizes or [size]) if architecture == "dino" else [size]
            for inference_size in sizes:
                self.members.append((model.eval(), kind, inference_size, weight / (sum(blend) * len(sizes))))
            self.available |= np.asarray(state["available"], dtype=bool)
        self.sizes = sorted({member[2] for member in self.members})
        self.feature_kinds = {
            size: {kind for _, kind, member_size, _ in self.members if member_size == size and kind != "scratch"}
            for size in self.sizes
        }

    @torch.inference_mode()
    def batches(self, archive, split, indices, batch_size, out_size):
        pictures = {size: Paintings(archive, split, size) for size in self.sizes}
        feature_cache = {}
        for size, kinds in self.feature_kinds.items():
            for kind in kinds:
                for flipped in range(1 + self.flip):
                    path = cache_path(self.cache, split, size, flipped, prefix=kind == "tail")
                    if path.exists():
                        feature_cache[kind, size, flipped] = np.load(path, mmap_mode="r")
        for start in range(0, len(indices), batch_size):
            ids = indices[start:start + batch_size]
            probs = 0
            presence = 0
            for size in self.sizes:
                pixels = torch.as_tensor(np.stack([pictures[size][i] for i in ids]), device=self.device)
                for flipped in range(1 + self.flip):
                    view = pixels.flip([2]) if flipped else pixels
                    dense = {}
                    kinds = self.feature_kinds[size]
                    if "tail" in kinds:
                        cache = feature_cache.get(("tail", size, flipped))
                        dense["tail"] = (torch.as_tensor(cache[ids], device=self.device) if cache is not None
                                         else encode_prefix(self.encoder, view))
                    if "dino" in kinds:
                        cache = feature_cache.get(("dino", size, flipped))
                        if cache is not None:
                            dense["dino"] = torch.as_tensor(cache[ids], device=self.device)
                        elif "tail" in dense:
                            dense["dino"] = encode_from_prefix(self.encoder, dense["tail"], size // 14)
                        else:
                            dense["dino"] = encode(self.encoder, view)
                    rgb, _ = batch_tensors(view, None, self.device)
                    for model, architecture, member_size, blend in self.members:
                        if size != member_size:
                            continue
                        features = dense.get(architecture)
                        logits, image_logits = model(rgb, None if features is None else features.float())
                        pixel_probs = logits.softmax(1)[:, 1:]
                        if flipped:
                            pixel_probs = pixel_probs.flip([3])
                        weight = blend / (1 + self.flip)
                        probs = probs + weight * resize(pixel_probs, (out_size, out_size))
                        presence = presence + weight * image_logits.sigmoid()
            yield ids, probs.cpu(), presence.cpu().numpy()


def class_confidences(prob, presence):
    flat = prob.reshape(CLASSES_N, -1)
    k = max(2, round(flat.shape[1] * 0.003))
    peak = np.partition(flat, flat.shape[1] - k, axis=1)[:, -k:].mean(axis=1)
    return {"presence": presence, "joint": np.sqrt(presence * peak), "pixels": peak}


def threshold_pixel_counts(prob, annotation):
    winner = prob.argmax(axis=0)
    winning_score = np.take_along_axis(prob, winner[None], axis=0)[0]
    bins = len(PIXEL_CUTOFFS) + 1
    cut_bucket = np.searchsorted(PIXEL_CUTOFFS, winning_score, side="left")
    coded = winner * bins + cut_bucket
    hits = annotation == winner + 1
    hist = np.bincount(coded.ravel(), minlength=CLASSES_N * bins).reshape(CLASSES_N, bins)
    hit_hist = np.bincount(coded[hits], minlength=CLASSES_N * bins).reshape(CLASSES_N, bins)
    true = np.bincount(annotation.ravel(), minlength=CLASSES_N + 1)[1:]
    predicted = np.cumsum(hist[:, :0:-1], axis=1)[:, ::-1]
    overlap = np.cumsum(hit_hist[:, :0:-1], axis=1)[:, ::-1]
    return true, predicted, overlap


def calibrated_thresholds(predictor, args, indices):
    labels = Paintings(args.archive, "train", 160, labels=True)
    rules = CONFIDENCE_RULES if args.combined_confidence else CONFIDENCE_RULES[:1]
    improvements = np.zeros((len(rules), CLASSES_N, len(PIXEL_CUTOFFS), len(PRESENCE_CUTOFFS)))
    positive_counts = np.zeros(CLASSES_N, dtype=int)
    for ids, probs, presence in predictor.batches(args.archive, "train", indices, args.batch, 160):
        for index, prob, img_prob in zip(ids, probs.numpy(), presence):
            annotation = labels.mask_at(index)
            n_true, n_pred, intersection = threshold_pixel_counts(prob, annotation)
            positive_counts += n_true > 0
            confidences = class_confidences(prob, img_prob) if args.combined_confidence else {"presence": img_prob}
            keep = np.stack([confidences[rule] for rule in rules])[:, :, None] > PRESENCE_CUTOFFS
            dice = 2 * intersection / (n_pred + n_true[:, None]).clip(1)
            delta = (dice - (n_true[:, None] == 0)) * (n_pred >= annotation.size * MIN_AREA)
            improvements += delta[None, :, :, None] * keep[:, :, None, :]
    global_gain = improvements.sum(axis=1)
    global_rule, global_pi, global_ci = np.unravel_index(global_gain.argmax(), global_gain.shape)
    thresholds = {}
    total_gain = 0.
    for ch, class_id in enumerate(CLASSES):
        dist = (PIXEL_CUTOFFS[:, None] - PIXEL_CUTOFFS[global_pi]) ** 2
        dist = dist + (PRESENCE_CUTOFFS[None] - PRESENCE_CUTOFFS[global_ci]) ** 2
        penalty = 6 if positive_counts[ch] >= 15 else 14
        switching_cost = (np.arange(len(rules)) != global_rule) * (1.5 if positive_counts[ch] >= 15 else 3.0)
        gain = improvements[:, ch] - penalty * dist[None] - switching_cost[:, None, None]
        ri, pi, ci = np.unravel_index(gain.argmax(), gain.shape)
        thresholds[str(class_id)] = {
            "pixel": float(PIXEL_CUTOFFS[pi]),
            "presence": float(PRESENCE_CUTOFFS[ci]) if predictor.available[ch] else 1.10,
            "confidence": rules[ri],
            "calibration_positive_pairs": int(positive_counts[ch]),
        }
        if predictor.available[ch]:
            total_gain += improvements[ri, ch, pi, ci]
    estimated_dice = 1 + (total_gain - positive_counts.sum()) / (len(indices) * CLASSES_N)
    return thresholds, float(estimated_dice)


def masks_for(prob, presence, thresholds, shape):
    probs = resize(prob[None], shape)[0].numpy()
    cutoff = np.array([thresholds[str(c)]["pixel"] for c in CLASSES])
    presence_cutoff = np.array([thresholds[str(c)]["presence"] for c in CLASSES])
    winner = probs.argmax(axis=0)
    masks = (winner[None] == np.arange(CLASSES_N)[:, None, None]) & (probs > cutoff[:, None, None])
    enough = masks.sum(axis=(1, 2)) >= np.prod(shape) * MIN_AREA
    rules = [thresholds[str(c)].get("confidence", "presence") for c in CLASSES]
    if any(rule != "presence" for rule in rules):
        confidences = class_confidences(prob.numpy(), presence)
        presence = np.array([confidences[rule][i] for i, rule in enumerate(rules)])
    masks &= (enough & (presence > presence_cutoff))[:, None, None]
    return masks


def evaluate(predictor, args, indices, thresholds, name):
    dataset = Paintings(args.archive, "train", labels=True)
    scores = np.zeros(CLASSES_N)
    positive_scores = np.zeros(CLASSES_N)
    positive_count = np.zeros(CLASSES_N, dtype=int)
    predicted_count = np.zeros(CLASSES_N, dtype=int)
    both_count = np.zeros(CLASSES_N, dtype=int)
    styles = {}
    channels = np.arange(1, CLASSES_N + 1)[:, None, None]
    for ids, probs, presence in predictor.batches(args.archive, "train", indices, args.batch, 100):
        for index, prob, img_prob in zip(ids, probs, presence):
            annotation = dataset.mask_at(index)
            truth = annotation[None] == channels
            pred = masks_for(prob, img_prob, thresholds, annotation.shape)
            n_true = truth.sum(axis=(1, 2))
            n_pred = pred.sum(axis=(1, 2))
            denom = n_pred + n_true
            dice = np.divide(2 * (pred & truth).sum(axis=(1, 2)), denom,
                             where=denom > 0, out=np.ones(CLASSES_N))
            scores += dice
            positive = n_true > 0
            positive_scores += dice * positive
            positive_count += positive
            predicted_count += n_pred > 0
            both_count += positive & (n_pred > 0)
            style = dataset.keys[index].split("/")[0]
            styles.setdefault(style, []).append(dice.mean())
    result = {
        "images": len(indices), "dice": float(scores.sum() / (len(indices) * CLASSES_N)),
        "empty_baseline": float(1 - positive_count.sum() / (len(indices) * CLASSES_N)),
        "positive_dice": float(positive_scores.sum() / max(1, positive_count.sum())),
        "by_style": {style: float(np.mean(vals)) for style, vals in styles.items()},
        "by_class": {
            str(cid): {
                "name": CLASS_NAMES[ch], "dice": float(scores[ch] / len(indices)),
                "positive_dice": float(positive_scores[ch] / positive_count[ch]) if positive_count[ch] else None,
                "positive_pairs": int(positive_count[ch]), "predicted_pairs": int(predicted_count[ch]),
                "matched_positive_pairs": int(both_count[ch]),
            }
            for ch, cid in enumerate(CLASSES)
        },
    }
    print(f"{name}: Dice={result['dice']:.6f}, positives={result['positive_dice']:.6f}, "
          f"empty baseline={result['empty_baseline']:.6f} over {len(indices)} images", flush=True)
    return result


def submit(predictor, args, thresholds):
    pictures = Paintings(args.archive, "test")
    args.submission.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.submission.with_suffix(".part")
    counts = Counter()
    tick = monotonic()
    with tmp.open("w", newline="", encoding="utf-8") as target:
        csv_out = csv.writer(target)
        csv_out.writerow(["Id", "EncodedPixel"])
        for ids, probs, presence in predictor.batches(
            args.archive, "test", np.arange(len(pictures)), args.batch, 100,
        ):
            for index, prob, img_prob in zip(ids, probs, presence):
                w, h = pictures.size_of(index)
                for class_id, mask in zip(CLASSES, masks_for(prob, img_prob, thresholds, (h, w))):
                    rle = rle_encode(mask)
                    csv_out.writerow([f"{pictures.keys[index]}_{class_id}", rle])
                    counts[class_id] += rle != "-"
            if int(ids[-1]) // 100 != int(ids[0] - 1) // 100 or ids[-1] == len(pictures) - 1:
                print(f"test: {ids[-1]+1}/{len(pictures)} in {monotonic()-tick:.0f}s", flush=True)
    tmp.replace(args.submission)
    return dict(counts)


def main(args):
    torch.set_num_threads(4)
    digest = archive_sha256(args.archive)
    splits = None
    if not args.thresholds or not args.submission_only or args.fit_metrics:
        splits = json.loads((args.cache / "split.json").read_text())
        if splits["archive_sha256"] != digest:
            raise ValueError("The validation split belongs to a different archive")
    predictor = Predictor(args, digest)
    if args.thresholds:
        saved = json.loads(args.thresholds.read_text())
        thresholds = saved["thresholds"]
        estimated_dice = saved.get("calibration_estimated_dice")
    else:
        print(f"Calibrating on {len(splits['calibration'])} labelled train images", flush=True)
        thresholds, estimated_dice = calibrated_thresholds(predictor, args, np.asarray(splits["calibration"]))
    report = {
        "checkpoints": [str(p) for p in args.checkpoint], "blend": args.blend,
        "flip_tta": predictor.flip, "dino_inference_sizes": args.dino_inference_sizes, "thresholds": thresholds,
        "calibration_estimated_dice": estimated_dice,
    }
    if args.fit_metrics:
        fit = np.random.default_rng(2026).choice(splits["fit"], size=512, replace=False)
        report["fit_sample"] = evaluate(predictor, args, np.sort(fit), thresholds, "fit sample")
    if not args.submission_only:
        for name in ("calibration", "evaluation"):
            report[name] = evaluate(predictor, args, np.asarray(splits[name]), thresholds, name)
    if not args.metrics_only:
        report["test_nonempty_masks"] = submit(predictor, args, thresholds)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--blend", type=float, nargs="+")
    parser.add_argument("--dino-inference-sizes", type=int, nargs="+")
    parser.add_argument("--cache", type=Path, default=Path("outputs/cache"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--submission", type=Path, default=Path("submission.csv"))
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--no-flip", action="store_true")
    parser.add_argument("--combined-confidence", action="store_true")
    parser.add_argument("--fit-metrics", action="store_true")
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument("--metrics-only", action="store_true")
    output_mode.add_argument("--submission-only", action="store_true")
    args = parser.parse_args()
    if args.dino_inference_sizes and any(size < 28 or size % 14 for size in args.dino_inference_sizes):
        parser.error("--dino-inference-sizes must be multiples of 14 and at least 28")
    main(args)

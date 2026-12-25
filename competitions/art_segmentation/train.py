import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from data import CLASSES
from features import cache_path, device_for, encoder_for
from models import TunedDino, build_model
from prepare import training_arrays


def batch_tensors(rgb, features, device):
    images = torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2).float().mul_(2 / 255).sub_(1)
    dense = torch.as_tensor(features, device=device).float() if features is not None else None
    return images, dense


def augment(images, labels, dense, rng, pseudo=None):
    flips = rng.random(len(images)) < 0.5
    if flips.any():
        images[flips] = images[flips].flip([3])
        labels[flips] = labels[flips].flip([2])
        if pseudo is not None:
            pseudo[flips] = pseudo[flips].flip([2])
        if dense is not None:
            if dense.ndim == 3:
                grid = images.shape[-1] // 14
                spatial = dense[flips, 1:].reshape(-1, grid, grid, dense.shape[-1])
                dense[flips, 1:] = spatial.flip([2]).reshape(-1, grid * grid, dense.shape[-1])
            else:
                dense[flips] = dense[flips].flip([3])
    shape = (len(images), 3, 1, 1)
    scales = images.new_tensor(rng.uniform(0.82, 1.18, size=shape))
    offsets = images.new_tensor(rng.uniform(-0.10, 0.10, size=shape))
    images = (scales * images + offsets).clamp_(-1, 1)
    return images, labels, dense, pseudo


def targets_for(labels):
    labels = labels[:, 2::4, 2::4].long()
    channels = torch.arange(1, len(CLASSES) + 1, device=labels.device)[None, :, None, None]
    target = labels[:, None] == channels
    return labels, target, target.any(dim=(2, 3))


def loss_for(logits, presence, labels, pixel_weights, positive_weights, pseudo=None):
    indices, target, positive = targets_for(labels)
    if pseudo is None:
        ce = F.cross_entropy(logits, indices, weight=pixel_weights)
        presence_weight = None
    else:
        pseudo = pseudo[:, 2::4, 2::4]
        reliability = torch.where(pseudo, 0.55, 1.0)
        per_pixel_ce = F.cross_entropy(logits, indices, weight=pixel_weights, reduction="none")
        ce = (per_pixel_ce * reliability).sum() / (pixel_weights[indices] * reliability).sum()
        pseudo_only = positive & ~(target & ~pseudo[:, None]).any(dim=(2, 3))
        presence_weight = torch.where(pseudo_only, 0.65, 1.0)
    probs = logits.softmax(dim=1)[:, 1:]
    num = 2 * (probs * target).sum(dim=(2, 3)) + 1
    den = probs.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1
    soft_dice = ((1 - num / den) * positive).sum() / positive.sum().clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(
        presence, positive.float(), weight=presence_weight, pos_weight=positive_weights,
    )
    return ce + 0.55 * soft_dice + 0.40 * bce


def dice_sum(probabilities, presence, target, available):
    pred = (probabilities > 0.40) & (presence[:, :, None, None] > 0.52)
    pred &= available[None, :, None, None]
    n_pred, n_true = pred.sum(dim=(2, 3)), target.sum(dim=(2, 3))
    denom = n_pred + n_true
    dice = torch.where(denom > 0, 2 * (pred & target).sum(dim=(2, 3)) / denom.clamp_min(1), 1.0)
    positive = n_true > 0
    return dice.sum(), (dice * positive).sum(), positive.sum()


def save_checkpoint(path, data):
    temp = path.with_suffix(".part")
    torch.save(data, temp)
    temp.replace(path)


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)
    device = device_for(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = json.loads((args.cache / "split.json").read_text())
    rgb, mask = [np.load(path, mmap_mode="r") for path in training_arrays(args.cache, args.size)]
    features = None
    if args.architecture == "dino":
        features = np.load(cache_path(args.cache, "train", args.size, False, args.tune_tail), mmap_mode="r")
    fit, calibration = np.asarray(dataset["fit"]), np.asarray(dataset["calibration"])
    train_mask = mask
    if args.labels:
        metadata = json.loads(args.labels.with_suffix(".json").read_text())
        if metadata["archive_sha256"] != dataset["archive_sha256"] or metadata["fit"] != dataset["fit"]:
            raise ValueError("Pseudo-labels were produced for a different archive or split")
        train_mask = np.load(args.labels, mmap_mode="r")
        if train_mask.shape != mask.shape or train_mask.dtype != mask.dtype:
            raise ValueError("Pseudo-labels must match the shape and dtype of the original masks")
    ids = np.arange(len(CLASSES) + 1)
    frequency = np.stack([
        np.bincount(train_mask[i, 2::4, 2::4].ravel(), minlength=len(ids)) for i in fit
    ])
    pixel_count = frequency.sum(axis=0)
    positive_count = (frequency[:, 1:] > 0).sum(axis=0)
    available = torch.as_tensor(positive_count > 0, device=device)
    person_channel = CLASSES.index(15) + 1
    pixel_weights = torch.as_tensor(
        np.clip((pixel_count[person_channel] / pixel_count.clip(1)) ** 0.18, 0.7, 2.6),
        device=device, dtype=torch.float32,
    )
    positive_weights = torch.as_tensor(
        np.clip(np.sqrt(0.30 * len(fit) / positive_count.clip(1)), 0.8, 5),
        device=device, dtype=torch.float32,
    )

    model = build_model(args.architecture, len(CLASSES))
    if args.initial:
        initial = torch.load(args.initial, map_location="cpu", weights_only=True)
        expected = (args.architecture, args.size, dataset["archive_sha256"])
        if (initial["architecture"], initial["size"], initial["archive_sha256"]) != expected:
            raise ValueError("Initial checkpoint does not match architecture, size or archive")
        model.load_state_dict(initial["model"])
    if args.tune_tail:
        model = TunedDino(model, encoder_for(torch.device("cpu"), args.encoder_weights))
    model = model.to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    ema_weights = list(ema.parameters())
    model_weights = list(model.parameters())
    groups = [{"params": model_weights, "lr_factor": 1.0}]
    if args.tune_tail:
        groups = [
            {"params": list(model.decoder.parameters()), "lr_factor": 1.0},
            {"params": list(model.blocks.parameters()) + list(model.norm.parameters()), "lr_factor": 0.075},
        ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)
    batches = math.ceil(len(fit) / args.batch)
    start = monotonic()
    best, steps = -1.0, 0
    history = []
    print(f"{device} {args.architecture}: {len(fit)} fit, {len(calibration)} calibration, {batches} batches", flush=True)
    for epoch in range(1, args.epochs + 1):
        tick = monotonic()
        model.train()
        epoch_loss = torch.zeros((), device=device)
        order = rng.permutation(fit)
        for batch in range(batches):
            ix = order[batch * args.batch:(batch + 1) * args.batch]
            x, f = batch_tensors(rgb[ix], features[ix] if features is not None else None, device)
            y = torch.as_tensor(train_mask[ix], device=device)
            pseudo = torch.as_tensor(mask[ix], device=device) != y if args.labels else None
            x, y, f, pseudo = augment(x, y, f, rng, pseudo)
            logits, presence = model(x, f)
            loss = loss_for(logits, presence, y, pixel_weights, positive_weights, pseudo)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            progress = steps / max(1, batches * args.epochs - 1)
            lr = args.lr * min(1., (steps + 1) / 80) * (
                0.10 + 0.90 * (1 + math.cos(math.pi * progress)) / 2
            )
            for group in optimizer.param_groups:
                group["lr"] = lr * group["lr_factor"]
            optimizer.step()
            steps += 1
            with torch.no_grad():
                torch._foreach_lerp_(ema_weights, model_weights, max(0.012, 1 / min(steps, 100)))
                epoch_loss += loss.detach()
            if epoch == 1 and (batch + 1) % 50 == 0:
                print(f"epoch 1 batch {batch + 1}/{batches} loss={epoch_loss.item()/(batch + 1):.4f} "
                      f"at {(batch+1)*args.batch/(monotonic()-tick):.1f} img/s", flush=True)

        for dst, src in zip(ema.buffers(), model.buffers()):
            dst.copy_(src)
        with torch.inference_mode():
            totals = torch.zeros(3, device=device)
            for begin in range(0, len(calibration), args.batch):
                ix = calibration[begin:begin + args.batch]
                x, f = batch_tensors(rgb[ix], features[ix] if features is not None else None, device)
                labels = torch.as_tensor(mask[ix], device=device)
                logits, presence = ema(x, f)
                _, target, _ = targets_for(labels)
                totals += torch.stack(dice_sum(logits.softmax(1)[:, 1:], presence.sigmoid(), target, available))
        total, positive_total, n_positive = totals.tolist()
        row = {
            "epoch": epoch, "loss": epoch_loss.item() / batches,
            "calibration_dice": total / (len(calibration) * len(CLASSES)),
            "calibration_positive_dice": positive_total / max(1, n_positive),
        }
        history.append(row)
        print(f"epoch {epoch:02d}/{args.epochs} loss={row['loss']:.5f} "
              f"dice={row['calibration_dice']:.5f} positive={row['calibration_positive_dice']:.5f} "
              f"{monotonic()-tick:.0f}s, total {monotonic()-start:.0f}s", flush=True)
        if row["calibration_dice"] > best:
            best = row["calibration_dice"]
            save_checkpoint(args.output / "best.pt", {
                "model": ema.state_dict(), "architecture": args.architecture,
                "size": args.size, "epoch": epoch, "available": available.tolist(), "tuned_tail": args.tune_tail,
                "seed": args.seed, "archive_sha256": dataset["archive_sha256"],
            })
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", choices=["dino", "scratch"], required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("outputs/cache"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--tune-tail", action="store_true")
    parser.add_argument("--encoder-weights", type=Path)
    args = parser.parse_args()
    if args.size < 32 or args.size % 4 or (args.architecture == "dino" and args.size % 14):
        parser.error("--size must be at least 32 and divisible by 4 (and by 14 for DINO)")
    if args.epochs < 1 or args.batch < 1 or args.lr <= 0:
        parser.error("Epochs, batch size and learning rate must be positive")
    if args.tune_tail and args.architecture != "dino":
        parser.error("--tune-tail requires --architecture dino")
    main(args)

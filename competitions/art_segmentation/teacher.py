import argparse
from io import BytesIO
import json
from pathlib import Path
from time import monotonic
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image
import torch
from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights, deeplabv3_resnet101

from data import CLASSES, DEFAULT_ARCHIVE, Paintings, archive_sha256
from features import device_for
from models import resize
from prepare import training_arrays


def load_teacher(weights_path, device):
    metadata = DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
    model = deeplabv3_resnet101(weights=None, weights_backbone=None, aux_loss=True)
    if weights_path is None:
        state = metadata.get_state_dict(progress=True, check_hash=True)
    else:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False).to(
        device, dtype=torch.float16 if device.type in {"mps", "cuda"} else torch.float32,
    )


def teacher_probs(model, pixels, size):
    dtype = next(model.parameters()).dtype
    images = pixels.permute(0, 3, 1, 2).to(dtype).div_(255)
    mean = images.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
    std = images.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
    images = (images - mean) / std
    probs = 0
    for flipped in (False, True):
        x = images.flip([-1]) if flipped else images
        raw = model.classifier(model.backbone(x)["out"])
        raw = raw.flip([-1]) if flipped else raw
        probs = probs + resize(raw.float(), (size, size)).softmax(1) * 0.5
    return probs


@torch.inference_mode()
def make_labels(args):
    torch.set_num_threads(4)
    device = device_for(args.device)
    digest = archive_sha256(args.archive)
    split = json.loads((args.cache / "split.json").read_text())
    if split["archive_sha256"] != digest:
        raise ValueError("The train split belongs to a different archive")
    fit = np.asarray(split["fit"])
    dataset = Paintings(args.archive, "train", size=args.teacher_size)
    if dataset.keys != split["keys"]:
        raise ValueError("The label cache and train archive disagree")
    _, masks = training_arrays(args.cache, args.size)
    weak = np.load(masks, mmap_mode="r")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"labels_{args.size}.npy"
    pending = path.with_suffix(".part")
    merged = np.lib.format.open_memmap(pending, mode="w+", dtype=np.uint8, shape=weak.shape)
    merged[:] = weak
    model = load_teacher(args.weights, device)
    model_ids = torch.as_tensor(CLASSES, device=device)
    added_pixels = np.zeros(len(CLASSES), dtype=np.int64)
    added_pairs = np.zeros(len(CLASSES), dtype=np.int64)
    start = monotonic()
    for begin in range(0, len(fit), args.batch):
        ids = fit[begin:begin + args.batch]
        pixels = torch.as_tensor(np.stack([dataset[i] for i in ids]), device=device)
        probs = teacher_probs(model, pixels, args.size)
        scores, winners = probs.max(1)
        masks_batch = torch.as_tensor(weak[ids], device=device)
        confident = (winners[:, None] == model_ids[None, :, None, None]) & (
            scores[:, None] >= args.threshold
        )
        enough = confident.sum(dim=(2, 3)) >= args.size * args.size * args.min_area
        proposed = confident & enough[:, :, None, None] & (masks_batch[:, None] == 0)
        pseudo = proposed.to(torch.int32) * (
            torch.arange(1, len(CLASSES) + 1, device=device)[None, :, None, None]
        )
        clean = torch.where(masks_batch != 0, masks_batch, pseudo.sum(dim=1).to(torch.uint8))
        merged[ids] = clean.cpu().numpy()
        added_pixels += proposed.sum((0, 2, 3)).cpu().numpy()
        already = (masks_batch[:, None] == torch.arange(
            1, len(CLASSES) + 1, device=device,
        )[None, :, None, None]).any(dim=(2, 3))
        added_pairs += (proposed.any(dim=(2, 3)) & ~already).sum(0).cpu().numpy()
        done = begin + len(ids)
        if begin % (25 * args.batch) == 0 or done == len(fit):
            print(f"Pseudo-labels {done}/{len(fit)} at {done/(monotonic()-start):.1f} img/s", flush=True)
    merged.flush()
    del merged
    pending.replace(path)
    metadata = {
        "archive_sha256": digest, "fit": fit.tolist(), "teacher": "deeplabv3_resnet101_coco-586e9e4e",
        "teacher_size": args.teacher_size, "size": args.size, "threshold": args.threshold,
        "min_area": args.min_area, "added_pairs": dict(zip(CLASSES, added_pairs.tolist())),
        "added_pixels": dict(zip(CLASSES, added_pixels.tolist())),
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Added {added_pairs.sum()} image-class pairs; per class {metadata['added_pairs']}", flush=True)


def export_additions(cache, path, output):
    meta = json.loads(path.with_suffix(".json").read_text())
    split = json.loads((cache / "split.json").read_text())
    if split["archive_sha256"] != meta["archive_sha256"] or split["fit"] != meta["fit"]:
        raise ValueError("The pseudo-labels do not match the training split")
    _, raw_path = training_arrays(cache, meta["size"])
    raw = np.load(raw_path, mmap_mode="r")
    augmented = np.load(path, mmap_mode="r")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".part")
    added_images = 0
    with ZipFile(pending, "w", compression=ZIP_STORED) as destination:
        for item in split["fit"]:
            changed = raw[item] != augmented[item]
            if not changed.any():
                continue
            delta = np.where(changed, augmented[item], 0)
            buffer = BytesIO()
            Image.fromarray(delta).save(buffer, format="PNG", optimize=True)
            destination.writestr(f"additions/{split['keys'][item]}.png", buffer.getvalue())
            added_images += 1
        meta["channel_to_voc"] = [0, *CLASSES]
        meta["images_with_additions"] = added_images
        meta["encoding"] = "8-bit PNG; 0 means unchanged, positive values index channel_to_voc"
        destination.writestr("manifest.json", json.dumps(meta, indent=2))
    pending.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("outputs/cache"))
    parser.add_argument("--output", type=Path, default=Path("outputs/teacher"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=280)
    parser.add_argument("--teacher-size", type=int, default=392)
    parser.add_argument("--threshold", type=float, default=0.68)
    parser.add_argument("--min-area", type=float, default=0.0015)
    parser.add_argument("--export-additions", type=Path, help="Create a ZIP of only the added training pixels")
    args = parser.parse_args()
    if args.export_additions:
        export_additions(args.cache, args.output / f"labels_{args.size}.npy", args.export_additions)
    else:
        make_labels(args)

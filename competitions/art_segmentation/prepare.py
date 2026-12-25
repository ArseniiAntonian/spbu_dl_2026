import argparse
import json
from pathlib import Path

import numpy as np

from data import CLASSES, DEFAULT_ARCHIVE, Paintings, archive_sha256


SPLIT_MASK_SIZE = 280


def choose_groups(indices, groups, descriptors, fraction, rng):
    group_ids, inverse = np.unique(groups[indices], return_inverse=True)
    n_groups = len(group_ids)
    vectors = np.zeros((n_groups, descriptors.shape[1]))
    np.add.at(vectors, inverse, descriptors[indices])
    goal = vectors.sum(axis=0) * fraction
    weights = np.ones(len(goal))
    weights[0] = 12
    weights[1:5] = 3
    best = float("inf")
    chosen = None
    for _ in range(10000):
        draw = rng.random(n_groups) < fraction
        if not draw.any() or draw.all():
            continue
        counts = vectors[draw].sum(axis=0)
        error = (((counts - goal) / np.maximum(goal, 3)) ** 2) @ weights
        if error < best:
            best, chosen = error, draw
    held = chosen[inverse]
    return indices[~held], indices[held]


def artist_split(keys, masks, seed=2026):
    groups = np.array([key.split("/")[1] for key in keys])
    styles = np.array([key.split("/")[0] for key in keys])
    style_onehot = styles[:, None] == np.unique(styles)[None, :]
    presence = np.zeros((len(keys), len(CLASSES)))
    for i, mask in enumerate(masks):
        presence[i] = np.bincount(mask.ravel(), minlength=len(CLASSES) + 1)[1:] > 0
    descriptors = np.column_stack((np.ones(len(keys)), style_onehot, presence))
    rng = np.random.default_rng(seed)
    remaining, evaluation = choose_groups(np.arange(len(keys)), groups, descriptors, 0.105, rng)
    fit, calibration = choose_groups(remaining, groups, descriptors, 0.12, rng)
    return {"fit": fit, "calibration": calibration, "evaluation": evaluation}


def training_arrays(root, size):
    root = Path(root)
    return tuple(root / f"train_{suffix}_{size}.npy" for suffix in ("rgb", "mask"))


def prepare(args):
    dataset = Paintings(args.archive, "train", size=args.size, labels=True)
    args.output.mkdir(parents=True, exist_ok=True)
    rgb_path, mask_path = training_arrays(args.output, args.size)
    rgb_tmp, mask_tmp = [p.with_suffix(".part") for p in (rgb_path, mask_path)]
    images = np.lib.format.open_memmap(
        rgb_tmp, mode="w+", dtype="uint8", shape=(len(dataset), args.size, args.size, 3),
    )
    masks = np.lib.format.open_memmap(
        mask_tmp, mode="w+", dtype="uint8", shape=(len(dataset), args.size, args.size),
    )
    for i, (image, mask) in enumerate(dataset):
        images[i], masks[i] = image, mask
    split_path = args.output / "split.json"
    digest = archive_sha256(args.archive)
    if split_path.exists():
        if json.loads(split_path.read_text())["archive_sha256"] != digest:
            raise ValueError("The output cache belongs to a different archive")
    else:
        if args.size == SPLIT_MASK_SIZE:
            split_masks = masks
        else:
            split_data = Paintings(args.archive, "train", SPLIT_MASK_SIZE, labels=True)
            split_masks = (split_data.mask_at(index) for index in range(len(split_data)))
        split = artist_split(dataset.keys, split_masks)
        meta = {"archive_sha256": digest, "keys": dataset.keys}
        for name, indices in split.items():
            meta[name] = indices.tolist()
            groups = {dataset.keys[i].split("/")[1] for i in indices}
            print(f"{name}: {len(indices)} images, {len(groups)} artists")
        temp = split_path.with_suffix(".part")
        temp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        temp.replace(split_path)
    images.flush()
    masks.flush()
    del images, masks
    rgb_tmp.replace(rgb_path)
    mask_tmp.replace(mask_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--size", type=int, default=280)
    parser.add_argument("--output", type=Path, default=Path("outputs/cache"))
    prepare(parser.parse_args())

from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


CLASSES = (3, 4, 5, 8, 9, 10, 11, 12, 13, 15, 16, 17)
CLASS_NAMES = (
    "bird", "boat", "bottle", "cat", "chair", "cow", "dining table",
    "dog", "horse", "person", "potted plant", "sheep",
)
ID_TO_CHANNEL = np.zeros(256, dtype=np.uint8)
ID_TO_CHANNEL[list(CLASSES)] = np.arange(1, len(CLASSES) + 1)
DEFAULT_ARCHIVE = Path(__file__).with_name("art-segmentation.zip")


class Paintings(Dataset):
    def __init__(self, archive, split, size=None, labels=False):
        if split not in {"train", "test"} or (labels and split != "train"):
            raise ValueError(f"Invalid split or label request: {split}")
        self.archive = Path(archive)
        self.split = split
        self.size = size
        self.labels = labels
        self._zip = None
        prefix = f"{split}/"
        with ZipFile(self.archive) as source:
            entries = source.namelist()
            self.keys = sorted(
                name[len(prefix):-4] for name in entries
                if name.startswith(prefix) and name.endswith(".jpg")
            )
            expected = 5677 if split == "train" else 718
            if len(self.keys) != expected or len(set(self.keys)) != expected:
                raise ValueError(f"Expected {expected} unique {split} images")
            if split == "test":
                manifest = source.read("test/dram_with_unseen.txt").decode("utf-8-sig")
                if set(manifest.splitlines()) != set(self.keys):
                    raise ValueError("Test archive and manifest disagree")
            if labels:
                masks = {
                    name[len("train_labels/"):-4] for name in entries
                    if name.startswith("train_labels/") and name.endswith(".png")
                }
                if masks != set(self.keys):
                    raise ValueError("Train images and masks disagree")

    def __getstate__(self):
        return {**self.__dict__, "_zip": None}

    @property
    def source(self):
        if self._zip is None:
            self._zip = ZipFile(self.archive)
        return self._zip

    def __len__(self):
        return len(self.keys)

    def size_of(self, index):
        with self.source.open(f"{self.split}/{self.keys[index]}.jpg") as f, Image.open(f) as im:
            return im.size

    def mask_at(self, index):
        if not self.labels:
            raise ValueError("This instance was opened without labels")
        key = self.keys[index]
        with self.source.open(f"train_labels/{key}.png") as f, Image.open(f) as im:
            if self.size:
                im = im.resize((self.size, self.size), Image.Resampling.NEAREST)
            return ID_TO_CHANNEL[np.asarray(im)]

    def __getitem__(self, index):
        key = self.keys[index]
        with self.source.open(f"{self.split}/{key}.jpg") as f, Image.open(f) as im:
            image = im.convert("RGB")
            if self.size:
                image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
            pixels = np.array(image)
        if not self.labels:
            return pixels
        return pixels, self.mask_at(index)


def rle_encode(mask):
    pixels = np.pad(mask.ravel(order="F").astype(np.uint8), 1)
    runs = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs)) if len(runs) else "-"


def archive_sha256(path):
    import hashlib

    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()

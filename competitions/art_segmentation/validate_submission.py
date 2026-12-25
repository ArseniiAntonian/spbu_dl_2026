import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from data import CLASSES, DEFAULT_ARCHIVE, Paintings, rle_encode


def validate(archive, submission):
    dataset = Paintings(archive, "test")
    expected = {
        f"{key}_{class_id}": (i, class_id)
        for i, key in enumerate(dataset.keys) for class_id in CLASSES
    }
    pixels_by_image = [w * h for w, h in (dataset.size_of(i) for i in range(len(dataset)))]
    counts = Counter()
    with Path(submission).open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        if next(reader, None) != ["Id", "EncodedPixel"]:
            raise ValueError("Expected the literal header Id,EncodedPixel")
        for line, fields in enumerate(reader, start=2):
            if len(fields) != 2:
                raise ValueError(f"Line {line}: expected two columns")
            key, rle = fields
            pair = expected.pop(key, None)
            if pair is None:
                raise ValueError(f"Line {line}: duplicate or unknown Id {key}")
            if rle == "-":
                continue
            tokens = rle.split(" ")
            if len(tokens) % 2 or any(not token.isascii() or not token.isdecimal() for token in tokens):
                raise ValueError(f"Line {line}: malformed start and length pairs for {key}")
            end = 0
            for start_text, length_text in zip(tokens[::2], tokens[1::2]):
                start, length = int(start_text), int(length_text)
                if start <= end or length <= 0 or start + length - 1 > pixels_by_image[pair[0]]:
                    raise ValueError(f"Line {line}: overlapping or out-of-range runs for {key}")
                end = start + length - 1
            counts[pair[1]] += 1
    if expected:
        raise ValueError(f"Missing {len(expected)} prediction rows")
    print(f"Verified {len(dataset)} images × {len(CLASSES)} classes = {len(dataset)*len(CLASSES)} rows")
    print(f"Nonempty masks: {sum(counts.values())} ({dict(sorted(counts.items()))})")
    return counts


def check_encoder():
    mask = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 1]], dtype=np.uint8)
    assert rle_encode(mask) == "1 2 6 2 9 1"
    assert rle_encode(np.zeros((20, 10), dtype=bool)) == "-"
    assert rle_encode(np.ones((20, 10), dtype=bool)) == "1 200"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("submission", type=Path, nargs="?", default=Path("submission.csv"))
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    check_encoder()
    validate(args.archive, args.submission)

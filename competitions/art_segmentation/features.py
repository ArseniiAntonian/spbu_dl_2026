import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from safetensors.torch import load_file
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import DEFAULT_ARCHIVE, Paintings


ENCODER = "vit_base_patch14_dinov2.lvd142m"
ENCODER_REVISION = "4685c99dabffe5affac90bd99dbffd25801ae58d"
CHANNELS = 1536


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    return torch.device(name)


def encoder_for(device, weights=None):
    if weights is None:
        from huggingface_hub import hf_hub_download

        weights = hf_hub_download(
            f"timm/{ENCODER}", "model.safetensors", revision=ENCODER_REVISION,
        )
    model = timm.create_model(ENCODER, img_size=518, dynamic_img_size=True, pretrained=False)
    model.load_state_dict(load_file(weights), strict=True)
    return model.eval().requires_grad_(False).to(device, dtype=(
        torch.float16 if device.type in {"mps", "cuda"} else torch.float32
    ))


def normalized_images(pixels, dtype):
    images = pixels.permute(0, 3, 1, 2).to(dtype).div_(255)
    mean = images.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
    std = images.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
    return (images - mean) / std


def encode(encoder, pixels):
    images = normalized_images(pixels, next(encoder.parameters()).dtype)
    first, last = encoder.forward_intermediates(
        images, indices=[7, 11], intermediates_only=True, output_fmt="NLC",
    )
    first = F.layer_norm(first, (first.shape[-1],))
    last = encoder.norm(last)
    grid = pixels.shape[1] // 14
    return torch.cat([first, last], dim=-1).transpose(1, 2).reshape(-1, CHANNELS, grid, grid)


def encode_prefix(encoder, pixels):
    images = normalized_images(pixels, next(encoder.parameters()).dtype)
    (middle, middle_cls), (cut, cut_cls) = encoder.forward_intermediates(
        images, indices=[7, 9], return_prefix_tokens=True, stop_early=True,
        intermediates_only=True, output_fmt="NLC",
    )
    middle = F.layer_norm(torch.cat((middle_cls, middle), 1), (middle.shape[-1],))
    return torch.cat((middle, torch.cat((cut_cls, cut), 1)), dim=-1)


def encode_from_prefix(encoder, prefix, grid):
    middle, cut = prefix.chunk(2, dim=-1)
    last = encoder.norm(encoder.blocks[10:12](cut))
    dense = torch.cat((middle[:, 1:], last[:, 1:]), dim=-1).transpose(1, 2)
    return dense.reshape(-1, CHANNELS, grid, grid)


def cache_path(root, split, size, flip, prefix=False):
    kind = "dino_prefix" if prefix else "dino"
    return Path(root) / f"{kind}_{split}_{size}{'_flip' if flip else ''}.npy"


@torch.inference_mode()
def cache_features(args):
    device = device_for(args.device)
    torch.set_num_threads(4)
    dataset = Paintings(args.archive, args.split, size=args.size)
    loader = DataLoader(dataset, batch_size=args.batch, num_workers=args.workers)
    model = encoder_for(device, args.weights)
    out = cache_path(args.output, args.split, args.size, args.flip, args.prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_name(out.name + ".part")
    grid = args.size // 14
    shape = (len(dataset), grid * grid + 1, CHANNELS) if args.prefix else (len(dataset), CHANNELS, grid, grid)
    cached = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float16, shape=shape)
    encode_view = encode_prefix if args.prefix else encode
    start = monotonic()
    offset = 0
    for batch_index, pixels in enumerate(loader):
        pixels = pixels.to(device)
        if args.flip:
            pixels = pixels.flip([2])
        features = encode_view(model, pixels)
        cached[offset:offset + len(pixels)] = features.to("cpu", torch.float16).numpy()
        offset += len(pixels)
        if batch_index % 25 == 0 or offset == len(dataset):
            print(f"{device} {out.name} {offset}/{len(dataset)} at {offset/(monotonic()-start):.1f} img/s", flush=True)
    cached.flush()
    del cached
    pending.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--size", type=int, default=280)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/cache"))
    args = parser.parse_args()
    if args.size < 28 or args.size % 14:
        parser.error("--size must be a multiple of 14 and at least 28")
    cache_features(args)

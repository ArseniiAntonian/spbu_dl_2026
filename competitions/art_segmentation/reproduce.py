import argparse
from pathlib import Path
import subprocess
import sys

from data import DEFAULT_ARCHIVE


SOURCE = Path(__file__).resolve().parent


def run(script, *args):
    cmd = [sys.executable, "-u", str(SOURCE / script), *map(str, args)]
    print(">", subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main(args):
    out = args.output.resolve()
    archive = args.archive.resolve()
    cache = args.cache.resolve() if args.cache else out / "cache"
    checkpoints = []
    weights_flag = ["--weights", args.weights.resolve()] if args.weights else []
    for kind in args.architectures:
        size = 280 if kind == "dino" else 224
        experiment = out / kind
        run("prepare.py", "--archive", archive, "--size", size, "--output", cache)
        if kind == "dino":
            run("features.py", "--archive", archive, "--split", "train", "--size", size,
                "--output", cache, "--device", args.device, *weights_flag)
        epochs = args.dino_epochs if kind == "dino" else args.scratch_epochs
        lr = 0.001 if kind == "dino" else 0.002
        run("train.py", "--architecture", kind, "--size", size, "--epochs", epochs, "--lr", lr,
            "--batch", 24, "--device", args.device, "--cache", cache, "--output", experiment)
        baseline = experiment / "best.pt"
        if kind == "scratch":
            checkpoints.append(baseline)
            continue
        for variant in args.dino_models:
            if variant == "base":
                checkpoints.append(baseline)
                continue
            stage = out / f"dino_{variant}"
            if variant == "pseudo":
                teacher = cache / "teacher"
                teacher_flag = ["--weights", args.teacher_weights.resolve()] if args.teacher_weights else []
                run("teacher.py", "--archive", archive, "--cache", cache, "--output", teacher,
                    "--size", size, "--device", args.device, *teacher_flag)
                run("teacher.py", "--cache", cache, "--output", teacher, "--size", size,
                    "--export-additions", out / "pseudo_additions.zip")
                run("train.py", "--architecture", "dino", "--size", size, "--epochs", 5,
                    "--batch", 24, "--lr", 0.0006, "--seed", 2028, "--device", args.device,
                    "--cache", cache, "--output", stage, "--initial", baseline,
                    "--labels", teacher / f"labels_{size}.npy")
            if variant == "tail":
                run("features.py", "--archive", archive, "--split", "train", "--size", size,
                    "--output", cache, "--device", args.device, "--batch", 10, "--prefix", *weights_flag)
                encoder_flag = ["--encoder-weights", args.weights.resolve()] if args.weights else []
                run("train.py", "--architecture", "dino", "--size", size, "--epochs", 4,
                    "--batch", 12, "--lr", 0.00045, "--seed", 2027, "--device", args.device,
                    "--cache", cache, "--output", stage, "--initial", baseline, "--tune-tail", *encoder_flag)
            checkpoints.append(stage / "best.pt")
    csv = out / "submission.csv"
    blend_flag = ["--blend", *args.blend] if args.blend else []
    scale_flag = ["--dino-inference-sizes", *args.dino_inference_sizes] if args.dino_inference_sizes else []
    confidence_flag = ["--combined-confidence"] if args.combined_confidence else []
    run("predict.py", "--archive", archive, "--cache", cache, "--device", args.device,
        "--checkpoint", *checkpoints, *blend_flag, *scale_flag, *weights_flag, *confidence_flag,
        "--fit-metrics",
        "--report", out / "metrics.json", "--submission", csv)
    run("validate_submission.py", csv, "--archive", archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=Path("outputs/reproduction"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--architectures", choices=["dino", "scratch"], nargs="+", default=["dino"])
    parser.add_argument("--dino-models", choices=["base", "pseudo", "tail"], nargs="+", default=["base"])
    parser.add_argument("--blend", type=float, nargs="+")
    parser.add_argument("--dino-inference-sizes", type=int, nargs="+")
    parser.add_argument("--combined-confidence", action="store_true")
    parser.add_argument("--dino-epochs", type=int, default=12)
    parser.add_argument("--scratch-epochs", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--teacher-weights", type=Path)
    args = parser.parse_args()
    if len(set(args.architectures)) != len(args.architectures):
        parser.error("List each architecture at most once")
    if len(set(args.dino_models)) != len(args.dino_models):
        parser.error("List each DINO model at most once")
    count = ("dino" in args.architectures) * len(args.dino_models) + ("scratch" in args.architectures)
    if args.blend and (len(args.blend) != count or min(args.blend) <= 0):
        parser.error("Provide one positive blend weight per checkpoint")
    main(args)

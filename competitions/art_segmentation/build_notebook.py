import argparse
import json
from pathlib import Path
from textwrap import dedent


HERE = Path(__file__).resolve().parent
SOURCES = (
    "data.py", "features.py", "models.py", "prepare.py", "train.py", "predict.py",
    "teacher.py", "select_model.py", "validate_submission.py", "reproduce.py", "requirements.txt",
)


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {
        "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
        "source": dedent(source).lstrip().splitlines(keepends=True),
    }


def make_notebook(args):
    teacher_note = (
        "Модель с псевдометками также загружает веса DeepLabV3–ResNet101. "
        "Если интернет отключён, укажите их путь в `TEACHER_WEIGHTS`. "
        "Архив добавленных областей создаётся автоматически.\n\n"
        if "pseudo" in args.dino_models else ""
    )
    cells = [
        markdown(
            "# Art segmentation\n\n"
            "Подключите данные соревнования через **Add Input**, выберите GPU и включите интернет "
            "для скачивания фиксированной версии весов DINOv2. "
            "При отключённом интернете укажите путь к этим весам в `WEIGHTS`. "
            "Можно задать `ARCHIVE` с путём к исходному ZIP. По умолчанию ноутбук ищет "
            "официальный архив или распакованное приложение соревнования в `/kaggle/input`.\n\n"
            f"{teacher_note}"
            "Разбиение по художникам, обучение, калибровка порогов и проверка CSV "
            "выполняются автоматически. CSV сохранится как `/kaggle/working/submission.csv`.\n"
        ),
        code(f'''
            from pathlib import Path
            import shutil
            import subprocess
            import sys
            from tempfile import TemporaryDirectory
            from zipfile import ZIP_STORED, ZipFile

            ARCHIVE = None
            WEIGHTS = None
            TEACHER_WEIGHTS = None
            ARCHITECTURES = {args.architectures!r}
            DINO_MODELS = {args.dino_models!r}
            BLEND = {args.blend!r}
            DINO_INFERENCE_SIZES = {args.dino_inference_sizes!r}
            COMBINED_CONFIDENCE = {args.combined_confidence!r}
            ROOT = Path("/kaggle/working")
            SOURCE = ROOT / "solution"
            SOURCE.mkdir(exist_ok=True)
        '''),
    ]
    for name in SOURCES:
        cells.append(code(f"%%writefile /kaggle/working/solution/{name}\n" + (HERE / name).read_text()))
    cells.append(code('''
        inputs = Path("/kaggle/input")
        if ARCHIVE is None:
            archives = list(inputs.rglob("art-segmentation.zip"))
            if len(archives) == 1:
                ARCHIVE = archives[0]
            else:
                manifests = list(inputs.rglob("dram_with_unseen.txt"))
                roots = [p.parent.parent for p in manifests
                         if p.parent.name == "test" and (p.parent.parent / "train_labels").is_dir()]
                if len(roots) != 1:
                    raise ValueError("Attach the official competition dataset or set ARCHIVE")
                ARCHIVE = ROOT / "art-segmentation.zip"
                with ZipFile(ARCHIVE, "w", compression=ZIP_STORED) as out:
                    for folder in ("train", "train_labels", "test"):
                        for path in sorted((roots[0] / folder).rglob("*")):
                            if path.is_file() and path.suffix in {".jpg", ".png", ".txt"}:
                                out.write(path, path.relative_to(roots[0]).as_posix())

        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                        str(SOURCE / "requirements.txt")], check=True)
        cmd = [sys.executable, str(SOURCE / "reproduce.py"), "--archive", str(ARCHIVE),
               "--device", "cuda", "--architectures", *ARCHITECTURES,
               "--dino-models", *DINO_MODELS, "--output", str(ROOT / "run")]
        if BLEND:
            cmd.extend(["--blend", *map(str, BLEND)])
        if DINO_INFERENCE_SIZES:
            cmd.extend(["--dino-inference-sizes", *map(str, DINO_INFERENCE_SIZES)])
        if COMBINED_CONFIDENCE:
            cmd.append("--combined-confidence")
        if WEIGHTS is not None:
            cmd.extend(["--weights", str(WEIGHTS)])
        if TEACHER_WEIGHTS is not None:
            cmd.extend(["--teacher-weights", str(TEACHER_WEIGHTS)])
        with TemporaryDirectory(prefix="art-segmentation-") as cache:
            subprocess.run([*cmd, "--cache", cache], check=True)
        shutil.copyfile(ROOT / "run/submission.csv", ROOT / "submission.csv")
        print(ROOT / "submission.csv")
    '''))
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 4,
    }
    args.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--architectures", nargs="+", default=["dino"])
    parser.add_argument("--dino-models", nargs="+", default=["base"])
    parser.add_argument("--blend", type=float, nargs="+")
    parser.add_argument("--dino-inference-sizes", type=int, nargs="+")
    parser.add_argument("--combined-confidence", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "art_segmentation_kaggle.ipynb")
    make_notebook(parser.parse_args())

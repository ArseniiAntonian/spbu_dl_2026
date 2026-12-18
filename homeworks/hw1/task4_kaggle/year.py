"""Задание 4. Регрессия года песни на данных соревнования."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from task3_optimizers.optimizers import AdamW

SEED = 42
BATCH = 512


def load_tables(folder, target=None, id_col=None):
    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    sample = pd.read_csv(folder / "sample_submission.csv")
    if target is None:
        candidates = train.columns.difference(test.columns)
        if len(candidates) != 1:
            raise ValueError("Укажите целевой столбец через --target.")
        target = candidates[0]
    if id_col is None:
        id_col = sample.columns[0]
    if len(sample.columns) != 2 or id_col not in sample:
        raise ValueError(
            "Ожидаются идентификатор и предсказание в sample_submission.csv."
        )
    if not sample[id_col].is_unique or len(test) != len(sample):
        raise ValueError("Проверьте размер шаблона и уникальность идентификаторов.")
    if id_col in test:
        # Порядок в шаблоне может отличаться от порядка в test.
        if not test[id_col].is_unique:
            raise ValueError("Повторяющийся идентификатор в test.")
        test = test.set_index(id_col).loc[sample[id_col]]
    features = [c for c in train if c not in (id_col, target)]
    if not features or set(features) != set(test.columns) - {target}:
        raise ValueError("Проверьте столбцы признаков и параметр --id-col.")

    x = torch.tensor(train[features].to_numpy(dtype="float32"))
    y = torch.tensor(train[target].to_numpy(dtype="float32"))
    x_test = torch.tensor(test[features].to_numpy(dtype="float32"))
    if not all(torch.isfinite(t).all() for t in (x, y, x_test)):
        raise ValueError("Входные данные содержат пропуски или бесконечности.")
    return x, y, x_test, sample, sample.columns.drop(id_col)[0]


def fit_predict(x, y, other, optimizer_class, epochs, metric, y_val=None):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    # Статистики только той части, на которой в этом запуске учим сеть.
    mean = x.mean(0)
    std = x.std(0, correction=0).clamp_min(1e-6)
    x = ((x - mean) / std).clamp(-5, 5)
    other = ((other - mean) / std).clamp(-5, 5)
    center, scale = y.mean(), y.std(correction=0).clamp_min(1e-6)
    y = (y - center) / scale

    model = nn.Sequential(
        nn.Linear(x.shape[1], 256),
        nn.LayerNorm(256),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(256, 128),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(128, 1),
    )
    optimizer = optimizer_class(model.parameters(), lr=0.001, weight_decay=0.01)
    loss_fn = nn.MSELoss() if metric == "rmse" else nn.L1Loss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(x), generator=rng).split(BATCH):
            optimizer.zero_grad()
            loss = loss_fn(model(x[idx]).squeeze(1), y[idx])
            loss.backward()
            optimizer.step()
        if y_val is not None:
            model.eval()
            with torch.no_grad():
                error = model(other).squeeze(1) * scale + center - y_val
                history.append(
                    dict(
                        epoch=epoch,
                        rmse=error.square().mean().sqrt().item(),
                        mae=error.abs().mean().item(),
                    )
                )
    model.eval()
    with torch.no_grad():
        prediction = model(other).squeeze(1) * scale + center
    return prediction, history


def run(folder, epochs=20, metric="rmse", target=None, id_col=None):
    x, y, x_test, sample, output_col = load_tables(folder, target, id_col)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED))
    n = int(0.8 * len(x))
    train, val = order[:n], order[n:]
    history = []
    for label, cls in [("torch.AdamW", torch.optim.AdamW), ("custom.AdamW", AdamW)]:
        _, rows = fit_predict(x[train], y[train], x[val], cls, epochs, metric, y[val])
        best = min(rows, key=lambda row: row[metric])
        print(label, best)
        history.extend(dict(optimizer=label, **row) for row in rows)
        if cls is AdamW:
            best_epoch = best["epoch"]
    pd.DataFrame(history).to_csv(folder / "year_history.csv", index=False)

    # Одну сеть заново учим на всём train. Модели не усредняем.
    predictions, _ = fit_predict(x, y, x_test, AdamW, best_epoch, metric)
    if not torch.isfinite(predictions).all():
        raise ValueError("Обучение разошлось.")
    sample[output_col] = predictions.numpy()
    sample.to_csv(folder / "submission.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--id-col")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--metric", choices=["rmse", "mae"], default="rmse")
    run(**vars(parser.parse_args()))

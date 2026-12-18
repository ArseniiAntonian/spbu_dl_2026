"""Общие условия экспериментов с FashionMNIST (задания 1 и 3)."""

import csv
from pathlib import Path

import torch
from torch import nn
from torchvision.datasets import FashionMNIST

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEED = 42
BATCH = 256
EPOCHS = 5


def save_table(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_data():
    # torchvision проверяет контрольные суммы архивов. Тест оставляем нетронутым.
    FashionMNIST.mirrors = [
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        "https://fashion-mnist.s3.eu-central-1.amazonaws.com/",
    ]
    dataset = FashionMNIST(
        HERE.parents[1] / "notebooks/data", train=True, download=True
    )
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(SEED))
    x = dataset.data[order].float().flatten(1) / 255
    y = dataset.targets[order]
    std, mean = torch.std_mean(x[:55000])
    x = (x - mean) / std
    return x[:55000], y[:55000], x[55000:], y[55000:]


class BaseNetwork(nn.Module):
    def __init__(
        self, act_fn, input_size=784, num_classes=10, hidden_sizes=(512, 256, 256, 128)
    ):
        super().__init__()
        layers = []
        for width in hidden_sizes:
            layers.extend([nn.Linear(input_size, width), act_fn])
            input_size = width
        layers.append(nn.Linear(input_size, num_classes))
        self.layers = nn.ModuleList(layers)

    def forward(self, x, outputs=None):
        x = x.flatten(1)
        for layer in self.layers:
            x = layer(x)
            if outputs is not None:
                x.retain_grad()  # нужен dL/dx и для промежуточных тензоров
                outputs.append(x)
        return x


def make_model(activation="ReLU", init="He"):
    torch.manual_seed(SEED)
    model = BaseNetwork(getattr(nn, activation)())
    for layer in model.layers:
        if not isinstance(layer, nn.Linear):
            continue
        nn.init.zeros_(layer.bias)
        if init == "Constant":
            nn.init.constant_(layer.weight, 0.001)
        elif init == "Normal":
            nn.init.normal_(layer.weight, std=0.01)
        elif init == "Xavier":
            nn.init.xavier_normal_(layer.weight)
        elif init == "He":
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        else:
            raise ValueError(init)
    return model


def train(model, optimizer, data, epochs=EPOCHS):
    x, y, x_val, y_val = data
    # Генератор не зависит от того, сколько случайных чисел ушло на веса.
    rng = torch.Generator().manual_seed(SEED)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        norms = []
        for idx in torch.randperm(len(x), generator=rng).split(BATCH):
            optimizer.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Ошибка стала нечисловой на эпохе {epoch}")
            loss.backward()
            # Глобальная L2-норма до обновления, без клиппинга.
            norms.append(
                torch.stack([p.grad.norm() for p in model.parameters()]).norm()
            )
            optimizer.step()
            total_loss += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            logits = model(x_val)
            history.append(
                dict(
                    epoch=epoch,
                    train_loss=total_loss / len(y),
                    val_loss=loss_fn(logits, y_val).item(),
                    accuracy=(logits.argmax(1) == y_val).float().mean().item(),
                    grad_norm=torch.stack(norms).mean().item(),
                )
            )
    return history

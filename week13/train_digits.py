"""MNIST 3、5、8 三分类。"""
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST

OUT = Path(__file__).resolve().parent / "results"
DATA = Path(os.getenv("MNIST_ROOT", OUT.parent / "data"))
DIGITS = torch.tensor([3, 5, 8])
SEED, BATCH, EPOCHS, LR = 42, 64, 5, 0.001


def samples(dataset, indices):
    x = dataset.data[indices].unsqueeze(1).float() / 255
    y = torch.searchsorted(DIGITS, dataset.targets[indices])
    assert torch.equal(DIGITS[y], dataset.targets[indices])
    return x, y


def split_train(dataset):
    rng = torch.Generator().manual_seed(SEED)
    train, valid = [], []
    for digit in DIGITS:
        ids = torch.where(dataset.targets == digit)[0]
        ids = ids[torch.randperm(len(ids), generator=rng)]
        train.append(ids[:1000])
        valid.append(ids[1000:1200])
    return samples(dataset, torch.cat(train)), samples(dataset, torch.cat(valid))


def gallery(x, y, path, pred=None, ids=None):
    fig, axes = plt.subplots(1, len(x), figsize=(2 * len(x), 2.5), layout="constrained")
    for i, ax in enumerate(axes):
        ax.imshow(x[i, 0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        title = f"Label {DIGITS[y[i]]}"
        if pred is not None:
            title = f"Test #{ids[i]}\nTrue {DIGITS[y[i]]}   Pred {DIGITS[pred[i]]}"
        ax.set_title(title, color="#b54324" if pred is not None and pred[i] != y[i] else "#12665e")
        ax.axis("off")
    fig.savefig(OUT / path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch).argmax(1) for batch in x.split(BATCH)])


def train_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total = 0
    for x, y in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    train, (vx, vy) = split_train(MNIST(DATA, train=True, download=True))
    loader = DataLoader(TensorDataset(*train), batch_size=BATCH, shuffle=True)
    model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Flatten(), nn.Linear(1568, 3))
    batch, labels = next(iter(loader))
    gallery(batch[:8], labels[:8], "batch.png")
    with torch.no_grad():
        for layer, shape in zip(model, [(8,28,28), (8,28,28), (8,14,14), (1568,), (3,)]):
            batch = layer(batch)
            assert batch.shape[1:] == shape

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    initial = model[0].weight.detach().clone()
    with (OUT / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "valid_correct", "valid_total", "valid_accuracy"])
        for epoch in range(EPOCHS + 1):
            loss = train_epoch(model, loader, optimizer, loss_fn) if epoch else ""
            correct = int((predict(model, vx) == vy).sum())
            writer.writerow([epoch, loss, correct, len(vy), correct / len(vy)])
    assert not torch.equal(initial, model[0].weight)
    torch.save(model.state_dict(), OUT / "cnn.pt")

    # 五轮完成后固定权重，测试集只推理一次。
    test = MNIST(DATA, train=False, download=True)
    ids = torch.where(torch.isin(test.targets, DIGITS))[0]
    x, y = samples(test, ids)
    pred = predict(model, x)
    correct = int((pred == y).sum())
    with (OUT / "test.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["correct", "total", "accuracy"])
        writer.writerow([correct, len(y), correct / len(y)])
    errors = torch.where(pred != y)[0]
    if len(errors):
        i = errors[0]
        refs = torch.where((pred == y) & (y == y[i]))[0][:2]
        chosen = torch.cat([refs, errors[:1]])
        gallery(x[chosen], y[chosen], "error.png", pred[chosen], ids[chosen])
    print(f"Test: {correct}/{len(y)} = {correct/len(y):.2%}")


if __name__ == "__main__":
    main()

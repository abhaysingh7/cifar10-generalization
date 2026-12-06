"""Reproduce the archived PyTorch CIFAR-10 tutorial and test on CIFAR-10.1 v6."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import torchvision
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import download_url


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / ".cache" / "pytorch-cifar"
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
SEEDS = (7, 21, 42)
BATCH_SIZE = 4
EPOCHS = 2
CIFAR101_URL = "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/"
CIFAR101_FILES = {
    "cifar10.1_v6_data.npy": "2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6",
    "cifar10.1_v6_labels.npy": "ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448",
}
HISTORICAL_REFERENCE = {
    "reported_accuracy": 0.56,
    "source": "https://www.jwri.osaka-u.ac.jp/~tecd/technicalreport20230206.pdf#page=19",
    "description": "Independent two-epoch tutorial run reported at whole-percent precision",
}


def tensor_dataset(images, labels, size):
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if images.shape != (size, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError(f"Expected {size:,} RGB images stored as uint8")
    if not np.array_equal(np.bincount(labels), np.full(10, size // 10)):
        raise ValueError(f"Expected {size // 10:,} labels per class")
    inputs = torch.from_numpy(images).permute(0, 3, 1, 2).float()
    inputs.div_(255).sub_(0.5).div_(0.5)
    return TensorDataset(inputs, torch.from_numpy(labels))


def load_sets(data_dir):
    train = CIFAR10(data_dir, train=True, download=True)
    original = CIFAR10(data_dir, train=False, download=True)
    fresh = []
    for filename, checksum in CIFAR101_FILES.items():
        path = data_dir / filename
        if not path.is_file():
            download_url(CIFAR101_URL + filename, data_dir, filename=filename)
        if sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"SHA-256 mismatch for {filename}")
        fresh.append(np.load(path, allow_pickle=False))
    return tensor_dataset(train.data, train.targets, 50_000), {
        "cifar10": tensor_dataset(original.data, original.targets, 10_000),
        "cifar10_1_v6": tensor_dataset(*fresh, 2_000),
    }


def build_model():
    model = nn.Sequential(
        nn.Conv2d(3, 6, 5), nn.ReLU(), nn.MaxPool2d(2, 2),
        nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2, 2),
        nn.Flatten(),
        nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
        nn.Linear(120, 84), nn.ReLU(),
        nn.Linear(84, 10),
    )
    assert sum(parameter.numel() for parameter in model.parameters()) == 62_006
    return model


@torch.inference_mode()
def evaluate(model, dataset):
    model.eval()
    counts = torch.zeros(100, dtype=torch.int64)
    for images, labels in DataLoader(dataset, batch_size=BATCH_SIZE):
        predicted = model(images).argmax(dim=1)
        counts += torch.bincount(10 * labels + predicted, minlength=100)
    matrix = counts.reshape(10, 10)
    correct = matrix.diag()
    support = matrix.sum(dim=1)
    return {
        "examples": len(dataset),
        "accuracy": int(correct.sum()) / len(dataset),
        "macro_f1": float((2 * correct.double() / (support + matrix.sum(dim=0))).mean()),
        "per_class_accuracy": (correct.double() / support).tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def run(data_dir, output):
    assert (torch.__version__, torchvision.__version__, np.__version__) == ("2.5.1", "0.20.1", "1.26.4")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, test_sets = load_sets(data_dir)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    results = {
        "tutorial": json.loads((HERE / "references" / "tutorial-source.json").read_text()),
        "historical_reference": HISTORICAL_REFERENCE,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "model_parameters": 62_006,
        "optimizer": {"name": "SGD", "learning_rate": 0.001, "momentum": 0.9},
        "class_order": CLASSES,
        "planned_seeds": SEEDS,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": "cpu",
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
        },
        "runs": [],
    }
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = build_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        criterion = nn.CrossEntropyLoss()
        loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(seed))
        losses = []
        print(f"\nSeed {seed}", flush=True)
        for epoch in range(EPOCHS):
            loss_total = 0.0
            for batch, (images, labels) in enumerate(loader, start=1):
                optimizer.zero_grad()
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()
                loss_total += float(loss.detach())
                if batch % 5000 == 0:
                    print(f"  Epoch {epoch + 1}/{EPOCHS}: batch {batch:,}/{len(loader):,}", flush=True)
            losses.append(loss_total / len(loader))
            print(f"  Epoch {epoch + 1}: mean loss {losses[-1]:.3f}", flush=True)

        checkpoint = checkpoints / f"seed-{seed}.pt"
        torch.save(model.state_dict(), checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        scores = {name: evaluate(model, dataset) for name, dataset in test_sets.items()}
        for name, score in scores.items():
            print(f"  {name}: {score['accuracy']:.2%}", flush=True)
        results["runs"].append({"seed": seed, "training": {"loss": losses}, **scores})
        temporary = output / "metrics.tmp"
        temporary.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "runs" / "reproduction")
    args = parser.parse_args()
    run(args.data_dir, args.output)

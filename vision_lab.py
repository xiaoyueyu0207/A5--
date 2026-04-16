from __future__ import annotations

import math
import pickle
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits, make_moons
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    resnet18,
    resnet34,
    resnet50,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
DIGIT_CLASSES = [str(i) for i in range(10)]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def project_root() -> Path:
    return Path(__file__).resolve().parent


def _candidate_data_dirs() -> list[Path]:
    root = project_root()
    candidates = [root / "data", root.parent / "A4实验" / "data"]
    unique: list[Path] = []
    for path in candidates:
        if path not in unique:
            unique.append(path)
    return unique


def ensure_cifar10_available() -> Path:
    for data_dir in _candidate_data_dirs():
        extract_dir = data_dir / "cifar-10-batches-py"
        if extract_dir.exists():
            return extract_dir

    data_dir = project_root() / "data"
    archive_path = data_dir / "cifar-10-python.tar.gz"
    extract_dir = data_dir / "cifar-10-batches-py"
    data_dir.mkdir(parents=True, exist_ok=True)

    if not archive_path.exists():
        try:
            urllib.request.urlretrieve(CIFAR_URL, archive_path)
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "未找到本地 CIFAR-10 数据，且当前无法联网下载。请将 "
                "`cifar-10-python.tar.gz` 放到 `A5实验/data/` 或复用 `A4实验/data/`。"
            ) from exc

    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=data_dir)
    return extract_dir


def _load_cifar_batch(batch_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with batch_path.open("rb") as handle:
        payload = pickle.load(handle, encoding="bytes")
    images = payload[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.array(payload[b"labels"], dtype=np.int64)
    return images, labels


def _balanced_subset(
    images: np.ndarray,
    labels: np.ndarray,
    limit: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if limit >= len(labels):
        return images, labels

    rng = np.random.default_rng(seed)
    class_ids = np.unique(labels)
    per_class = max(limit // len(class_ids), 1)
    extra = limit % len(class_ids)
    selected: list[np.ndarray] = []

    for idx, class_id in enumerate(class_ids):
        class_indices = np.flatnonzero(labels == class_id)
        rng.shuffle(class_indices)
        take = min(len(class_indices), per_class + (1 if idx < extra else 0))
        selected.append(class_indices[:take])

    chosen = np.concatenate(selected)
    rng.shuffle(chosen)
    return images[chosen], labels[chosen]


@st.cache_data(show_spinner=False)
def load_cifar10_subset(
    train_limit: int = 1200,
    test_limit: int = 400,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    root = ensure_cifar10_available()
    train_images_list: list[np.ndarray] = []
    train_labels_list: list[np.ndarray] = []

    for batch_index in range(1, 6):
        images, labels = _load_cifar_batch(root / f"data_batch_{batch_index}")
        train_images_list.append(images)
        train_labels_list.append(labels)

    train_images = np.concatenate(train_images_list, axis=0)
    train_labels = np.concatenate(train_labels_list, axis=0)
    test_images, test_labels = _load_cifar_batch(root / "test_batch")

    train_images, train_labels = _balanced_subset(train_images, train_labels, train_limit, seed)
    test_images, test_labels = _balanced_subset(test_images, test_labels, test_limit, seed + 1)
    return train_images, train_labels, test_images, test_labels


@st.cache_data(show_spinner=False)
def load_digits_dataset(image_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    digits = load_digits()
    resized_images = []
    for image in digits.images:
        scaled = (image / image.max()) * 255.0
        resized = cv2.resize(scaled.astype(np.uint8), (image_size, image_size), interpolation=cv2.INTER_CUBIC)
        resized_images.append(resized)
    images = np.stack(resized_images).astype(np.uint8)
    labels = digits.target.astype(np.int64)
    return images, labels


def _hog_hist_for_cell(magnitude: np.ndarray, angle: np.ndarray, bins: int) -> np.ndarray:
    hist = np.zeros(bins, dtype=np.float32)
    bin_width = 180.0 / bins
    flat_mag = magnitude.reshape(-1)
    flat_angle = angle.reshape(-1)
    for mag, ang in zip(flat_mag, flat_angle):
        idx = int(np.clip(ang // bin_width, 0, bins - 1))
        hist[idx] += float(mag)
    return hist


def extract_dense_hog_descriptors(
    image: np.ndarray,
    patch_size: int = 8,
    cell_size: int = 4,
    bins: int = 9,
) -> np.ndarray:
    gray = image.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx * gx + gy * gy)
    angle = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0

    descriptors: list[np.ndarray] = []
    for top in range(0, gray.shape[0] - patch_size + 1, patch_size):
        for left in range(0, gray.shape[1] - patch_size + 1, patch_size):
            patch_mag = magnitude[top : top + patch_size, left : left + patch_size]
            patch_ang = angle[top : top + patch_size, left : left + patch_size]
            cells: list[np.ndarray] = []
            for cy in range(0, patch_size, cell_size):
                for cx in range(0, patch_size, cell_size):
                    cell_mag = patch_mag[cy : cy + cell_size, cx : cx + cell_size]
                    cell_ang = patch_ang[cy : cy + cell_size, cx : cx + cell_size]
                    cells.append(_hog_hist_for_cell(cell_mag, cell_ang, bins))
            descriptor = np.concatenate(cells).astype(np.float32)
            norm = np.linalg.norm(descriptor) + 1e-6
            descriptors.append(descriptor / norm)
    return np.stack(descriptors)


def _build_bow_features(
    images: np.ndarray,
    kmeans: KMeans,
    patch_size: int,
    cell_size: int,
    bins: int,
) -> np.ndarray:
    features = []
    for image in images:
        descriptors = extract_dense_hog_descriptors(image, patch_size=patch_size, cell_size=cell_size, bins=bins)
        assignments = kmeans.predict(descriptors)
        histogram = np.bincount(assignments, minlength=kmeans.n_clusters).astype(np.float32)
        histogram /= histogram.sum() + 1e-6
        features.append(histogram)
    return np.stack(features)


def run_hog_bow_svm_experiment(
    vocab_size: int = 32,
    c_value: float = 5.0,
    test_ratio: float = 0.25,
    sample_limit: int = 1200,
    random_state: int = 7,
    patch_size: int = 8,
    cell_size: int = 4,
    bins: int = 9,
) -> dict[str, object]:
    images, labels = load_digits_dataset(32)
    rng = np.random.default_rng(random_state)
    if sample_limit < len(labels):
        indices = rng.choice(len(labels), size=sample_limit, replace=False)
        images = images[indices]
        labels = labels[indices]

    x_train, x_test, y_train, y_test = train_test_split(
        images,
        labels,
        test_size=test_ratio,
        random_state=random_state,
        stratify=labels,
    )

    train_descriptors = [
        extract_dense_hog_descriptors(image, patch_size=patch_size, cell_size=cell_size, bins=bins)
        for image in x_train
    ]
    descriptor_pool = np.concatenate(train_descriptors, axis=0)
    max_samples = min(len(descriptor_pool), 4000)
    descriptor_indices = rng.choice(len(descriptor_pool), size=max_samples, replace=False)
    descriptor_pool = descriptor_pool[descriptor_indices]

    kmeans = KMeans(n_clusters=vocab_size, n_init=10, random_state=random_state)
    kmeans.fit(descriptor_pool)

    bow_train = _build_bow_features(x_train, kmeans, patch_size, cell_size, bins)
    bow_test = _build_bow_features(x_test, kmeans, patch_size, cell_size, bins)

    scaler = StandardScaler()
    bow_train_scaled = scaler.fit_transform(bow_train)
    bow_test_scaled = scaler.transform(bow_test)

    classifier = SVC(C=c_value, kernel="rbf", gamma="scale", random_state=random_state)
    classifier.fit(bow_train_scaled, y_train)
    y_pred = classifier.predict(bow_test_scaled)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    sample_index = 0
    sample_pred = int(y_pred[sample_index])
    sample_hist = bow_test[sample_index]
    sample_descriptors = extract_dense_hog_descriptors(
        x_test[sample_index], patch_size=patch_size, cell_size=cell_size, bins=bins
    )

    return {
        "accuracy": float(np.mean(y_pred == y_test)),
        "confusion_matrix": cm,
        "classification_report": report,
        "x_test": x_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "bow_test": bow_test,
        "sample_image": x_test[sample_index],
        "sample_label": int(y_test[sample_index]),
        "sample_pred": sample_pred,
        "sample_histogram": sample_hist,
        "sample_descriptors": sample_descriptors,
        "descriptor_dim": int(sample_descriptors.shape[1]),
        "descriptors_per_image": int(sample_descriptors.shape[0]),
        "vocab_size": vocab_size,
    }


def generate_backprop_dataset(
    n_samples: int = 240,
    noise: float = 0.18,
    random_state: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    x, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    return x.astype(np.float32), y.reshape(-1, 1).astype(np.float32)


def init_backprop_model(hidden_units: int = 8, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "W1": (0.8 * rng.standard_normal((2, hidden_units))).astype(np.float32),
        "b1": np.zeros((1, hidden_units), dtype=np.float32),
        "W2": (0.8 * rng.standard_normal((hidden_units, 1))).astype(np.float32),
        "b2": np.zeros((1, 1), dtype=np.float32),
    }


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def backprop_forward(
    model: dict[str, np.ndarray],
    x: np.ndarray,
) -> dict[str, np.ndarray]:
    z1 = x @ model["W1"] + model["b1"]
    a1 = np.tanh(z1)
    z2 = a1 @ model["W2"] + model["b2"]
    y_hat = sigmoid(z2)
    return {"z1": z1, "a1": a1, "z2": z2, "y_hat": y_hat}


def backprop_loss(y_hat: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(y * np.log(y_hat + 1e-8) + (1.0 - y) * np.log(1.0 - y_hat + 1e-8)))


def backprop_accuracy(y_hat: np.ndarray, y: np.ndarray) -> float:
    pred = (y_hat >= 0.5).astype(np.float32)
    return float(np.mean(pred == y))


def backprop_backward(
    model: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    cache: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    batch_size = x.shape[0]
    dz2 = (cache["y_hat"] - y) / batch_size
    dW2 = cache["a1"].T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)
    da1 = dz2 @ model["W2"].T
    dz1 = da1 * (1.0 - np.square(cache["a1"]))
    dW1 = x.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)
    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}


def train_backprop_epochs(
    model: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
    epochs: int,
    history: list[dict[str, float]] | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, float]]]:
    history = history or []
    for _ in range(epochs):
        cache = backprop_forward(model, x)
        grads = backprop_backward(model, x, y, cache)
        model["W1"] -= learning_rate * grads["dW1"]
        model["b1"] -= learning_rate * grads["db1"]
        model["W2"] -= learning_rate * grads["dW2"]
        model["b2"] -= learning_rate * grads["db2"]
        cache = backprop_forward(model, x)
        history.append(
            {
                "loss": backprop_loss(cache["y_hat"], y),
                "accuracy": backprop_accuracy(cache["y_hat"], y),
            }
        )
    return model, history


def single_sample_backprop_details(
    model: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    sample_index: int,
) -> dict[str, object]:
    x_single = x[sample_index : sample_index + 1]
    y_single = y[sample_index : sample_index + 1]
    cache = backprop_forward(model, x_single)
    grads = backprop_backward(model, x_single, y_single, cache)
    return {
        "x": x_single,
        "y": y_single,
        "z1": cache["z1"],
        "a1": cache["a1"],
        "z2": cache["z2"],
        "y_hat": cache["y_hat"],
        "grads": grads,
    }


def plot_decision_boundary(
    model: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
) -> plt.Figure:
    x_min, x_max = x[:, 0].min() - 0.5, x[:, 0].max() + 0.5
    y_min, y_max = x[:, 1].min() - 0.5, x[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 220), np.linspace(y_min, y_max, 220))
    grid = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    probs = backprop_forward(model, grid)["y_hat"].reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6.3, 5.1))
    contour = ax.contourf(xx, yy, probs, levels=20, cmap="RdYlBu", alpha=0.78)
    ax.scatter(x[:, 0], x[:, 1], c=y.ravel(), cmap="coolwarm", s=24, edgecolors="k", linewidths=0.35)
    ax.set_title("2D Data and Decision Boundary")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    fig.colorbar(contour, ax=ax, shrink=0.86, label="P(class=1)")
    fig.tight_layout()
    return fig


def plot_loss_curve(history: list[dict[str, float]], title: str = "Training History") -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
    if history:
        epochs = np.arange(1, len(history) + 1)
        losses = [item["loss"] for item in history]
        accs = [item["accuracy"] for item in history]
        axes[0].plot(epochs, losses, color="#b23a48", lw=2.0)
        axes[1].plot(epochs, accs, color="#2a6f97", lw=2.0)
    axes[0].set_title("Loss")
    axes[1].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[1].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Cross-Entropy")
    axes[1].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.22, linestyle="--")
    axes[1].grid(alpha=0.22, linestyle="--")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


class LeNet5(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.conv1(x))
        x = self.pool(x)
        x = torch.tanh(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)


def _prepare_lenet_tensors(random_state: int = 7) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    images, labels = load_digits_dataset(32)
    tensors = np.stack([img.astype(np.float32) / 255.0 for img in images])[:, None, :, :]
    x_train, x_test, y_train, y_test = train_test_split(
        tensors,
        labels,
        test_size=0.25,
        random_state=random_state,
        stratify=labels,
    )
    return (
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )


def _accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return float((preds == labels).float().mean().item())


def train_lenet_digits(
    epochs: int = 6,
    batch_size: int = 64,
    learning_rate: float = 0.01,
    train_size: int = 1200,
    random_state: int = 7,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(random_state)

    x_train, y_train, x_test, y_test = _prepare_lenet_tensors(random_state)
    train_size = min(train_size, x_train.shape[0])
    x_train = x_train[:train_size]
    y_train = y_train[:train_size]

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)

    model = LeNet5(num_classes=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    history: list[dict[str, float]] = []
    start = time.perf_counter()
    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * xb.size(0)
            total_correct += int((logits.argmax(dim=1) == yb).sum().item())
            total_count += int(xb.size(0))

        model.eval()
        eval_loss = 0.0
        eval_correct = 0
        eval_count = 0
        all_preds: list[np.ndarray] = []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                eval_loss += float(loss.item()) * xb.size(0)
                eval_correct += int((logits.argmax(dim=1) == yb).sum().item())
                eval_count += int(xb.size(0))
                all_preds.append(logits.argmax(dim=1).cpu().numpy())

        history.append(
            {
                "train_loss": total_loss / total_count,
                "train_acc": total_correct / total_count,
                "test_loss": eval_loss / eval_count,
                "test_acc": eval_correct / eval_count,
            }
        )

    elapsed = time.perf_counter() - start
    y_pred = np.concatenate(all_preds)
    cm = confusion_matrix(y_test.numpy(), y_pred)

    with torch.no_grad():
        sample_logits = model(x_test[:16].to(device)).cpu()
        sample_probs = torch.softmax(sample_logits, dim=1).numpy()
        sample_preds = sample_logits.argmax(dim=1).numpy()

    return {
        "history": history,
        "confusion_matrix": cm,
        "test_images": x_test[:16].numpy(),
        "test_labels": y_test[:16].numpy(),
        "sample_preds": sample_preds,
        "sample_probs": sample_probs,
        "final_test_acc": history[-1]["test_acc"],
        "final_test_loss": history[-1]["test_loss"],
        "elapsed_seconds": elapsed,
        "device": str(device),
    }


class CIFARTensorDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, image_size: int = 224) -> None:
        self.images = images
        self.labels = labels
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = torch.from_numpy(self.images[index]).permute(2, 0, 1).float() / 255.0
        image = F.interpolate(
            image.unsqueeze(0),
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        label = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return image, label


def _resnet_builder(name: str):
    mapping = {
        "ResNet18": (resnet18, ResNet18_Weights.DEFAULT),
        "ResNet34": (resnet34, ResNet34_Weights.DEFAULT),
        "ResNet50": (resnet50, ResNet50_Weights.DEFAULT),
    }
    if name not in mapping:
        raise ValueError(f"Unsupported model: {name}")
    return mapping[name]


@dataclass
class ResNetResult:
    model_name: str
    params_million: float
    trainable_million: float
    best_acc: float
    final_acc: float
    history: list[dict[str, float]]
    elapsed_seconds: float


def compare_pretrained_resnets(
    model_names: list[str],
    train_size: int = 600,
    test_size: int = 300,
    epochs: int = 1,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    random_state: int = 7,
) -> dict[str, object]:
    if not model_names:
        raise ValueError("至少需要选择一个 ResNet 模型。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(random_state)
    train_images, train_labels, test_images, test_labels = load_cifar10_subset(train_size, test_size, random_state)

    train_loader = DataLoader(CIFARTensorDataset(train_images, train_labels), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(CIFARTensorDataset(test_images, test_labels), batch_size=batch_size, shuffle=False)

    results: list[ResNetResult] = []
    sample_payload: dict[str, object] | None = None

    for model_name in model_names:
        builder, weights = _resnet_builder(model_name)
        try:
            model = builder(weights=weights)
        except Exception as exc:
            raise RuntimeError(
                f"{model_name} 的预训练权重加载失败。首次使用需要联网下载 torchvision 官方权重。"
            ) from exc

        for param in model.parameters():
            param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, len(CIFAR_CLASSES))
        model = model.to(device)

        optimizer = torch.optim.Adam(model.fc.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        history: list[dict[str, float]] = []
        start = time.perf_counter()

        for _ in range(epochs):
            model.train()
            total_loss = 0.0
            total_correct = 0
            total_count = 0
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item()) * xb.size(0)
                total_correct += int((logits.argmax(dim=1) == yb).sum().item())
                total_count += int(xb.size(0))

            model.eval()
            eval_loss = 0.0
            eval_correct = 0
            eval_count = 0
            all_preds: list[np.ndarray] = []
            all_labels: list[np.ndarray] = []
            with torch.no_grad():
                for xb, yb in test_loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    eval_loss += float(loss.item()) * xb.size(0)
                    eval_correct += int((logits.argmax(dim=1) == yb).sum().item())
                    eval_count += int(xb.size(0))
                    all_preds.append(logits.argmax(dim=1).cpu().numpy())
                    all_labels.append(yb.cpu().numpy())

            history.append(
                {
                    "train_loss": total_loss / total_count,
                    "train_acc": total_correct / total_count,
                    "test_loss": eval_loss / eval_count,
                    "test_acc": eval_correct / eval_count,
                }
            )

        elapsed = time.perf_counter() - start
        total_params = sum(p.numel() for p in model.parameters()) / 1_000_000
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1_000_000

        results.append(
            ResNetResult(
                model_name=model_name,
                params_million=total_params,
                trainable_million=trainable_params,
                best_acc=max(item["test_acc"] for item in history),
                final_acc=history[-1]["test_acc"],
                history=history,
                elapsed_seconds=elapsed,
            )
        )

        if sample_payload is None:
            y_pred = np.concatenate(all_preds)
            y_true = np.concatenate(all_labels)
            sample_payload = {
                "confusion_matrix": confusion_matrix(y_true, y_pred),
                "sample_images": test_images[:12],
                "sample_labels": test_labels[:12],
                "sample_preds": y_pred[:12],
            }

    return {
        "results": results,
        "sample_payload": sample_payload,
        "device": str(device),
        "train_size": train_size,
        "test_size": test_size,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    title: str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)

    thresh = cm.max() / 2 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#17324d",
                fontsize=7.5,
            )
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


def plot_histogram(values: np.ndarray, title: str, xlabel: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.bar(np.arange(len(values)), values, color="#4d7c8a")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", alpha=0.22, linestyle="--")
    fig.tight_layout()
    return fig


def plot_lenet_history(history: list[dict[str, float]]) -> plt.Figure:
    epochs = np.arange(1, len(history) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes[0].plot(epochs, [item["train_loss"] for item in history], color="#bc6c25", lw=2.0, label="train")
    axes[0].plot(epochs, [item["test_loss"] for item in history], color="#8d99ae", lw=2.0, label="test")
    axes[1].plot(epochs, [item["train_acc"] for item in history], color="#1d3557", lw=2.0, label="train")
    axes[1].plot(epochs, [item["test_acc"] for item in history], color="#2a9d8f", lw=2.0, label="test")
    axes[0].set_title("Loss Curve")
    axes[1].set_title("Accuracy Curve")
    axes[0].set_xlabel("Epoch")
    axes[1].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_ylabel("Accuracy")
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False)
    axes[0].grid(alpha=0.22, linestyle="--")
    axes[1].grid(alpha=0.22, linestyle="--")
    fig.tight_layout()
    return fig


def plot_digit_prediction_grid(
    images: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
) -> plt.Figure:
    total = len(labels)
    cols = 4
    rows = math.ceil(total / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(8.2, 2.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes):
        if idx >= total:
            ax.axis("off")
            continue
        ax.imshow(images[idx, 0], cmap="gray")
        color = "#2a9d8f" if int(labels[idx]) == int(preds[idx]) else "#c1121f"
        ax.set_title(f"T:{labels[idx]} / P:{preds[idx]}", color=color, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_resnet_comparison(results: list[ResNetResult]) -> plt.Figure:
    names = [item.model_name for item in results]
    accs = [item.final_acc for item in results]
    times = [item.elapsed_seconds for item in results]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    axes[0].bar(names, accs, color=["#457b9d", "#1d3557", "#e76f51"][: len(names)])
    axes[1].bar(names, times, color=["#9c6644", "#6c757d", "#2a9d8f"][: len(names)])
    axes[0].set_title("Test Accuracy")
    axes[1].set_title("Training Time (s)")
    axes[0].set_ylim(0.0, min(1.0, max(accs) + 0.1))
    axes[0].grid(axis="y", alpha=0.22, linestyle="--")
    axes[1].grid(axis="y", alpha=0.22, linestyle="--")
    for ax in axes:
        for label in ax.get_xticklabels():
            label.set_rotation(0)
    fig.tight_layout()
    return fig


def plot_resnet_history(results: list[ResNetResult]) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for result in results:
        epochs = np.arange(1, len(result.history) + 1)
        axes[0].plot(epochs, [item["test_loss"] for item in result.history], marker="o", lw=2.0, label=result.model_name)
        axes[1].plot(epochs, [item["test_acc"] for item in result.history], marker="o", lw=2.0, label=result.model_name)
    axes[0].set_title("Test Loss")
    axes[1].set_title("Test Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[1].set_xlabel("Epoch")
    axes[0].grid(alpha=0.22, linestyle="--")
    axes[1].grid(alpha=0.22, linestyle="--")
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_cifar_prediction_grid(
    images: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
) -> plt.Figure:
    total = len(labels)
    cols = 4
    rows = math.ceil(total / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(9.0, 2.5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes):
        if idx >= total:
            ax.axis("off")
            continue
        ax.imshow(images[idx])
        label_name = CIFAR_CLASSES[int(labels[idx])]
        pred_name = CIFAR_CLASSES[int(preds[idx])]
        color = "#2a9d8f" if label_name == pred_name else "#c1121f"
        ax.set_title(f"T:{label_name}\nP:{pred_name}", color=color, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    return fig

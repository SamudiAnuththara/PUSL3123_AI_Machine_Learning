"""Shared reproducible utilities for Assessment 1 (CIFAR-10) notebooks."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Automatically detect CUDA if available; otherwise default safely to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_assessment_dir(start_dir: Optional[Path] = None) -> Path:
    """Locate Assessment_1_CIFAR10 directory from either project root or notebooks/."""
    cwd = (start_dir or Path.cwd()).resolve()
    candidates = [
        cwd / "Assessment_1_CIFAR10",
        cwd.parent,
        cwd,
        cwd.parent.parent / "Assessment_1_CIFAR10",
    ]
    for candidate in candidates:
        if (candidate / "results" / "cifar10_split_indices.json").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate Assessment_1_CIFAR10 with saved split indices from {cwd}"
    )


def load_cifar10_config(assessment_dir: Path) -> tuple[dict, dict]:
    """Load the saved split indices and preprocessing configuration from Exercise 1."""
    split_path = assessment_dir / "results" / "cifar10_split_indices.json"
    preproc_path = assessment_dir / "results" / "cifar10_preprocessing_config.json"
    with open(split_path, "r", encoding="utf-8") as f:
        split_data = json.load(f)
    with open(preproc_path, "r", encoding="utf-8") as f:
        preproc_data = json.load(f)
    return split_data, preproc_data


def _to_normalised_tensor_dataset(
    raw_images: np.ndarray,
    raw_targets: list[int],
    indices: Optional[list[int]],
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> TensorDataset:
    """Convert uint8 HWC NumPy images into a normalised float32 CHW TensorDataset."""
    if indices is not None:
        imgs = raw_images[indices]
        lbls = np.asarray(raw_targets, dtype=np.int64)[indices]
    else:
        imgs = raw_images
        lbls = np.asarray(raw_targets, dtype=np.int64)

    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(torch.float32) / 255.0
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - mean_t) / std_t
    y = torch.from_numpy(lbls)
    return TensorDataset(x, y)


def load_cifar10_dataloaders(
    assessment_dir: Path,
    batch_size: Optional[int] = None,
    train_transform: Optional[Callable] = None,
    seed: Optional[int] = None,
    num_workers: int = 0,
    cache_deterministic: bool = False,
):
    """Create reproducible CIFAR-10 train, val, and held-out test DataLoaders."""
    split_data, preproc_data = load_cifar10_config(assessment_dir)
    use_seed = seed if seed is not None else int(split_data["seed"])
    use_batch_size = batch_size if batch_size is not None else int(preproc_data["batch_size"])

    mean = tuple(preproc_data["channel_mean"])
    std = tuple(preproc_data["channel_std"])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    use_train_transform = train_transform if train_transform is not None else eval_transform

    data_dir = assessment_dir / "data"
    train_full = datasets.CIFAR10(
        root=str(data_dir), train=True, download=False, transform=use_train_transform
    )
    val_full = datasets.CIFAR10(
        root=str(data_dir), train=True, download=False, transform=eval_transform
    )
    test_raw = datasets.CIFAR10(
        root=str(data_dir), train=False, download=False, transform=eval_transform
    )

    if cache_deterministic and train_transform is None:
        train_dataset = _to_normalised_tensor_dataset(
            train_full.data, train_full.targets, split_data["train_indices"], mean, std
        )
    else:
        train_dataset = Subset(train_full, split_data["train_indices"])

    if cache_deterministic:
        val_dataset = _to_normalised_tensor_dataset(
            val_full.data, val_full.targets, split_data["val_indices"], mean, std
        )
        test_dataset = _to_normalised_tensor_dataset(
            test_raw.data, test_raw.targets, None, mean, std
        )
    else:
        val_dataset = Subset(val_full, split_data["val_indices"])
        test_dataset = test_raw

    generator = torch.Generator().manual_seed(use_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=use_batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=use_batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=use_batch_size, shuffle=False, num_workers=num_workers
    )

    meta = {
        "classes": split_data["classes"],
        "num_classes": len(split_data["classes"]),
        "channel_mean": mean,
        "channel_std": std,
        "batch_size": use_batch_size,
        "seed": use_seed,
        "num_train": len(train_dataset),
        "num_val": len(val_dataset),
        "num_test": len(test_dataset),
    }
    return train_loader, val_loader, test_loader, meta


def inspect_trainable_layers(model: nn.Module) -> tuple[list[tuple[str, nn.Module]], int, pd.DataFrame]:
    """Return trainable leaf layers, total trainable parameters, and a breakdown DataFrame."""
    rows = []
    trainable_layers = []
    total_trainable = 0

    for name, module in model.named_modules():
        params = [p for p in module.parameters(recurse=False) if p.requires_grad]
        if params:
            n_params = sum(p.numel() for p in params)
            trainable_layers.append((name, module))
            total_trainable += n_params
            rows.append({
                "Layer Name": name,
                "Module Type": module.__class__.__name__,
                "Details": str(module),
                "Trainable Params": n_params,
            })

    breakdown_df = pd.DataFrame(rows)
    return trainable_layers, total_trainable, breakdown_df


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimiser: optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimiser.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimiser.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    return_preds: bool = False,
):
    """Evaluate model without gradient tracking; optionally return ground-truth and predictions."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

        if return_preds:
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    avg_loss = running_loss / total
    accuracy = correct / total

    if return_preds:
        return avg_loss, accuracy, np.concatenate(all_targets), np.concatenate(all_preds)
    return avg_loss, accuracy


def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimiser: optim.Optimizer,
    device: torch.device,
    num_epochs: int = 15,
    checkpoint_path: Optional[Path] = None,
    desc: str = "Training",
    verbose: bool = True,
) -> dict:
    """Train and validate a model across epochs, optionally checkpointing best validation accuracy."""
    history = []
    best_val_acc = -1.0
    best_epoch = -1
    best_state = None

    start_time = time.perf_counter()

    for epoch in tqdm(range(1, num_epochs + 1), desc=desc):
        ep_start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimiser, device)
        val_loss, val_acc = evaluate_model(model, val_loader, criterion, device)
        ep_time = time.perf_counter() - ep_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "epoch_time_s": ep_time,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if checkpoint_path is not None:
                torch.save(best_state, checkpoint_path)

        if verbose:
            print(
                f"Epoch {epoch:02d}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc * 100:5.2f}% | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc * 100:5.2f}% | "
                f"Time: {ep_time:.2f}s"
            )

    total_time = time.perf_counter() - start_time
    history_df = pd.DataFrame(history)

    return {
        "history_df": history_df,
        "best_val_acc": float(best_val_acc),
        "best_epoch": int(best_epoch),
        "best_state": best_state,
        "total_time_s": float(total_time),
    }

"""Training / evaluation loops for the classification experiments.

The optimisation settings follow the authors' Keras scripts where the paper is silent:
Adam (learning rate 1e-3), categorical cross-entropy, ``ReduceLROnPlateau`` on the training
loss (factor 0.8, patience 50, minimum 1e-6), optional ``EarlyStopping`` on the training
loss, and the reported accuracy is that of the network at the end of training.
"""
from __future__ import annotations

import copy
import os
import time
from typing import Any, Callable, Dict, Optional

import torch
from torch import Tensor, nn

from ..utils.misc import sync

Batch = Dict[str, Tensor]


def _forward(model: nn.Module, batch: Batch) -> Tensor:
    if "lengths" in batch:
        return model(batch["x"], batch["lengths"])
    return model(batch["x"])


def _take(data: Batch, index: Tensor, device: torch.device) -> Batch:
    out = {}
    for key, value in data.items():
        idx = index.to(value.device)
        out[key] = value[idx].to(device, non_blocking=True)
    return out


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    data: Batch,
    batch_size: int = 512,
    device: Optional[torch.device] = None,
    transform: Optional[Callable[[Tensor], Tensor]] = None,
) -> Dict[str, float]:
    """Loss and accuracy of ``model`` on ``data`` (``{"x", "y"[, "lengths"]}``).

    ``transform`` is applied to the inputs of every batch (e.g. zeroing frames).
    """
    device = device or next(model.parameters()).device
    model.eval()
    n = len(data["y"])
    loss_sum, correct = 0.0, 0
    for start in range(0, n, batch_size):
        batch = _take(data, torch.arange(start, min(start + batch_size, n)), device)
        if transform is not None:
            batch["x"] = transform(batch["x"])
        logits = _forward(model, batch)
        loss_sum += nn.functional.cross_entropy(logits, batch["y"], reduction="sum").item()
        correct += (logits.argmax(dim=1) == batch["y"]).sum().item()
    return {"loss": loss_sum / n, "accuracy": correct / n}


def train_classifier(
    model: nn.Module,
    train: Batch,
    test: Optional[Batch],
    epochs: int,
    batch_size: int,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
    augment: Optional[Callable[[Tensor, Tensor], Any]] = None,
    lr_plateau: Optional[Dict[str, float]] = None,
    early_stopping_patience: Optional[int] = None,
    eval_every: int = 1,
    seed: int = 0,
    checkpoint_dir: Optional[str] = None,
    log: Optional[Callable[..., None]] = None,
    log_every: int = 1,
    eval_batch_size: int = 512,
) -> Dict[str, Any]:
    """Train a classifier and return its history and final metrics.

    Parameters
    ----------
    train, test:
        dictionaries of CPU or GPU tensors with keys ``"x"``, ``"y"`` (and ``"lengths"``).
    augment:
        callable ``(x, y) -> (x_aug, y_aug)`` applied to every training mini-batch.
    lr_plateau:
        ``{"factor": 0.8, "patience": 50, "min_lr": 1e-6}`` -> Keras-like ``ReduceLROnPlateau``
        monitoring the training loss.
    early_stopping_patience:
        stop when the training loss has not improved for this many epochs.
    """
    device = device or next(model.parameters()).device
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-7)
    scheduler = None
    if lr_plateau:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=lr_plateau.get("factor", 0.8), patience=int(lr_plateau.get("patience", 50)),
            threshold=1e-4, threshold_mode="abs", min_lr=lr_plateau.get("min_lr", 1e-6),
        )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    n = len(train["y"])
    history = []
    best_train_acc, best_state, best_epoch = -1.0, None, 0
    best_loss, stale = float("inf"), 0
    sync(device)
    start_time = time.perf_counter()
    epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=generator)
        loss_sum, correct, seen = 0.0, 0, 0
        for start in range(0, n, batch_size):
            batch = _take(train, perm[start : start + batch_size], device)
            if augment is not None:
                batch["x"], batch["y"] = augment(batch["x"], batch["y"])
            logits = _forward(model, batch)
            loss = nn.functional.cross_entropy(logits, batch["y"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            size = len(batch["y"])
            loss_sum += loss.item() * size
            correct += (logits.argmax(dim=1) == batch["y"]).sum().item()
            seen += size
        train_loss, train_acc = loss_sum / seen, correct / seen
        record = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "lr": optimizer.param_groups[0]["lr"]}
        if scheduler is not None:
            scheduler.step(train_loss)
        if train_acc > best_train_acc:  # Keras ModelCheckpoint(monitor='acc', save_best_only=True)
            best_train_acc, best_epoch = train_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
        last = epoch == epochs
        if train_loss < best_loss:
            best_loss, stale = train_loss, 0
        else:
            stale += 1
        stop = early_stopping_patience is not None and stale >= early_stopping_patience
        if test is not None and (last or stop or (eval_every and epoch % eval_every == 0)):
            metrics = evaluate_classifier(model, test, eval_batch_size, device)
            record.update(test_loss=metrics["loss"], test_acc=metrics["accuracy"])
        sync(device)
        record["time_s"] = time.perf_counter() - start_time
        history.append(record)
        if log is not None and (epoch % log_every == 0 or last or stop):
            extra = f"  test_acc {record['test_acc']:.4f}" if "test_acc" in record else ""
            log(
                f"    epoch {epoch:4d}/{epochs}  loss {train_loss:.4f}  acc {train_acc:.4f}{extra}"
                f"  lr {record['lr']:.2e}  [{record['time_s']:.0f}s]"
            )
        if stop:
            if log is not None:
                log(f"    early stopping at epoch {epoch} (training loss did not improve for {stale} epochs)")
            break
    sync(device)
    train_time = time.perf_counter() - start_time

    result: Dict[str, Any] = {
        "epochs_run": epoch,
        "train_time_s": train_time,
        "final_train_loss": history[-1]["train_loss"],
        "final_train_acc": history[-1]["train_acc"],
        "best_train_acc": best_train_acc,
        "best_train_acc_epoch": best_epoch,
        "history": history,
    }
    if test is not None:
        result["test_acc"] = history[-1]["test_acc"]  # headline number: network at the end of training
        result["test_loss"] = history[-1]["test_loss"]
        evaluated = [h["test_acc"] for h in history if "test_acc" in h]
        result["max_test_acc_over_epochs"] = max(evaluated)  # for information only (not model selection)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, "model_final.pt"))
        if best_state is not None:
            torch.save(best_state, os.path.join(checkpoint_dir, "model_best_train_acc.pt"))
    if test is not None and best_state is not None:
        final_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        result["test_acc_best_train_acc_ckpt"] = evaluate_classifier(model, test, eval_batch_size, device)["accuracy"]
        model.load_state_dict(final_state)
    return result

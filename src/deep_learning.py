"""PyTorch well classifiers: custom CNN and MobileNetV2 transfer learning.

PyTorch is kept because the Milestone 2 notebook already used it. Each network answers
"is this well clumped?"; the ABO/Rh rule then gives one of the eight groups.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from .config import DL_FILES as FILES  # noqa: F401
from .config import SEED

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class WellCNN(nn.Module):
    """Four conv blocks and global average pooling (about 0.1 M parameters)."""

    def __init__(self):
        super().__init__()
        layers, c = [], 3
        for o in (16, 32, 64, 128):
            layers += [nn.Conv2d(c, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
            c = o
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


class WellMobileNet(nn.Module):
    """ImageNet MobileNetV2; only the last blocks and a new head are trained."""

    def __init__(self, pretrained: bool = True, trainable_from: int = 14):
        super().__init__()
        from torchvision import models
        net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
        self.features = net.features
        self.trainable_from = trainable_from
        for p in self.features[:trainable_from].parameters():
            p.requires_grad = False
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(1280, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.features[:self.trainable_from].eval()  # frozen batch-norm statistics stay fixed
        return self

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


BUILDERS = {"Custom CNN": WellCNN, "MobileNetV2": WellMobileNet}
# One epoch is the full set of 8,000 balanced slides (24,000 wells).
DEFAULTS = {"Custom CNN": dict(epochs=6, lr=2e-3), "MobileNetV2": dict(epochs=6, lr=5e-4)}
LABEL_SMOOTHING = 0.05  # targets 0.025 / 0.975: keeps the networks from being certain about everything


def to_tensor(crops: np.ndarray) -> torch.Tensor:
    x = (crops.astype(np.float32) / 255 - MEAN) / STD
    # Channels-last memory layout is about a third faster on a CPU.
    return torch.from_numpy(x.transpose(0, 3, 1, 2)).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict_crops(model: nn.Module, crops: np.ndarray, batch: int = 96, flips: bool = True) -> np.ndarray:
    """(n, 3, H, W, 3) crops -> (n, 3) clumping probabilities.

    With `flips`, each well is read in four mirrored versions and the results are averaged. A
    drop has no up or down, so a reading that depends on orientation is a borderline one and
    ends up with a lower confidence.
    """
    model.eval()
    flat = crops.reshape(-1, *crops.shape[2:])
    out = []
    for i in range(0, len(flat), batch):
        x = to_tensor(flat[i:i + batch]).to(DEVICE)
        views = [x, x.flip(3), x.flip(2), x.flip(2, 3)] if flips else [x]
        out.append(torch.stack([torch.sigmoid(model(v)) for v in views]).mean(0).cpu())
    return torch.cat(out).numpy().reshape(-1, 3)


@torch.no_grad()
def _frozen_features(model: WellMobileNet, flat: np.ndarray, batch: int = 128) -> torch.Tensor:
    """Output of the frozen blocks. It never changes, so it is computed once and not every epoch."""
    model.eval()
    frozen = model.features[:model.trainable_from]
    return torch.cat([frozen(to_tensor(flat[i:i + batch]).to(DEVICE)).half().cpu() for i in range(0, len(flat), batch)])


def train_model(name, x, y, x_val, y_val, epochs=None, lr=None, patience=2, seed=SEED, log=print):
    """Train on the balanced slides: label smoothing, AdamW, LR schedule, early stopping.

    `x` already holds the balanced and augmented training set (every reagent x state type has
    the same size), so no resampling, class weight or further augmentation is needed.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    epochs, lr = epochs or DEFAULTS[name]["epochs"], lr or DEFAULTS[name]["lr"]
    model = BUILDERS[name]().to(DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=0)

    flat, target = x.reshape(-1, *x.shape[2:]), y.reshape(-1).astype(np.float32)
    cached = _frozen_features(model, flat) if name == "MobileNetV2" else None
    val_target = torch.from_numpy(y_val.reshape(-1).astype(np.float32))
    loss_fn = nn.BCEWithLogitsLoss()

    def forward(b):
        if cached is None:
            return model(to_tensor(flat[b]).to(DEVICE))
        z = cached[torch.from_numpy(b)].float().to(DEVICE, memory_format=torch.channels_last)
        return model.head(model.features[model.trainable_from:](z)).squeeze(1)

    hist, best, best_state, wait, bs = [], float("inf"), None, 0, 64
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(flat))[:len(flat) // bs * bs]
        tot = correct = 0.0
        for i in range(0, len(order), bs):
            b = np.sort(order[i:i + bs])
            yb = torch.from_numpy(target[b]).to(DEVICE)
            opt.zero_grad()
            logits = forward(b)
            loss = loss_fn(logits, yb * (1 - LABEL_SMOOTHING) + LABEL_SMOOTHING / 2)
            loss.backward()
            opt.step()
            tot += nn.functional.binary_cross_entropy_with_logits(logits.detach(), yb).item() * len(b)
            correct += ((logits > 0) == (yb > 0.5)).sum().item()
        pv = torch.from_numpy(predict_crops(model, x_val).reshape(-1)).clamp(1e-6, 1 - 1e-6)
        vl = nn.functional.binary_cross_entropy(pv, val_target).item()
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(order), train_acc=correct / len(order), val_loss=vl,
                         val_acc=((pv > 0.5) == (val_target > 0.5)).float().mean().item(),
                         lr=opt.param_groups[0]["lr"]))
        sched.step(vl)
        log(f"{name} epoch {ep + 1}: " + " ".join(f"{k}={v:.4f}" for k, v in hist[-1].items() if k != "epoch")
            + f" ({time.time() - t0:.0f}s)")
        if vl < best - 1e-4:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0  # checkpoint
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), hist


def save_model(model, path):
    torch.save(model.state_dict(), path)


def load_model(name, path):
    model = WellMobileNet(pretrained=False) if name == "MobileNetV2" else BUILDERS[name]()
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()

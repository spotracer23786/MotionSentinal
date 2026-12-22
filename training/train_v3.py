"""Train versioned RoadwiseGRU_v3 on disjoint SUMO highway + AV2 training splits (P6.4).

Strictly avoids P5/P6 live test scenarios (seeds 42..48) and AV2 val/test splits
during training. Preserves checkpoints/roadwise_lstm_v2.pth untouched.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.model_v3 import RoadwiseGRU_v3

HW_DATA_PATH = PROJECT_ROOT / "datasets" / "processed" / "roadwise_highway_v3.npz"
AV2_DATA_PATH = PROJECT_ROOT / "datasets" / "processed" / "roadwise_dataset_v2.npz"
CHECKPOINT_V3_PATH = PROJECT_ROOT / "checkpoints" / "roadwise_v3_highway.pth"
META_V3_PATH = PROJECT_ROOT / "checkpoints" / "roadwise_v3_meta.json"


def _set_seed(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_v3(
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = 2026,
) -> dict:
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hw = np.load(HW_DATA_PATH)
    av2 = np.load(AV2_DATA_PATH)

    hw_tr, hw_va = hw["train_indices"], hw["val_indices"]
    av_tr, av_va = av2["train_indices"], av2["val_indices"]

    x_train = np.concatenate([hw["inputs"][hw_tr], av2["inputs"][av_tr]], axis=0).astype(np.float32)
    y_train = np.concatenate([hw["targets"][hw_tr], av2["targets"][av_tr]], axis=0).astype(np.float32)
    x_val = np.concatenate([hw["inputs"][hw_va], av2["inputs"][av_va]], axis=0).astype(np.float32)
    y_val = np.concatenate([hw["targets"][hw_va], av2["targets"][av_va]], axis=0).astype(np.float32)

    input_mean = x_train.mean(axis=(0, 1))
    input_std = np.maximum(x_train.std(axis=(0, 1)), 1e-3)

    x_tr_norm = (x_train - input_mean) / input_std
    x_va_norm = (x_val - input_mean) / input_std

    tr_ds = TensorDataset(
        torch.from_numpy(x_tr_norm),
        torch.from_numpy(x_train[:, -1, 2:4].copy()),
        torch.from_numpy(y_train),
    )
    va_ds = TensorDataset(
        torch.from_numpy(x_va_norm),
        torch.from_numpy(x_val[:, -1, 2:4].copy()),
        torch.from_numpy(y_val),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    model = RoadwiseGRU_v3().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    smooth_l1 = nn.SmoothL1Loss(beta=0.5, reduction="mean")

    best_val_ade = float("inf")
    best_state = None
    best_epoch = 0

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx_n, bv, by in tr_loader:
            bx_n, bv, by = bx_n.to(device), bv.to(device), by.to(device)
            optimizer.zero_grad()
            mu, log_var = model(bx_n, bv)
            inv_var = torch.exp(-log_var)
            nll = 0.5 * (log_var + ((by - mu) ** 2) * inv_var).mean()
            reg = smooth_l1(mu, by)
            loss = 0.35 * nll + 0.65 * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item()) * len(bx_n)
        scheduler.step()

        model.eval()
        val_errs = []
        with torch.no_grad():
            for bx_n, bv, by in va_loader:
                bx_n, bv, by = bx_n.to(device), bv.to(device), by.to(device)
                mu, _ = model(bx_n, bv)
                val_errs.append(torch.norm(mu - by, dim=-1).cpu().numpy())
        val_ade = float(np.concatenate(val_errs, axis=0).mean())
        if val_ade < best_val_ade:
            best_val_ade = val_ade
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Post-hoc conformal variance scaling fitted STRICTLY on validation split (never test!)
    val_z2 = []
    with torch.no_grad():
        for bx_n, bv, by in va_loader:
            bx_n, bv, by = bx_n.to(device), bv.to(device), by.to(device)
            mu, log_var = model(bx_n, bv)
            sig = torch.exp(0.5 * log_var).clamp(min=1e-3)
            z2 = (((by - mu) / sig) ** 2).sum(dim=-1).cpu().numpy()
            val_z2.append(z2)
    val_z2_flat = np.concatenate(val_z2, axis=0).reshape(-1)
    q90_emp = float(np.quantile(val_z2_flat, 0.90))
    q90_nom = -2.0 * math.log(1.0 - 0.90)  # chi2(df=2) 90% quantile = 4.60517
    sigma_scale = float(max(0.5, min(3.0, math.sqrt(q90_emp / q90_nom))))

    ckpt = {
        "model_state_dict": best_state or model.state_dict(),
        "input_mean": torch.from_numpy(input_mean),
        "input_std": torch.from_numpy(input_std),
        "sigma_scale": sigma_scale,
        "architecture": "RoadwiseGRU_v3",
        "hidden_size": 128,
        "num_layers": 2,
        "horizon": 30,
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "best_epoch": int(best_epoch),
        "best_val_ade_m": round(best_val_ade, 4),
        "seed": int(seed),
    }
    CHECKPOINT_V3_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, CHECKPOINT_V3_PATH)

    summary = {
        "checkpoint": str(CHECKPOINT_V3_PATH),
        "device": str(device),
        "train_wall_seconds": round(time.time() - t0, 2),
        "train_samples": {"highway": int(len(hw_tr)), "argoverse2": int(len(av_tr)), "total": int(len(x_train))},
        "val_samples": {"highway": int(len(hw_va)), "argoverse2": int(len(av_va)), "total": int(len(x_val))},
        "best_epoch": int(best_epoch),
        "best_val_ade_m": round(best_val_ade, 4),
        "val_fitted_sigma_scale": round(sigma_scale, 4),
        "seed": int(seed),
    }
    META_V3_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    train_v3()

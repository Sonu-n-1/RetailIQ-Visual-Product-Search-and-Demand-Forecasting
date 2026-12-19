"""Optional PyTorch step: train a small projection head on frozen CLIP embeddings.

Products sharing (category, color) are positives (supervised InfoNCE). Needs `pip install torch`.
Not required for the base pipeline; compare Recall@K before/after in MLflow.
"""

from __future__ import annotations

import numpy as np


def train_projection_head(
    emb: np.ndarray,
    labels: np.ndarray,
    out_dim: int = 256,
    epochs: int = 40,
    lr: float = 1e-3,
    temperature: float = 0.07,
    batch: int = 256,
    seed: int = 0,
):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    x = torch.tensor(emb, dtype=torch.float32)
    y = torch.tensor(labels)
    head = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 512), torch.nn.ReLU(), torch.nn.Linear(512, out_dim)
    )
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    for _ep in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), batch):
            idx = perm[i : i + batch]
            if len(idx) < 4:
                continue
            z = F.normalize(head(x[idx]), dim=1)
            sim = z @ z.T / temperature
            eye = torch.eye(len(idx), dtype=torch.bool)
            sim = sim.masked_fill(eye, -1e9)
            pos = (y[idx][:, None] == y[idx][None, :]) & ~eye
            log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
            denom = pos.sum(1).clamp(min=1)
            loss = -((log_prob * pos).sum(1) / denom)[pos.any(1)].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    def project(arr: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return F.normalize(head(torch.tensor(arr, dtype=torch.float32)), dim=1).numpy()

    return head, project

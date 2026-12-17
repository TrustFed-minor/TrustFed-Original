"""Local checkpoint scoring and integrated gradient attribution. Sends no requests."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from trustfed.config import MODEL_CONFIG
from trustfed.data.partitioner import TransactionTransform
from trustfed.models.fraud_net import build_model


def explain(checkpoint, row, steps=128):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = payload["metadata"]
    columns = meta["features"]
    cfg = replace(
        MODEL_CONFIG,
        input_dim=len(columns),
        hidden_dims=[] if meta["strategy"] == "prototype" else [32, 16],
    )
    model = build_model(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    values = np.array([[row[name] for name in columns]], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Features must be finite")
    x = torch.tensor(TransactionTransform(columns).transform(values))
    # Midpoint integration from zero in transformed feature space.
    path = ((torch.arange(steps) + 0.5)[:, None] / steps * x).requires_grad_()
    (grad,) = torch.autograd.grad(model(path).sum(), path)
    contributions = x[0] * grad.mean(0)
    ranking = contributions.abs().argsort(descending=True)
    with torch.no_grad():
        score = model(x).sigmoid().item()
    return dict(
        score=score,
        threshold=meta["threshold"],
        flag=score >= meta["threshold"],
        logit_contributions={columns[i]: contributions[i].item() for i in ranking.tolist()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("transactions", type=Path)
    parser.add_argument("--row", type=int, default=0)
    args = parser.parse_args()
    df = (
        pd.read_csv(args.transactions, nrows=args.row + 1)
        if args.transactions.suffix == ".csv"
        else pd.read_parquet(args.transactions)
    )
    print(json.dumps(explain(args.checkpoint, df.iloc[args.row]), indent=2))

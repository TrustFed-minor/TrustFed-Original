"""Gaussian DP-SGD accounting for Poisson sampled records."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from functools import lru_cache

import torch
from opacus.accountants import RDPAccountant

from trustfed.config import DP_CONFIG


class BudgetExceeded(RuntimeError):
    pass


@lru_cache(maxsize=2048)
def epsilon(history, delta):
    if not history:
        return 0.0
    accountant = RDPAccountant()
    accountant.history = list(history)
    return float(accountant.get_epsilon(delta=delta))


class DPEngine:
    """Reserve the entire round before training, including failed uploads.

    Live clients store compressed Opacus (sigma, q, steps) history by shard.
    In-memory mode is for isolated benchmark runs and unit tests.
    """

    def __init__(self, cfg=None, *, ledger=None, shard=0):
        self.cfg = cfg or DP_CONFIG
        self.ledger = ledger
        self.shard = shard
        self.history = ()
        self.total = 0.0
        if self.cfg.mechanism != "gaussian":
            raise ValueError("Only Gaussian DP-SGD is supported")
        for value in (self.cfg.noise_multiplier, self.cfg.max_grad_norm, self.cfg.max_epsilon):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Invalid DP parameter")
        if not 0 < self.cfg.delta < 1:
            raise ValueError("Invalid delta")

    def _project(self, history, batches, epochs, rate):
        if batches < 1 or epochs < 1:
            raise ValueError("Expected positive batch and epoch counts")
        sigma, q, steps = self.cfg.noise_multiplier, rate, batches * epochs
        if history and history[-1][:2] == (sigma, q):
            steps += history[-1][2]
            history = history[:-1]
        updated = history + ((sigma, q, steps),)
        total = epsilon(updated, self.cfg.delta)
        if not math.isfinite(total) or total > self.cfg.max_epsilon:
            raise BudgetExceeded(f"Projected ε={total:.4f} exceeds cap {self.cfg.max_epsilon}")
        return updated, total

    def reserve(self, batches, epochs, rate=None):
        if batches < 1:
            raise ValueError("Expected at least one batch")
        rate = 1 / batches if rate is None else rate
        if not 0 < rate <= 1:
            raise ValueError("Invalid sampling probability")
        if self.ledger is None:
            self.history, self.total = self._project(self.history, batches, epochs, rate)
            return self.total
        with closing(sqlite3.connect(self.ledger, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS budget (shard INTEGER PRIMARY KEY, history TEXT)")
            row = db.execute("SELECT history FROM budget WHERE shard=?", (self.shard,)).fetchone()
            history = tuple(map(tuple, json.loads(row[0]))) if row else ()
            updated, total = self._project(history, batches, epochs, rate)
            db.execute("INSERT OR REPLACE INTO budget VALUES (?, ?)", (self.shard, json.dumps(updated)))
        self.history, self.total = updated, total
        return total


def compute_parameter_delta(
    global_params: dict[str, torch.Tensor],
    local_params: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """
    Compute the difference (delta) between local and global parameters.

    """
    return {name: (local_params[name] - global_params[name]).detach().cpu() for name in global_params}


def apply_parameter_delta(
    global_params: dict[str, torch.Tensor],
    delta: dict[str, torch.Tensor],
    weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """
    Apply a weighted parameter delta to global parameters.

    Returns updated params (does NOT modify inputs in-place).
    """
    return {
        name: global_params[name] + weight * delta[name].to(global_params[name].device)
        for name in global_params
    }

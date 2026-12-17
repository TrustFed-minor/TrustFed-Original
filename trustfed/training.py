"""Shared CPU training loop for the simulation and live bank processes."""

import math

import torch
from opacus import GradSampleModule
from opacus.data_loader import DPDataLoader
from opacus.optimizers import DPOptimizer
from torch import nn

from trustfed.config import FL_CONFIG


def train_local(model, loader, epochs, engine=None, mu=0.0):
    if not math.isfinite(mu) or mu < 0 or epochs < 1:
        raise ValueError("Invalid FedProx coefficient or epoch count")
    model.train()
    anchor = [p.detach().clone() for p in model.parameters()] if mu else []
    optimizer = torch.optim.Adam(model.parameters(), lr=FL_CONFIG.learning_rate)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(FL_CONFIG.positive_weight)))
    if engine:
        loader = DPDataLoader.from_data_loader(loader)
        engine.reserve(len(loader), epochs, loader.sample_rate)
        optimizer = DPOptimizer(
            optimizer=optimizer,
            noise_multiplier=engine.cfg.noise_multiplier,
            max_grad_norm=engine.cfg.max_grad_norm,
            expected_batch_size=int(len(loader.dataset) * loader.sample_rate),
        )
        model = GradSampleModule(model)
        model.forbid_grad_accumulation()

    def add_proximal_gradient():
        # FedProx uses public round weights and the already privatized iterate.
        for param, ref in zip(model.parameters(), anchor):
            param.grad.add_(param.detach() - ref, alpha=mu)

    if engine and mu:
        optimizer.attach_step_hook(lambda _: add_proximal_gradient())

    try:
        for _ in range(epochs):
            for x, y in loader:
                optimizer.zero_grad()
                logits = model(x)
                # Empty Poisson batches still take a noise-only optimizer step.
                loss = criterion(logits, y) if len(y) else logits.sum()
                loss.backward()
                if mu and not engine:
                    add_proximal_gradient()
                optimizer.step()
    finally:
        if engine:
            model.to_standard_module()

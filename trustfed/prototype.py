"""One-round Gaussian mechanism for a linear fraud prototype."""

import torch
from torch.nn.functional import normalize


@torch.no_grad()
def fit_prototype(model, dataset, engine, generator=None):
    """Release a noised sum of unit fraud vectors with add/remove sensitivity 1.

    Divide by public shard size here so FedAvg recovers the sum over all
    shards divided by public total size. Scores are for ranking only.
    """
    if len(model.network) != 1:
        raise ValueError("Prototype requires a linear model")
    engine.reserve(1, 1)
    x, y = dataset[:]
    direction = (normalize(x, dim=1) * y[:, None]).sum(dim=0)
    noise = torch.randn(direction.shape, generator=generator) * engine.cfg.noise_multiplier
    model.network[0].weight.copy_((direction + noise) * (10 / len(y)))
    model.network[0].bias.zero_()

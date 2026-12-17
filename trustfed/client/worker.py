"""Unprivileged bank process. Only the private stdin/stdout pipe crosses its sandbox."""

import math
import os
import random
import socket
import struct
import sys


def private_sum(rows):
    direction = [0.0] * 30
    for row in rows:
        if row[-1]:
            norm = math.hypot(*row[:-1])
            if norm:
                for i, value in enumerate(row[:-1]):
                    direction[i] += value / norm
    return direction


def refine(weights, direction, n, step, sigma, rng):
    # Each bank blends a fresh noisy estimate into the previous global mean.
    # FedAvg weighting cancels the public shard-size denominator.
    result = []
    for old, value in zip(weights, direction):
        estimate = (value + rng.gauss(0, sigma)) * 10 / n
        result.append(old + (estimate - old) / step)
    return result + [0.0]


def neural_update(data, n, sigma, config):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from trustfed.models.fraud_net import build_model
    from trustfed.privacy.dp_engine import DPEngine
    from trustfed.training import train_local

    matrix = torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(n, 31)
    loader = DataLoader(TensorDataset(matrix[:, :-1], matrix[:, -1]), batch_size=config["batch"])
    model = build_model()
    engine = DPEngine()
    engine.cfg.noise_multiplier = sigma

    def train(weights):
        torch.nn.utils.vector_to_parameters(torch.tensor(weights), model.parameters())
        train_local(model, loader, 1, engine, config["mu"])
        return torch.nn.utils.parameters_to_vector(model.parameters()).detach().tolist()

    return train


def main():
    import json

    if (
        os.getuid() == 0
        or set(name for _, name in socket.if_nameindex()) != {"lo"}
        or os.path.exists("/var/run/docker.sock")
        or "FL_API_SECRET" in os.environ
    ):
        raise RuntimeError("Unsafe bank runtime")
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    config = json.loads(source.readline())
    n, sigma = config["n"], config["sigma"]
    data = source.read(n * 31 * 4)
    if len(data) != n * 31 * 4:
        raise EOFError("Incomplete training data")
    if config["neural"]:
        train = neural_update(data, n, sigma, config)
    else:
        direction = private_sum(struct.iter_unpack("<31f", data))
        rng = random.SystemRandom()
    del data
    packet = struct.Struct(f"<{config['size']}f")
    sink.write(b"READY")
    sink.flush()
    for step in range(1, config["rounds"] + 1):
        weights = packet.unpack(source.read(packet.size))
        updated = train(weights) if config["neural"] else refine(weights, direction, n, step, sigma, rng)
        sink.write(packet.pack(*updated))
        sink.flush()


if __name__ == "__main__":
    main()

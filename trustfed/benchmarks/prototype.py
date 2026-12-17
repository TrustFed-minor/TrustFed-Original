"""Five seeded simulation runs on the same split. Never use public seeds for private releases."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

import torch

from trustfed.config import DP_CONFIG, MODEL_CONFIG
from trustfed.data.partitioner import FederatedDataPartitioner
from trustfed.evaluation import evaluate
from trustfed.models.fraud_net import build_model
from trustfed.privacy.dp_engine import DPEngine
from trustfed.prototype import fit_prototype
from trustfed.server.aggregator import FedAvgAggregator


def benchmark(data, seeds):
    cfg = replace(MODEL_CONFIG, hidden_dims=[])
    shards = [data.get_client_datasets(i)[0] for i in range(data.num_clients)]
    test = data.get_global_test_dataset()
    runs = []
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed)
        agg = FedAvgAggregator(model=build_model(cfg))
        updates = []
        budgets = {}
        for i, shard in enumerate(shards):
            model = build_model(cfg)
            engine = DPEngine()
            fit_prototype(model, shard, engine, generator)
            budgets[i] = engine.total
            updates.append(dict(client_id=str(i), n_samples=len(shard), state_dict=model.state_dict()))
        agg.aggregate(updates)
        validation = evaluate(agg.global_model, data.validation)
        metrics = evaluate(agg.global_model, test, validation["threshold"])
        runs.append(dict(seed=seed, epsilon_by_bank=budgets, validation=validation, test=metrics))
    summary = {}
    for key in ("precision", "recall", "f1", "average_precision", "auc_roc", "mcc", "fpr"):
        values = [r["test"][key] for r in runs]
        if None not in values:
            summary[key] = dict(mean=mean(values), sd=stdev(values))
    return dict(
        dataset=Path(data.cfg.dataset_path).name,
        data_seed=data.cfg.seed,
        test_size=len(test),
        delta=DP_CONFIG.delta,
        sigma=DP_CONFIG.noise_multiplier,
        runs=runs,
        summary=summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/benchmarks/prototype.json"))
    args = parser.parse_args()
    results = benchmark(FederatedDataPartitioner(), range(42, 47))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(results["summary"])

from dataclasses import replace

import pytest
import torch
from torch.utils.data import TensorDataset

from trustfed.config import MODEL_CONFIG, DataConfig
from trustfed.data.partitioner import (
    FederatedDataPartitioner,
    generate_synthetic_transactions,
)
from trustfed.evaluation import evaluate
from trustfed.explain import explain
from trustfed.models.fraud_net import build_model
from trustfed.privacy.dp_engine import DPEngine
from trustfed.prototype import fit_prototype


def test_csv_chronology(tmp_path):
    df = generate_synthetic_transactions(500, 0.02, 17, 30)
    df["Time"] = range(500)
    df = df.drop(columns=["V29"])
    path = tmp_path / "transactions.csv"
    df.sample(frac=1, random_state=11).to_csv(path, index=False)
    data = FederatedDataPartitioner(DataConfig(dataset_path=str(path)))
    assert data._train_df.Time.max() < data._test_df.Time.min()
    for i in range(3):
        train, val = data.get_client_datasets(i)
        assert train.X[:, -1].max() < val.X[:, -1].min()
    df.loc[0, "Class"] = -1
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="binary"):
        FederatedDataPartitioner(DataConfig(dataset_path=str(path)))


def test_threshold_frozen_on_test():
    model = torch.nn.Flatten(start_dim=0)
    data = TensorDataset(
        torch.tensor([[-2.0], [-1.0], [0.0], [1.0]]), torch.tensor([0.0, 1.0, 1.0, 1.0])
    )
    val = evaluate(model, data)
    assert val["threshold"] < 0.5 and val["f1"] == 1
    test = TensorDataset(data.tensors[0], torch.zeros(4))
    result = evaluate(model, test, val["threshold"])
    assert result["fp"] == 3 and result["auc_roc"] is None


def test_prototype_noise_and_explanation(tmp_path):
    model = build_model(replace(MODEL_CONFIG, hidden_dims=[], input_dim=2))
    ds = TensorDataset(torch.tensor([[3.0, 4.0], [1.0, 2.0]]), torch.tensor([1.0, 0.0]))
    engine = DPEngine()
    fit_prototype(model, ds, engine, torch.Generator().manual_seed(7))
    noise = torch.randn(2, generator=torch.Generator().manual_seed(7)) * engine.cfg.noise_multiplier
    w = (torch.tensor([0.6, 0.8]) + noise) * 5
    torch.testing.assert_close(model.network[0].weight[0], w)
    assert engine.history == ((engine.cfg.noise_multiplier, 1.0, 1),)
    meta = dict(threshold=0.5, strategy="prototype", features=["a", "b"])
    path = tmp_path / "linear.pt"
    torch.save(dict(state_dict=model.state_dict(), metadata=meta), path)
    info = explain(path, {"a": 2, "b": -1})
    assert sum(info["logit_contributions"].values()) == pytest.approx((2 * w[0] - w[1]).item())


def test_empty_poisson_batch(monkeypatch):
    from torch.utils.data import DataLoader

    from trustfed.training import DPDataLoader, train_local

    class EmptyBatch:
        sample_rate = 0.5
        dataset = range(4)

        def __len__(self):
            return 1

        def __iter__(self):
            yield torch.empty((0, 30)), torch.empty(0)

    monkeypatch.setattr(DPDataLoader, "from_data_loader", lambda _: EmptyBatch())
    engine = DPEngine()
    model = build_model()
    train_local(model, DataLoader(range(4)), 1, engine)
    assert engine.total > 0 and all(torch.isfinite(p).all() for p in model.parameters())

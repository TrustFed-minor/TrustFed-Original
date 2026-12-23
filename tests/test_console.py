import os
import time

import pytest
import torch
from fastapi.testclient import TestClient

from dashboard import console
from dashboard.control import BANKS, RoundControl


def test_operator_auth():
    with TestClient(console.app, base_url="http://localhost") as client:
        assert client.get("/state").status_code == 401
        assert client.post("/command/stop").status_code == 401
        headers = {"Authorization": "Bearer " + console.key}
        assert client.get("/state", headers=headers).json()["phase"] == "Ready"
        assert client.post("/command/block?bank=unknown", headers=headers).status_code == 409


@pytest.mark.parametrize("invalid", ["inverted", "nonfinite", "large", "zero"])
def test_screen_before_upload(tmp_path, invalid):
    x = torch.zeros(10, 30)
    x[:, 0] = torch.arange(-5, 5)
    data = torch.utils.data.TensorDataset(x, (x[:, 0] >= 0).float())

    class Bank:
        def __init__(self, name):
            self.bank = name
            self.model = torch.nn.Sequential(torch.nn.Linear(30, 1), torch.nn.Flatten(0))

        def update(self, state):
            with torch.no_grad():
                self.model[0].bias.zero_()
                self.model[0].weight.zero_()
                self.model[0].weight[0, 0] = 1 if self.bank != BANKS[2] else {
                    "inverted": -1, "nonfinite": float("nan"), "large": 80, "zero": 0
                }[invalid]
            return {"client_id": self.bank}

    control = RoundControl(tmp_path, data)
    assert control.ready(1)
    output = control.collect([Bank(b) for b in BANKS], {}, 1)
    assert list(output) == list(BANKS[:2])
    assert (tmp_path / BANKS[2]).read_text() == "Automatic block"
    assert control.ready(2)
    assert control.selected == list(BANKS[:2])
    (tmp_path / "stop").touch()
    assert not control.ready(3)


@pytest.mark.skipif(os.getenv("TRUSTFED_CONSOLE_TEST") != "1", reason="Real ULB download")
def test_operator_run():
    headers = {"Authorization": "Bearer " + console.key}
    with TestClient(console.app, base_url="http://localhost", headers=headers) as client:
        assert client.post("/command/start?rounds=3").is_success
        assert client.post("/command/block?bank=bank_C").is_success
        assert client.post("/command/pause").is_success
        deadline = time.monotonic() + 360
        while client.get("/state").json()["phase"] != "Paused":
            assert console.job.poll() is None and time.monotonic() < deadline
            time.sleep(.3)
        assert client.post("/command/resume").is_success
        assert console.job.wait(timeout=180) == 0
        data = client.get("/state").json()
        assert data["phase"] == "Completed"
        assert [r["clients"] for r in data["rounds"]] == [2, 2, 2]
        assert len(client.get("/report/json").json()["client_updates"]) == 6
        assert len(client.get("/source").json()) == 11

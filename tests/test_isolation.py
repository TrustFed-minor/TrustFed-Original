"""Check the actual runtime, including filesystem and loopback separation."""

import json
import math
import os
import subprocess
import struct
from contextlib import ExitStack

import pytest
import torch
from torch.utils.data import TensorDataset

from trustfed.client.node import BankRelay
from trustfed.client.sandbox import PrototypeBank
from trustfed.client.worker import private_sum, refine
from trustfed.config import FL_CONFIG, MODEL_CONFIG
from trustfed.privacy.dp_engine import epsilon


def test_round_composition():
    assert epsilon(((2.0 * math.sqrt(20), 1.0, 20),), 1e-5) == pytest.approx(
        epsilon(((2.0, 1.0, 1),), 1e-5)
    )


def test_wasm_bank_memory_and_rounds():
    rows = torch.zeros(513, 31)
    rows[-1, :2] = torch.tensor([3., 4.])
    rows[-1, -1] = 1
    with ExitStack() as stack:
        first = PrototypeBank(rows.numpy(), 0.)
        stack.callback(first.close)
        second = PrototypeBank(torch.zeros_like(rows).numpy(), 0.)
        stack.callback(second.close)
        packet = struct.Struct("<31f")
        initial = packet.pack(*([1.] * 31))
        assert packet.unpack(first.update(initial))[:2] == pytest.approx([6/513, 8/513])
        assert packet.unpack(second.update(initial)) == (0.,) * 31
        assert packet.unpack(first.update(initial))[0] == pytest.approx((1 + 6/513) / 2)


def test_iterative_prototype():
    class NoNoise:
        def gauss(self, mean, sigma):
            return mean

    v = private_sum([[3.0, 4.0] + [0.0] * 28 + [1.0], [10.0] * 30 + [0.0]])
    assert v[:2] == pytest.approx([0.6, 0.8])
    assert refine([1.0] * 31, v, 2, 2, 3.0, NoNoise())[:2] == pytest.approx([2.0, 2.5])


@pytest.mark.skipif(os.getenv("TRUSTFED_DOCKER_TEST") != "1", reason="Requires Docker Linux containers")
def test_three_live_sandboxes(tmp_path, monkeypatch):
    monkeypatch.setattr(FL_CONFIG, "strategy", "prototype")
    monkeypatch.setattr(MODEL_CONFIG, "hidden_dims", [])
    monkeypatch.setenv("FL_API_SECRET", "host-only")
    marker = tmp_path / "host-only"
    marker.write_text("private")
    with ExitStack() as stack:
        banks = []
        for i in range(3):
            ds = TensorDataset(torch.eye(30)[i : i + 1], torch.ones(1))
            b = BankRelay(i, ds, 2, tmp_path / f"{i}.sqlite")
            stack.callback(b.close)
            b.start(ds)
            banks.append(b)

        def execute(bank, script, *args):
            subprocess.run(
                ["docker", "exec", bank.name, "python", "-c", script, *args], check=True, timeout=20
            )

        for b in banks:
            spec = json.loads(subprocess.check_output(["docker", "inspect", b.name]))[0]
            assert spec["HostConfig"]["NetworkMode"] == "none"
            assert spec["HostConfig"]["ReadonlyRootfs"]
            assert not spec["HostConfig"]["Privileged"]
            assert not any(m["Type"] in ("bind", "volume") for m in spec["Mounts"])
            execute(b, "import pathlib,sys; pathlib.Path('/tmp/'+sys.argv[1]).touch()", b.bank)
        execute(
            banks[0],
            """import subprocess, socket
sock = socket.socket()
sock.bind(('127.0.0.1', 18999))
sock.listen()
subprocess.Popen(['sleep','60'], pass_fds=(sock.fileno(),), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
""",
        )
        for b in banks:
            execute(
                b,
                """import os, socket, sys
assert not os.path.exists(sys.argv[2])
assert 'FL_API_SECRET' not in os.environ
assert not os.path.exists('/var/run/docker.sock')
assert {n for _,n in socket.if_nameindex()} == {'lo'}
assert set(os.listdir('/tmp')) == {sys.argv[1]}
assert (socket.socket().connect_ex(('127.0.0.1',18999)) == 0) == (sys.argv[1] == 'bank_A')
""",
                b.bank,
                str(marker),
            )
        for _ in range(2):
            for b in banks:
                assert b.update(b.model.state_dict())["client_id"] == b.bank

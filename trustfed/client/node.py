"""Trusted relay for isolated Docker and WebAssembly bank workers."""

import base64
import io
import json
import math
import os
import secrets
import struct
import subprocess
import time
import sys
from dataclasses import replace
from pathlib import Path

import requests
import torch

from trustfed.config import DP_CONFIG, FL_CONFIG, SERVER_CONFIG
from trustfed.models.fraud_net import build_model
from trustfed.privacy.dp_engine import DPEngine


def docker_command(name, neural=False):
    common = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--user",
        "65534:65534",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--ipc",
        "none",
        "--pids-limit",
        "64",
        "--memory",
        "2g" if neural else "256m",
        "--log-driver",
        "none",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
    ]
    if neural:
        return common + [
            "-e",
            f"FL_POS_WEIGHT={FL_CONFIG.positive_weight}",
            "-e",
            f"FL_LR={FL_CONFIG.learning_rate}",
            "-e",
            f"DP_MAX_GRAD_NORM={DP_CONFIG.max_grad_norm}",
            "-e",
            f"DP_MAX_EPSILON={DP_CONFIG.max_epsilon}",
            "-e",
            f"DP_DELTA={DP_CONFIG.delta}",
            "trustfed-neural:local",
            "python",
            "-m",
            "trustfed.client.worker",
        ]
    code = Path(__file__).with_name("worker.py").read_text(encoding="utf-8")
    return common + ["python:3.12-slim", "python", "-I", "-u", "-c", code]


class BankRelay:
    def __init__(self, index, dataset, rounds, ledger):
        self.name = f"trustfed-{index}-{secrets.token_hex(6)}"
        self.bank = f"bank_{'ABC'[index]}"
        self.n = len(dataset)
        self.neural = FL_CONFIG.strategy == "sgd"
        self.model = build_model()
        self.packet = struct.Struct(f"<{sum(p.numel() for p in self.model.parameters())}f")
        self.rounds = rounds
        self.batches = math.ceil(self.n / FL_CONFIG.batch_size) if self.neural else 1
        # Scale the per-release noise to keep the final prototype budget fixed.
        sigma = DP_CONFIG.noise_multiplier * (1 if self.neural else math.sqrt(rounds))
        cfg = replace(DP_CONFIG, noise_multiplier=sigma)
        DPEngine(cfg).reserve(self.batches, rounds)
        self.engine = DPEngine(cfg, ledger=ledger, shard=index)
        self.config = dict(
            n=self.n,
            size=(self.packet.size // 4),
            rounds=rounds,
            sigma=sigma,
            neural=self.neural,
            batch=FL_CONFIG.batch_size,
            mu=FL_CONFIG.prox_mu,
        )
        self.process = None
        self.wasm = os.getenv("TRUSTFED_RUNTIME") == "wasm"

    def start(self, dataset):
        x, y = dataset[:]
        if x.shape != (self.n, 30):
            raise ValueError("Expected 30 input features")
        rows = torch.cat((x, y[:, None]), dim=1).numpy().astype("<f4")
        if self.wasm:
            if self.neural or self.packet.size != 124:
                raise ValueError("WebAssembly requires the 30-feature prototype")
            safe_env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP")
                        if key in os.environ}
            self.process = subprocess.Popen(
                [sys.executable, "-I", str(Path(__file__).with_name("sandbox.py").resolve())],
                env=safe_env, close_fds=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            )
        else:
            self.process = subprocess.Popen(
                docker_command(self.name, self.neural), stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
        pipe = self.process.stdin
        pipe.write((json.dumps(self.config) + "\n").encode())
        pipe.write(rows.tobytes())
        pipe.flush()
        if self.process.stdout.read(5) != b"READY":
            raise RuntimeError(f"Isolated worker failed to start for {self.bank}")

    def update(self, state):
        total = self.engine.reserve(self.batches, 1)
        self.model.load_state_dict(state)
        weights = torch.nn.utils.parameters_to_vector(self.model.parameters()).detach()
        packet = self.packet.pack(*weights.tolist())
        if not torch.isfinite(weights).all():
            raise ValueError("Rejected non-finite global weights")
        self.process.stdin.write(packet)
        self.process.stdin.flush()
        result = self.process.stdout.read(self.packet.size)
        values = self.packet.unpack(result)
        if not all(map(math.isfinite, values)):
            raise ValueError("Non-finite update")
        torch.nn.utils.vector_to_parameters(torch.tensor(values), self.model.parameters())
        return dict(
            client_id=self.bank,
            n_samples=self.n,
            epsilon_total=total,
            delta=DP_CONFIG.delta,
            state_dict_b64=base64.b64encode(self.model.get_state_bytes()).decode(),
        )

    def close(self):
        if self.process:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if self.wasm:
                    self.process.kill()
                else:
                    subprocess.run(["docker", "stop", "-t", "1", self.name], timeout=20, check=False)
                self.process.wait(timeout=10)
            self.process.stdout.close()


def run_banks():
    from contextlib import ExitStack

    from trustfed.data.partitioner import FederatedDataPartitioner

    base = f"http://127.0.0.1:{SERVER_CONFIG.port}"
    headers = {"X-API-Key": SERVER_CONFIG.api_secret}
    data = FederatedDataPartitioner()
    rounds = FL_CONFIG.num_rounds
    folder = Path(os.environ["CHECKPOINT_DIR"])

    def exchange(method, path, **kwargs):
        response = session.request(method, base + path, headers=headers, timeout=60,
                                   allow_redirects=False, **kwargs)
        if 300 <= response.status_code < 400:
            raise RuntimeError("Blocked unexpected server redirect")
        response.raise_for_status()
        return response

    def post(path, payload):
        exchange("POST", path, json=payload)

    with ExitStack() as stack:
        session = stack.enter_context(requests.Session())
        session.trust_env = False
        banks = []
        for i in range(3):
            train, _ = data.get_client_datasets(i)
            bank = BankRelay(i, train, rounds, folder / f"bank_{i}.sqlite")
            stack.callback(bank.close)
            bank.start(train)
            banks.append(bank)
            post("/client/register", {"client_id": bank.bank})
        if len({b.process.pid for b in banks}) != 3 or any(b.process.poll() is not None for b in banks):
            raise RuntimeError("Expected three independent bank workers")
        print("Verified three independent worker processes", flush=True)
        post("/session/start", {"name": "Isolated banks", "num_rounds": rounds})
        panel = os.getenv("TRUSTFED_PANEL")
        if panel:
            from dashboard.control import RoundControl
            control = RoundControl(Path(panel), data.validation)
        for step in range(1, rounds + 1):
            if panel and not control.ready(step):
                return
            response = exchange("GET", "/model/weights")
            response.raise_for_status()
            payload = response.json()
            if payload["round"] != step - 1 or not payload["is_training_active"]:
                raise RuntimeError("Unexpected server round")
            raw = base64.b64decode(payload["state_dict_b64"])
            state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            if panel:
                updates = control.collect(banks, state, step)
                if not updates:
                    return
                post(f"/session/roster?step={step}", list(updates))
                for name, update in updates.items():
                    control.event(name, "Sending update", step)
                    post("/model/update", update | {"round_number": step})
                    control.event(name, "Accepted", step)
            else:
                for bank in banks:
                    post("/model/update", bank.update(state) | {"round_number": step})
            summary = exchange("GET", "/metrics/summary")
            summary.raise_for_status()
            metrics = summary.json()
            if panel:
                control.finish(metrics, exchange("GET", "/metrics/rounds").json()["rounds"])
                if step < rounds:
                    time.sleep(2)
            if metrics["current_round"] != step:
                raise RuntimeError("Round was not aggregated")
            print(f"Completed round {step}/{rounds} | max bank epsilon "
                  f"{metrics['cumulative_epsilon']:.4f} | validation F1 "
                  f"{metrics['validation']['f1']:.4f}", flush=True)
            if step < rounds and os.environ.get("TRUSTFED_LIVE") == "1":
                time.sleep(2)

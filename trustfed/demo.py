"""Run the actual server and bank processes on loopback with synthetic or public data."""

import argparse
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests


def public_data():
    """Cache the public ULB credit-card data only on explicit request."""
    url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
    digest = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
    path = Path("data/creditcard.csv")
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} differs from the public dataset. Please preserve it separately.")
        return path
    path.parent.mkdir(exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            h = hashlib.sha256()
            for chunk in response.iter_content(1024 * 1024):
                stream.write(chunk)
                h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError("Unexpected credit-card CSV checksum")
    Path(stream.name).replace(path)
    return path


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--web-port", type=int, default=8080)
    parser.add_argument("--check", action="store_true", help="Exit after checking dashboard and exports")
    parser.add_argument("--prototype", action="store_true", help="One-round Gaussian fraud prototype")
    parser.add_argument(
        "--creditcard", action="store_true", help="Use the public credit-card CSV (download once)"
    )
    args = parser.parse_args()
    if args.prototype:
        args.rounds = 1
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    port = free_port()
    dashboard = f"http://127.0.0.1:{args.web_port}"
    server = f"http://127.0.0.1:{port}"
    folder = Path(tempfile.mkdtemp(prefix="demo-", dir=Path.cwd()))
    env = dict(
        os.environ,
        SERVER_PORT=str(port),
        SERVER_HOST="127.0.0.1",
        FL_API_SECRET=secrets.token_hex(24),
        FL_NUM_CLIENTS="3",
        FL_NUM_ROUNDS=str(args.rounds),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        FL_LOCAL_EPOCHS="1",
        FL_ROUND_TIMEOUT="180",
        FL_BATCH_SIZE="64",
        DATA_DATASET_PATH=str(folder / "synthetic.parquet"),
        DATA_NUM_SAMPLES="50000",
        CHECKPOINT_DIR=str(folder),
        DATABASE_URL=f"sqlite:///{folder / 'session.db'}",
        DP_LEDGER=str(folder / "privacy.sqlite"),
        SERVER_RELOAD="0",
    )
    if args.creditcard:
        env["DATA_DATASET_PATH"] = str(public_data())
        env["FL_POS_WEIGHT"] = "25"
        env["FL_BATCH_SIZE"] = "256"
    env["FL_STRATEGY"] = "prototype" if args.prototype else "sgd"
    headers = {"X-API-Key": env["FL_API_SECRET"]}
    children = []

    def launch(module, *params):
        p = subprocess.Popen([sys.executable, "-m", module, *params], env=env)
        children.append(p)
        return p

    def wait_for(url, ready, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if any(p.poll() not in (0, None) for p in children):
                raise RuntimeError("A demo process failed")
            try:
                res = requests.get(url, timeout=5)
                if res.ok and ready(res):
                    return res
            except requests.ConnectionError:
                pass
            time.sleep(0.5)
        raise TimeoutError(url)

    try:
        launch("trustfed.server.run_server")
        wait_for(server + "/health", lambda r: r.json()["status"] == "ok", 180)
        launch("dashboard.monitor", "--web", "--web-port", str(args.web_port))
        wait_for(dashboard, lambda r: "TrustFed" in r.text, 60)
        print("Monitor", dashboard, flush=True)
        for i in range(3):
            launch(
                "trustfed.client.run_client", "--client-id", "bank_" + "ABC"[i], "--client-idx", str(i)
            )
        telemetry = dashboard + "/api/telemetry"
        wait_for(telemetry, lambda r: r.json()["summary"].get("registered_clients") == 3, 180)
        requests.post(
            server + "/session/start",
            headers=headers,
            json={"name": "Demo", "num_rounds": args.rounds},
            timeout=15,
        ).raise_for_status()
        wait_for(
            telemetry,
            lambda r: r.json()["summary"].get("status") in ("completed", "failed"),
            200 * args.rounds,
        )
        report = requests.get(dashboard + "/export/json", timeout=10).json()
        summary = report["summary"]
        csv = requests.get(dashboard + "/export/csv", timeout=10)
        csv.raise_for_status()
        if (
            summary["status"] != "completed"
            or len(report["client_updates"]) != args.rounds * 3
            or len(csv.text.splitlines()) != args.rounds + 1
            or not summary["test"]
            or not Path(summary["latest_checkpoint"]).exists()
            or max(summary["epsilon_by_bank"].values()) != summary["cumulative_epsilon"]
        ):
            raise RuntimeError(summary)
        (folder / "report.json").write_text(json.dumps(report, indent=2))
        (folder / "rounds.csv").write_bytes(csv.content)
        print("Verified three banks, dashboard, checkpoint and reports in", folder, flush=True)
        if not args.check:
            print("Press Ctrl+C to close the demo.", flush=True)
            children[0].wait()
    except KeyboardInterrupt:
        pass
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
            child.wait()


if __name__ == "__main__":
    main()

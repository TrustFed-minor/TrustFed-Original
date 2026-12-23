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
    """Cache the public ULB credit-card data for the default real-data demo."""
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
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--web-port", type=int, default=8080)
    parser.add_argument("--check", action="store_true", help="Exit after checking dashboard and exports")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prototype", action="store_true", help="Iterative Gaussian prototype (default)")
    mode.add_argument("--neural", action="store_true", help="Use the separate neural Docker image")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--synthetic", action="store_true", help="Use synthetic data for offline tests")
    source.add_argument(
        "--creditcard", action="store_true", help="Use the public credit-card CSV (download once)"
    )
    parser.add_argument("--runtime", choices=["wasm", "docker"], help="Bank isolation runtime")
    args = parser.parse_args()
    if args.neural and args.runtime == "wasm":
        parser.error("Neural mode requires --runtime docker")
    runtime = args.runtime or ("wasm" if os.name == "nt" and not args.neural else "docker")
    if runtime == "docker":
        try:
            subprocess.run(["docker", "info"], check=True, stdout=subprocess.DEVNULL, timeout=30)
        except (OSError, subprocess.SubprocessError):
            parser.error("Start Docker or run the prototype with --runtime wasm")
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.neural:
        subprocess.run(
            ["docker", "image", "inspect", "trustfed-neural:local"],
            stdout=subprocess.DEVNULL,
            check=True,
        )
    port = free_port()
    dashboard = f"http://127.0.0.1:{args.web_port}"
    server = f"http://127.0.0.1:{port}"
    folder = Path(tempfile.mkdtemp(prefix="demo-", dir=Path.cwd()))
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        SERVER_HOST="127.0.0.1",
        SERVER_PORT=str(port),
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
        MODEL_INPUT_DIM="30",
        SERVER_RELOAD="0",
    )
    if not args.synthetic:
        env["DATA_DATASET_PATH"] = str(public_data())
        env["FL_POS_WEIGHT"] = "25"
        env["FL_BATCH_SIZE"] = "256"
    env["TRUSTFED_RUNTIME"] = runtime
    env["FL_STRATEGY"] = "sgd" if args.neural else "prototype"
    print(f"Starting three isolated banks using {runtime} for {args.rounds} rounds", flush=True)
    env["TRUSTFED_DEMO_SOURCE"] = "Synthetic" if args.synthetic else "ULB credit card"
    if not args.neural:
        env.update(DP_MAX_EPSILON="3.0", DP_NOISE_MULTIPLIER="2.0", DP_DELTA="1e-5")
    env["TRUSTFED_LIVE"] = "0" if args.check else "1"
    evaluation = folder / "evaluation.pt"
    env["TRUSTFED_EVALUATION"] = str(evaluation)
    subprocess.run([sys.executable, "-m", "trustfed.prepare"], env=env, check=True)
    monitor_key = secrets.token_hex(24)
    children = []

    def launch(module, *params):
        child_env = env.copy()
        if module == "dashboard.monitor":
            child_env["FL_API_SECRET"] = monitor_key
        elif module == "trustfed.server.run_server":
            child_env["TRUSTFED_MONITOR_KEY"] = monitor_key
        if module != "trustfed.client.run_client":
            child_env.pop("DATA_DATASET_PATH")
        if module != "trustfed.server.run_server":
            child_env.pop("TRUSTFED_EVALUATION")
        p = subprocess.Popen([sys.executable, "-m", module, *params], env=child_env)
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
        if args.check:
            denied = requests.get(server + "/model/weights", timeout=5,
                                  headers={"X-API-Key": monitor_key}, allow_redirects=False)
            if denied.status_code != 401:
                raise RuntimeError("Monitor credential was not rejected")
        evaluation.unlink(missing_ok=True)
        panel = os.getenv("TRUSTFED_PANEL")
        if not panel:
            launch("dashboard.monitor", "--web", "--web-port", str(args.web_port))
            wait_for(dashboard, lambda r: "TrustFed" in r.text, 60)
            print("Monitor", dashboard, flush=True)
        relay = launch("trustfed.client.run_client")
        if relay.wait(timeout=None if panel else 300 + 200 * args.rounds) != 0:
            raise RuntimeError("Bank relay failed. No unisolated fallback is allowed.")
        if panel and (Path(panel) / "stop").exists():
            return
        def export(fmt):
            if panel:
                return requests.get(server + "/metrics/export?format=" + fmt, timeout=10,
                                    headers={"X-API-Key": monitor_key}, allow_redirects=False)
            return requests.get(dashboard + "/export/" + fmt, timeout=10)

        report = export("json").json()
        summary = report["summary"]
        csv = export("csv")
        csv.raise_for_status()
        if (
            summary["status"] != "completed"
            or len(report["client_updates"]) != sum(r["clients"] for r in report["rounds"])
            or len(csv.text.splitlines()) != args.rounds + 1
            or summary["current_round"] != args.rounds
            or any(r["clients"] not in ((2, 3) if panel else (3,)) for r in report["rounds"])
            or len(summary["epsilon_by_bank"]) < (2 if panel else 3)
            or not summary["test"]
            or (not args.neural and not 0 < summary["cumulative_epsilon"] <= 3)
            or summary["non_iid_partitions"]
            or not Path(summary["latest_checkpoint"]).exists()
            or max(summary["epsilon_by_bank"].values()) != summary["cumulative_epsilon"]
        ):
            raise RuntimeError(summary)
        (folder / "report.json").write_text(json.dumps(report, indent=2))
        (folder / "rounds.csv").write_bytes(csv.content)
        if panel:
            (Path(panel) / "reports").write_text(str(folder), encoding="utf8")
        print("Max bank epsilon:", summary["cumulative_epsilon"], "Test:", summary["test"])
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
        evaluation.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

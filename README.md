# TrustFed 2.0

## Local operator dashboard

From the project root on Windows, install the package and launch the console.

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m dashboard.console
```

Open the full private link printed in PowerShell. Keep the fragment after # secret. Stop any previous monitor using port 8080. Select 1–100 rounds, then Start training. The first run downloads the verified ULB CSV. View dataset reads ten original public records locally. It does not reconstruct records from updates. The bank workers send noisy weights through the relay. Bank label counts stay hidden.

Pause, stop, quarantine and restore apply between rounds. Keep at least two banks enabled. A restored bank keeps its own update count and privacy ledger. The session ends if fewer than two updates pass automatic screening. Automatic blocks last for that run. Investigate before restarting. The relay checks finite weights, prototype vector norm in (0, 15], zero bias and public validation ROC-AUC at least 0.35. These are heuristic checks that can miss poisoning or reject legitimate data. They do not inspect the semantic relevance of individual transactions. The operator console uses the prototype with base noise multiplier 2 and ε ceiling 3. The privacy gauge shows submitted updates only.

Download reports after completion. Each new run creates fresh operator and demo directories and resets privacy accounting. Use only the public demo data. The trusted relay and local operator account have access to the original CSV. The older command below remains available for automatic runs with a read-only monitor.

TrustFed simulates three financial institutions training a fraud detector with FastAPI, PyTorch, Opacus and SQLite. The simulator uses public or synthetic data. Keep it on loopback and use a single orchestrator worker.

## Run 20 isolated rounds on real transactions

Windows uses WebAssembly by default for the prototype. Each bank runs in a separate Python process with its own Wasmtime store with private memory and no filesystem, network or host function imports. The trusted Python relay reads the CSV, sends each bank its own rows and exchanges fixed-size weight vectors over private pipes. Each worker generates fresh Gaussian noise locally. The monitor uses a separate read-only metrics key. The relay refuses redirects. Rejected credentials produce a server warning without sending any files. The host account can access the dataset and relay memory. Run only trusted Python code on the host.

The demo prepares validation and test tensors in a trusted process. The aggregation server receives only those tensors and feature names for evaluation. It still receives individual bank updates and sizes. The relay and preparation process read the full file. All host processes share OS permissions, so this does not prevent a compromised server from opening the CSV. The loopback monitor is for a trusted local operator.

Interactive runs print measured privacy spend and validation F1 after each aggregation and pause two seconds between rounds. The browser polls after 750 ms. Use `--check` for unpaced verification. The prototype refines a noisy fraud direction on a fixed dataset. It does not ingest a live stream. Older benchmark scores use different privacy settings.

### Windows PowerShell

From the project root, run

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m trustfed.demo
```

### Linux and macOS

These platforms default to Docker. Use `--runtime wasm` to run without Docker.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m trustfed.demo
```

Open **http://127.0.0.1:8080** when the monitor starts. The first run downloads the [public ULB credit-card dataset](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) to `data/creditcard.csv` and verifies its SHA-256. The raw data is excluded from the project. If the download is unavailable, use `--synthetic` to generate synthetic data. The dashboard uses Chart.js from a CDN. Tables and metrics work without the charts.

The launcher starts the server, dashboard, a trusted relay and three isolated bank workers using WebAssembly or Docker. It validates the completed session and writes JSON, CSV, SQLite databases and model checkpoints to a new `demo-*` directory. Press Ctrl+C to stop. Use `--check` to exit automatically, or `--web-port 8081` to use another port.

| Command | Experiment |
|---|---|
| `python -m trustfed.demo` | Default 20-round prototype on real credit-card data |
| `python -m trustfed.demo --prototype --creditcard --rounds 50` | Explicitly request 50 prototype rounds |
| `python -m trustfed.demo --synthetic --check` | Synthetic smoke test with the same isolation |
| `python -m pytest -q` | Unit and integration tests |

The first Docker run pulls the Python 3.12 slim image. The real-data path fails on a missing download or invalid checksum. Synthetic data requires an explicit flag. The dataset is real, and the three banks are simulated. Read [EVALUATION.md](EVALUATION.md) before interpreting the results.

### Optional neural DP-SGD

Build the separate CPU worker image from the repository root. The default prototype needs no custom image. The neural demo may require several GB of Docker memory and can take substantially longer.

```bash
docker build -f Dockerfile.bank -t trustfed-neural:local .
python -m trustfed.demo --neural --rounds 4
```

Use `FL_PROX_MU` for a proximal term in neural training. The launcher checks projected spend before starting the session. An excessive round count can exceed the neural privacy cap. Reduce the number of rounds if the cap would be exceeded.

### Explain one transaction locally

Use the bundled public example below or substitute the checkpoint printed by your own demo.

```bash
python -m trustfed.explain artifacts/creditcard/example.pt data/creditcard.csv --row 0
```

The result contains a ranking score, the validation-selected threshold, the alert decision and signed feature contributions to the logit. Integrated gradients use a zero reference in transformed feature space. The score is uncalibrated. PCA features such as V3 have no verified business interpretation. Use only trusted checkpoints created by this version.

## Docker isolation (optional on Windows)

Start Docker Desktop with Linux containers and use `--runtime docker` for process isolation. Neural training always requires Docker.

The host splits the verified dataset, reserves privacy budgets, runs the server and dashboard, and starts the relay. Each bank is a separate non-root Linux container with a read-only image, private temporary storage, dropped capabilities, no host mounts, no Docker socket, and no network beyond private loopback. No worker receives the server key. The host sends only that bank’s training rows and the current global model through a dedicated pipe. Workers return fixed-length numeric vectors. The relay assigns identities, sizes and budgets and rejects non-finite values. Use the demo launcher instead of the former separate client commands.

The trusted host, Docker administrators and anyone who can control the host account can access the original CSV. The isolation boundary is between worker processes. Different people sharing a host administrator account are outside that boundary. Workers can still learn information from the shared model. This setup does not provide secure aggregation or protection against a malicious host.

To run the live isolation test, set `TRUSTFED_DOCKER_TEST=1` in the shell environment and run `python -m pytest tests/test_isolation.py`. It creates three workers, checks private temporary files and a host marker, and verifies a loopback listener in bank A cannot be reached by banks B or C.

## Privacy and rounds

Each prototype worker computes a sum of unit-normalized fraud vectors. On each round the bank adds fresh Gaussian noise, scales by ten divided by its fixed shard size and blends the estimate into the last global model with weight 1 divided by the round number. FedAvg combines these updates. For R rounds the per-release noise standard deviation is `DP_NOISE_MULTIPLIER × sqrt(R)`. This keeps the final Gaussian privacy cost and expected final noise variance comparable to one release. Additional rounds provide intermediate estimates. They do not imply higher accuracy.

The relay stores a separate SQLite ledger for each bank. The prototype demo caps each bank at ε = 3 at δ = 0.00001 with base noise multiplier 2. Neural mode retains its separate default cap of 10. The live dashboard reports the highest submitted cumulative epsilon. A reservation may exceed the last submitted value if an update fails. Each demo is a fresh experiment on public data. Repeated experiments on private records would require accounting across runs.

The estimates assume fixed disjoint shards, public evaluation data and sizes, and add/remove adjacency with public slots. The simulator partitions by label and withholds shard label counts from the demo server. End-to-end privacy for the full system has not been established. Use only the public or synthetic demonstration data. Benchmark modules are trusted, in-process research simulations with seeded randomness and no isolation.

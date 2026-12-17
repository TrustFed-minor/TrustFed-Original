# TrustFed 2.0

TrustFed simulates three financial institutions training a fraud detector with FastAPI, PyTorch, Opacus and SQLite. The simulator uses public or synthetic data. Keep it on loopback and use a single orchestrator worker.

## Run the demo

Use Python 3.12 in a fresh environment. From the directory containing this README, run the following commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m trustfed.demo --prototype --creditcard
```

On Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1`. On macOS, install torch from the default PyPI index.

Open **http://127.0.0.1:8080** when the monitor starts. The first run downloads the [public ULB credit-card dataset](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) to `data/creditcard.csv` and verifies its SHA-256. The raw data is excluded from the project. If the download is unavailable, omit `--creditcard` to generate synthetic data. The dashboard uses Chart.js from a CDN. Tables and metrics work without the charts.

The launcher starts the server, dashboard and three Python clients. It validates the completed session and writes JSON, CSV, SQLite databases and model checkpoints to a new `demo-*` directory. Press Ctrl+C to stop. Use `--check` to exit automatically, or `--web-port 8081` to use another port.

| Command | Experiment |
|---|---|
| `python -m trustfed.demo --prototype --creditcard --check` | Public data, one Gaussian release per bank |
| `python -m trustfed.demo --check` | Two rounds of neural DP-SGD on synthetic data |
| `python -m trustfed.demo --rounds 5` | Five neural rounds with live monitoring |
| `python -m pytest -q` | Unit and integration tests |

The one-round linear model performed best among the private models tested on the public dataset. **Read [EVALUATION.md](EVALUATION.md) before interpreting the results.** Performance on the synthetic task was much lower.

### Explain one transaction locally

Use the bundled public example below or substitute the checkpoint printed by your own demo.

```bash
python -m trustfed.explain artifacts/creditcard/example.pt data/creditcard.csv --row 0
```

The result contains a ranking score, the validation-selected threshold, the alert decision and signed feature contributions to the logit. Integrated gradients use a zero reference in transformed feature space. The score is uncalibrated. PCA features such as V3 have no verified business interpretation. Use only trusted checkpoints created by this version.

## Run separate processes

The launcher is the easiest way to reproduce an experiment. For manual sessions, use identical configuration across processes, a persistent ledger for each bank and a private random `FL_API_SECRET`. Start the server first so the synthetic dataset is ready before the clients load it. Use a separate terminal for each process.

```bash
python -m trustfed.server.run_server
python -m trustfed.client.run_client --client-id bank_A --client-idx 0
python -m trustfed.client.run_client --client-id bank_B --client-idx 1
python -m trustfed.client.run_client --client-id bank_C --client-idx 2
python -m dashboard.monitor --web
```

After registration, submit the following request in Bash with the same secret set. Omit the round count to use the configured default.

```bash
curl -f -X POST http://127.0.0.1:8000/session/start -H "X-API-Key: $FL_API_SECRET" -H "Content-Type: application/json" -d '{"name":"three-banks"}'
```

| Environment variable | Default | Purpose |
|---|---|---|
| FL_STRATEGY | sgd | Use prototype for a single round of linear aggregation |
| FL_NUM_CLIENTS / FL_NUM_ROUNDS | 3 / 10 | Expected banks and neural rounds |
| FL_LOCAL_EPOCHS / FL_BATCH_SIZE | 1 / 64 | Neural training workload |
| FL_PROX_MU | 0 | Positive values add FedProx after gradient privatization |
| FL_POS_WEIGHT | 7 | Fixed positive-class weight for neural training |
| DP_NOISE_MULTIPLIER / DP_MAX_GRAD_NORM | 2 / 1 | Gaussian noise multiplier and neural gradient bound |
| DP_DELTA / DP_MAX_EPSILON | 0.00001 / 10 | Per-shard accounting settings |
| DP_LEDGER | privacy.sqlite | Persistent, transactional accountant state by shard index |
| DATA_DATASET_PATH | data/transactions.parquet | Numeric CSV or Parquet with 30 features and binary Class |
| FL_ROUND_TIMEOUT | 120 | Seconds until quorum aggregation or session failure |

A missing Parquet file triggers synthetic generation. An existing file takes precedence over generator settings. Keep fixed shard assignments and preserve the ledger when restarting clients. The server stores checkpoints by session. Server restarts require a new session. Version 1 BatchNorm checkpoints, the previous update format and Laplace training are unsupported. Start with a fresh session database for version 2. Retain historical privacy records separately.

## Privacy scope

* Neural training uses LayerNorm and Opacus per-example clipping with Poisson batches. Each client reserves all steps for the upcoming round in a SQLite transaction before training. A failed upload still costs the reservation. Live training refuses a projected overspend.
* The prototype sums unit-normalized positive transaction vectors, adds Gaussian noise of standard deviation σ and scales by ten divided by the public shard size. FedAvg combines these into one linear ranking model. Under add/remove adjacency the sum has sensitivity at most one for a fixed public slot layout with zeros for absent records.
* The RDP accountant composes mechanisms for each shard at a fixed delta. The dashboard reports the maximum last submitted cumulative epsilon across participating banks. Its total can lag a local reservation if an upload fails. Version 2 client logs store cumulative totals in the existing epsilon_spent column.
* The simulator reads a common dataset and exposes shard statistics. Partitioning depends on labels. The accounting assumes fixed disjoint shards, public sizes and public evaluation data. It covers training mechanisms only. It does not establish end-to-end privacy for the simulator. Publicly seeded benchmark noise is for reproducibility only. Each isolated demo uses a fresh ledger for public data.
* Production deployment would require independent data custody, protected validation and metadata, authenticated bank identities, encrypted transport, secure aggregation, hardened randomness and an independent privacy review. Never use this demo with confidential banking records.

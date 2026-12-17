# TrustFed 2.0 evaluation

## Isolated 20-round run

The default demo completed all 60 updates from three Docker workers using the ULB data. On 56,961 held-out transactions the final model had 54 true positives, 5 false positives, 21 false negatives and 56,881 true negatives. Precision was 91.53%, recall 72.00%, F1 80.60% and ROC AUC 96.73%. The maximum estimated bank ε increased from 0.4234 to 2.1657 at δ = 0.00001. The alert counts matched the previous live example. More rounds did not improve that result.

[View the submitted budgets, round validation metrics and final test results](artifacts/creditcard/isolated_20.json). Paths to temporary checkpoints were omitted. The historical neural and single-release baselines below used a different training protocol.

## Recommendation

For the public credit-card demonstration use the one-round prototype. It caught 54 of 75 fraud cases in a live run with three simulated banks. Five legitimate transactions were flagged and 21 frauds were missed. Treat the system as a research prototype. Neither automated blocking nor deployment with confidential bank data is supported by this evaluation.

## Credit-card experiment

The [ULB dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains 284,807 transactions with 492 frauds. The demo uses the [TensorFlow-hosted CSV](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). The final 56,961 transactions by time formed the test set. The earlier transactions were split into three simulated banks using Dirichlet alpha 0.5 and data seed 42. The banks had 528, 98,329 and 128,989 transactions before validation, with 172, 238 and 7 frauds respectively. Each bank reserved its latest 20% for pooled validation. The validation threshold maximizes F1 and stays fixed during test scoring.

| Model | Precision | Recall | F1 | ROC AUC | Max bank ε |
|---|---:|---:|---:|---:|---:|
| Pooled neural model | .930 | .707 | .803 | .982 | N/A |
| FedAvg | .981 | .693 | .813 | .975 | N/A |
| FedProx, μ = .1 | .981 | .693 | .813 | .964 | N/A |
| DP-SGD, σ = .6 | .028 | .493 | .053 | .906 | 22.627 |
| DP-SGD, σ = 1.1 | .006 | .333 | .012 | .819 | 8.978 |
| DP-SGD, σ = 2 | .014 | .053 | .022 | .775 | 3.912 |
| Gaussian prototype, σ = 2 | .921 | .717 | .807 | .969 | 2.166 |

Neural rows used training seed 42, four rounds and one local epoch per round, batch size 256 and a fixed positive weight of 25. The pooled baseline used the same number of passes over the data. The prototype instead uses one pass to aggregate clipped positive vectors. Its row gives means over five noise seeds, 42–46, with a fixed partition. F1 standard deviation was .0062, average precision was .7581 and mean false-positive rate was .0081%. These runs measure noise sensitivity only. They do not measure variation across banks or time periods.

The prototype was introduced after inspecting the neural results. The table is exploratory. The test data did not set the thresholds, but model selection saw results from this split. Validate on a new time period and additional institutions before drawing conclusions about generalization. Only 75 positives were available in this test.

The DP-SGD models underperformed substantially. For example, at σ = 1.1 the model generated 4,011 false alarms for 25 true positives. The non-private FedAvg model generated one false alarm and 52 true positives. Accuracy alone would hide this gap. A model predicting no fraud would reach 99.87% accuracy and zero recall.

## Synthetic experiment

The synthetic run used 50,000 rows, 10,000 random test rows, eight rounds, two local epochs, batch size 64 and positive weight 7. F1 scores were .337 pooled, .322 FedAvg, .249 FedProx and .163, .079 and .062 for the three DP-SGD settings in order of increasing noise. The prototype averaged .340 F1 and .846 ROC AUC across five noise seeds. The prototype's performance depends strongly on the data. The neural scores regressed relative to the historical synthetic results. The old clipping and evaluation protocol differed, so the scores cannot establish an improvement at equal privacy.

## Privacy interpretation

Reported epsilon is the largest individual bank estimate for one run at δ = 0.00001, conditional on the assumptions in the README. A non-private model has no privacy bound. The numerical zero in non-private benchmark CSV rows is a placeholder. The low-noise research runs exceed the default live cap of 10. Simulations deliberately use fixed seeds and independent histories. The estimates are illustrative, not cumulative guarantees for all experiments or privacy certification.

## Verification

Python 3.12, CPU PyTorch 2.7.1 and Opacus 1.5.4 were used. All 39 tests passed, including live container isolation checks. Other checks covered budget persistence, rejection before training, clipping, empty Poisson batches, FedProx, time ordering, malformed updates, dropout, threshold isolation and checkpoint explanations. The live tests launched separate bank processes and checked the dashboard telemetry, JSON and CSV reports and saved checkpoints. The local explanation command was run on the first public CSV transaction. No browser rendering or multi-host deployment test was performed.

## Reproduce

Run the credit-card demo once to populate the CSV. Run these commands in Bash from the installed project directory. Use a fresh shell with default settings. CPU training can take several minutes.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m trustfed.benchmarks.compare_baselines --rounds 8 --local-epochs 2 --out-dir results/synthetic
python -m trustfed.benchmarks.prototype --out results/synthetic/prototype.json
export DATA_DATASET_PATH=data/creditcard.csv FL_BATCH_SIZE=256 FL_POS_WEIGHT=25
python -m trustfed.benchmarks.compare_baselines --rounds 4 --local-epochs 1 --out-dir results/creditcard
python -m trustfed.benchmarks.prototype --out results/creditcard/prototype.json
```

Saved results are in [artifacts/creditcard](artifacts/creditcard) and [artifacts/benchmarks](artifacts/benchmarks). Round curves show validation metrics. The summary tables use test metrics. The live public example uses fresh noise and is separate from the seeded benchmark.

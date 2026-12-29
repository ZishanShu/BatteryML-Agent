# Validate battery predictions and the actions that produced them

Run these opt-in experiments from a trusted checkout. Keep raw data, run records, participant observations and model replies outside Git. All examples require **new** output directories. Install the project and its web dependencies first. The checks use Python 3.12, NumPy 1.26.4, PyTorch 2.4.1 CPU, scikit-learn 1.4.2, XGBoost 3.2.0, pandas 2.2.3, h5py 3.16.0, numba 0.60.0 and Streamlit 1.69.0. Use a NumPy-compatible PyArrow build for the results page. Record the versions you actually run.

## Start with public data

The canonical example uses the MATR primary split, CPU, XGBoost and the total cycle-life label. In the UI choose **MATR → RUL prediction → xgb → matr_1.yaml** and verify the displayed path. Several YAMLs share this model name. The default entry can be a different split. Use the ordinary complete processed dataset for interactive work.

For an independent check of the numerical task, put the original MAT files in a separate directory. Use the [source URLs and file names](../batteryml/preprocess/download.py) for `MATR_batch_20170512.mat` and `MATR_batch_20170630.mat`. Include `MATR_batch_20180412.mat` when using `--secondary`. Neither command needs a manuscript archive or an LLM.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.protocol_validation.public_matr --raw /data/MATR --out runs/matr_primary
python -m scripts.protocol_validation.public_matr --raw /data/MATR --secondary --out runs/matr_both
```

Check `cells.csv` for each cell's ID, split, label, padding, perturbations and estimates. Check `public_matr.json` for hashes and scores. In each arm, fit once on the training cells and predict the concatenated test sets. Both splits use 41 training cells. MATR-1 holds out 42 cells and MATR-2 holds out 40 different cells. Preserve the repository's exclusion of b2c1. The median predictor uses only training lifetimes. The fixed alternatives use Ridge with unit penalty, PCR with 12 components and PLS regression with 9 components. These fits reuse the primary settings for both tests. No test set selects hyperparameters.

### Capacity, time boundary and targets

| Quantity | Access and validation |
| --- | --- |
| Lifetime features | The input is capacity-derived. The extractor smooths stored discharge-capacity curves on the voltage grid (`Qdlin`), subtracts the earlier curve and smooths the difference. There are 1,000 columns. Processed indices 8 and 98 correspond to physical cycles 10 and 100 after the first record is removed. |
| Source records | Join the five batch continuations and check for reuse across cells. Check the entire sequence of physical counters 2 through 100. Require unchanged features after truncation at 100 and after replacing future `Qd` and `Qdlin`. Perturb each selected curve separately and require a response. These tests start from the supplied MAT channels. They cannot inspect the upstream construction of stored curves. |
| Lifetime target | The native label uses the first cycle with maximum discharge capacity ≤ 80% of nominal capacity. The full history is for annotation. With no crossing, the native fallback is retained record count + 2. For MATR this is the last original cycle + 1. Flag these rows as padded. Treat them as right-censored for any interpretation of measured threshold life. |
| Scaling | Fit feature Z-scores and log-life Z-scores on the eligible training cells only. Repeat the complete fit with observed crossings on both sides. That sensitivity analysis can select for short-lived cells. It cannot recover the missing events. |
| Remaining life | The menu uses RUL terminology. The stored target is total life. At a fixed cutoff of 100, subtract 100 from both prediction and target to score remaining cycles. Absolute errors are unchanged. Percentage errors use a different denominator. |

## Match a specific reference run

The optional archive check requires the exact supplementary ZIP. Its fingerprint and the expected layouts of the three stored tensor files are pinned in [archive.py](../scripts/protocol_validation/archive.py). A different export is rejected. The reader inspects opcodes and byte arrays without executing archived objects.

```bash
python -m scripts.protocol_validation --archive /data/Supplementary_Data_1_v3.zip --out runs/replay
python -m scripts.protocol_validation --archive /data/Supplementary_Data_1_v3.zip \
  --matr-raw /data/MATR --trusted-upstream /src/BatteryML --out runs/parity
```

Use a separate trusted [Microsoft BatteryML checkout](https://github.com/microsoft/BatteryML/tree/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd) for `--trusted-upstream`. This option executes Python from that checkout. Omit it to audit raw inputs alone. The parity check uses three fresh workspaces, the upstream CLI, Streamlit AppTest with Quick experience and Review Results, and the corrected Agent CLI. Each receives the same small XGBoost-specific projection. Before saving it, verify the native feature vector and label for every cell against the unprojected extraction. **Never reuse this projection for another task or model.**

Compare the consumed YAML, ordered training and test features, labels and predictions. Check each maximum difference in `routes.json` even when a run completes. The route check uses absolute and relative tolerances of 1e-5 on transformed arrays. In the first archived run, IDs are explicit. The repeated run lacks IDs and is linked by identical arrays with unique rows. Native MAPE is a ratio. Keys ending in `_pct` use percent. Inspect `manifest.json` for completed stages, diagnostics, revisions and checksums. A completed process can still report data quality or scaling concerns.

### SOH controls

[The Ridge configuration](../configs/soh/ridge/matr.yaml) estimates SOH after an observed cycle. Split cells before expanding rows. The target is maximum discharge capacity on that cycle divided by the first valid discharge capacity for that cell. Sample processed cycle 10 and then every fifth cycle. Verify row identity and remaining variation before interpreting a score.

* Columns 1–32 sample the **entire** observed voltage trace by index. Columns 33–37 are voltage mean, minimum and maximum, mean absolute current and elapsed time. Current and duration can encode transferred charge. Completion of the voltage trace can also reveal the endpoint.
* With `--matr-raw`, replace the capacity arrays and remove additional fields at fixed eligible cycle identities. Recompute each input using that cycle alone. Review `matr.json` and `source_scaling.json`. Compare reuse of the stored scaler and refitting on training rows separately. The first 32 raw voltage samples provide a separate prefix control with variable physical duration.
* Compare all rows in `soh_predictions.csv` and exact same-cell t−5 pairs in `soh_matched.csv` on their respective denominators. Inspect negative estimates and extremes before any clipping. The lagged arms estimate t with earlier information. Dropping the voltage maximum after noticing outliers is exploratory. Passing the capacity replacement check cannot exclude indirect proxies.

## Test optional advice

The archive command makes zero inference requests. It checks ambiguity, resolves explicit split hints deterministically and tests an intentionally invalid argument with the actual parser. To collect real responses, see [local inference replay](../scripts/protocol_validation/local_inference/README.md). The live example constrains the catalog to the two MATR splits. Record that restriction when reporting results.

1. In **Run Model**, select the primary configuration. Ask for a configuration suggestion and an explanation. Download each JSON exchange before replacing the answer. Verify the splitter, the features and the log transform on the **labels** against the selected YAML. Missing processed files require data preparation. Changing model alone cannot supply them.
2. For the controlled failure, the extra token `--config` after `run` produces a real parser error. Keep its exit status and stderr. Review the answer from **Explain last error**. Confirm that the YAML must remain a positional argument. Rerun only a reviewed command in a new workspace.

```bash
python batteryml_web/core/run_batteryml_cli.py run configs/baselines/sklearn/xgb/matr_1.yaml \
  --workspace runs/reference_matr_xgb --train --eval --device cpu --seed 0 --metric RMSE,MAE,MAPE
```

3. Compare the resulting inputs and predictions with the agreed reference. Preserve accepted, incomplete and rejected advice. Review downloaded content for private information. A successful response alone establishes neither numerical correctness nor time savings.

## Independent dataset and human effort

For HUST obtain `our_data.zip` from [Mendeley Data v2](https://data.mendeley.com/datasets/nsc7hnsg4s/2). Run from a committed checkout with at least 6 GB free. The script checks the archive hash, uses the native preprocessor, verifies a task-specific reduced copy and performs two fresh automated UI runs. Check `projection.csv`, `held_out.csv` and `hust.json`. Compare physical cycle numbers as well as positions, especially for HUST_7-5. If no measured crossing is available, report only workflow diagnostics against fallback labels.

```bash
python -m scripts.protocol_validation.hust --raw-zip /data/our_data.zip --output /tmp/hust-audit
```

For the user study, open [observer.html](../scripts/protocol_validation/observer.html) locally. Follow the [paired timing guide](../scripts/protocol_validation/observer_guide.md). Alternate original CLI first and Quick experience first. Keep the same inputs, start and finish conditions. Count intentional actions and retries. Measure active configuration time and total hands-on time separately from unattended computation. Save the complete events, runs and pairs tables privately. Aggregate per participant before summarizing across participants.

```bash
python -m scripts.protocol_validation.timing /data/pairs.csv runs/paired_times
python -m pytest -q tests/test_protocol_*.py
```

## Decide what a run establishes

1. **Execution** requires a successful command, intended configuration, correct cell IDs, matching arrays and reproducible predictions. A wrong split, failed positive control or non-finite prediction stops interpretation.
2. **Prediction quality** requires valid endpoints. Compare MAE and RMSE against a training-only median on the same held-out cells. Report MAPE, the fraction with absolute percentage error at most 15%, the largest errors and their share of squared error. The 15% band is descriptive. Concentrated errors, missing crossings or physical implausibility warrant investigation even if averages improve.
3. **Application acceptance** requires a prespecified endpoint, operating domain, cost of errors and tolerance on independent data. Report how many cells satisfy the tolerance. Neither reproducing reference scores nor improving on a constant predictor establishes suitability for deployment.

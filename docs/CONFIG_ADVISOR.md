# Choosing and evaluating a battery prediction configuration

## Get advice in Run Model

1. Prepare the data. If no selectors are visible, use **Prepare Data → Refresh datasets**. For a local installation with existing raw folders, `python tools/sync_data_and_config_manifests.py` rebuilds the dataset and configuration manifests. Connect an OpenAI-compatible model under **Settings** if you want advice.
2. In **Run Model → Configuration**, choose **MATR → RUL prediction → xgb → matr_1.yaml**, CPU and seed 0. Check the **Protocol configuration** selector. The first registered file can be `clo.yaml`, which uses another split.
3. Expand **Ask the LLM to choose a configuration**. Choose a scope and a goal. Click **Get recommendation**. The assistant selects one ID and gives a reason. BatteryML-Agent resolves that ID against local YAML, checks its structure and shows the resulting configuration. The model receives catalog metadata and a task description. Dataset planning includes readiness. The prompt contains no cell measurements, test scores, local paths or credentials.
4. Verify the rationale against the YAML. An assistant can make an incorrect claim about a model or its expected accuracy. Save the JSON record and the exact YAML. A rejected reply leaves the selection unchanged. If data are missing, prepare them before running.
5. To adopt an unchanged registered preset, click **Select this registered configuration**, then inspect **Command & Run**. For a parameter override, click **Save proposed YAML and open Quick experience**. The upload validator checks a project-local copy. Review the proposed settings before clicking **Run experiment**. The original YAML remains intact. The offline workflow does not require an LLM.

### Available choices

| Scope | Choices | Constant within the comparison |
| --- | --- | --- |
| XGBoost parameters | MATR lifetime, four fixed parameter sets | Task, cell split, features, target transform and estimator family |
| Method and configuration | MATR lifetime, nine presets across XGBoost, Ridge, PLS regression and PCR. HUST lifetime, XGBoost or Ridge. Observed-cycle SOH on MATR or HUST, Ridge, XGBoost or random forest. | Dataset, task and non-model sections of the reference configuration |
| Dataset | Plan with MATR or HUST, using XGBoost for life and Ridge for SOH | Task. The population, coverage and split can change. Do not compare scores as a test of the advisor. |

The menu for MATR lifetime always refers to its primary split. The goals are lower expected absolute error, simplicity or replication. For dataset planning choose replication or exploring a different source. Check measured endpoint coverage before using a dataset recommendation. HUST's published trace length can give a finite padded label without a measured 80% crossing.

| XGBoost option | Trees | Maximum depth | Learning rate | L2 penalty |
| --- | ---: | ---: | ---: | ---: |
| xgb_default | library | library | library | library |
| xgb_shallow | 100 | 2 | 0.05 | 5 |
| xgb_medium | 150 | 3 | 0.08 | 2 |
| xgb_short | 50 | 2 | 0.10 | 1 |

For MATR the other choices are Ridge with default penalty or alpha 10, PLSR with 9 or 3 components (scale disabled), and PCR with 12 components. The [catalog](../batteryml_web/agent/config_advisor.py) owns these parameters. The advisor cannot write arbitrary model code or provide a data path, executable command or unbounded hyperparameters.

## Run a three-way comparison

**Prerequisites.** Load a project, connect an OpenAI-compatible model in **Settings → LLM Assistant**, and prepare MATR using BatteryML. Use only trusted, locally preprocessed files under `data/processed/MATR`. BatteryML reads Python pickles. An untrusted pickle can execute code.

1. Open **Run Model → Configuration**. Select **MATR → RUL prediction → xgb → matr_1.yaml** and **cpu**. Set **Seed** to a fixed integer such as 0. The primary split has 41 training and 42 test cells. The task is total cycle life using early features through source cycle 100.
2. Expand **Compare default, LLM and Random Search**. Check the model name and candidate table. Choose **XGBoost parameters** to isolate hyperparameter selection or **Method and configuration** to allow Ridge, PLSR and PCR too. The unchanged XGBoost preset is the baseline in both cases.
3. Set **Random Search draws** before running. The default is 3. Set it to **1** for a single random pick against a single LLM choice. Higher budgets give Random Search more candidates and training feedback. With the full menu, the search covers every preset.
4. Click **Run three-way comparison** once. This authorizes local training from the displayed menu. Stay on the page until the table appears. Click **Download comparison ZIP** to copy the results. The standalone **Get recommendation** action still gives advice only.

### How the comparison works

The app reads the trusted primary cells once. It verifies the reference YAML, cell identities, split sizes, disjoint sets and early-cycle inputs. The feature extractor sees only the first 99 retained records after preprocessing drops source cycle 1. The native label annotator uses the full trajectory separately. No cell data or model scores enter the LLM prompt.

The button always makes a fresh request to the current session's LLM with the accuracy goal. The response must contain a catalog ID and a rationale. An invalid response stops the trial and leaves a failure record. No preset is silently substituted. The app records one run per click and never updates the original YAML or launches the ordinary Command & Run path.

Random Search samples without replacement from the same menu, including the default. All candidates use identical shuffled five-fold partitions of the **training cells**. Feature and log-lifetime scaling are fitted afresh on each training fold. Only drawn candidates are eligible to win Random Search. Lowest pooled out-of-fold MAE wins, with ties going to the first draw. The app saves the selections before predicting on test cells. The default and LLM cross-validation scores are diagnostic only. Identical selections share one final fit and have identical predictions.

The seed controls the draws, folds and randomized estimators. XGBoost uses one CPU thread. The remote LLM can give a different answer on another call. Keep the original recommendation record and version details. A single split and seed cannot establish that a selection method generalizes. Avoid choosing a seed or menu based on test performance.

### What gets saved

Each click that passes preflight creates `<project>/config_comparisons/matr_<UTC>_<id>/`. Successful runs contain a ZIP and its unpacked files. The ZIP contains only files for this comparison. Review the model's rationale before sharing it. An assistant's claim about expected accuracy is a hypothesis.

| File | Contents |
| --- | --- |
| `plan.json`, `split.json` | Task, seed, versions, ordered menu, draws, cell IDs, padding counts and input fingerprints |
| `recommendation.json` | Prompt, redacted response, requested and reported model, temperature, timestamps, choice and reason |
| `selection.json`, `folds.csv` | Draws, training MAEs, selected IDs, exact fit arguments including RNG and thread settings, out-of-fold predictions |
| `default.yaml`, `llm.yaml`, `random_search.yaml` | Presets for the three arms. For replay also apply the runtime arguments in `selection.json`. |
| `fitted_parameters.json` | Fitted estimator settings, including resolved XGBoost defaults and boosting rounds |
| `predictions.csv`, `metrics.csv`, `comparison.json` | Aligned per-cell labels, padding flags and predictions, metrics by arm, plus scores limited to observed crossings |
| `sha256.json` | Checksums of the other ZIP members |

The primary score is test MAE in cycles. Negative Δ MAE indicates an improvement over the default. RMSE uses cycles, MAPE and Acc@15 use percentages, and R² is undefined for a constant target. Check padding counts before interpreting scores. For cells without a measured 80% crossing, BatteryML substitutes the cycle after the last recorded one. The observed-only analysis uses the same trained models. It cannot eliminate the impact of padded training labels.

A failed run may contain `failure.json` and partial records. Check the stage before repeating the trial. For validation failures, inspect the original files, registered presets and installed packages. For a rejected selection, inspect `recommendation.json` if present. Keep failures when assessing recommendation reliability.

## Reproduce the comparison

The three stages below keep model recommendations separate from test evaluation. Run at the project root with the [validation dependencies](PROTOCOL_VALIDATION.md). Use new output folders under `runs/` or outside the checkout. Keep responses and data private.

### 1. Collect recommendations without evaluation inputs

Set `ADVISOR_BASE_URL`, `ADVISOR_MODEL` and `ADVISOR_API_KEY` in the environment. Only the collection step contacts the configured endpoint. A local example uses the pinned [Qwen2.5 1.5B GGUF and llama.cpp b6323](../scripts/protocol_validation/local_inference/README.md). To reproduce the local server settings, run the following in a separate terminal with the libraries installed.

```bash
llama-server -m /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 18774 --alias Qwen2.5-1.5B-Instruct-Q4_K_M \
  --threads 3 --threads-batch 3 -c 2048 --ubatch-size 128 --batch-size 256 \
  --parallel 1 --seed 0 -n 180
```

For this unauthenticated loopback server only, a placeholder satisfies the client key check. Use real credentials only with a provider you approve.

```bash
export ADVISOR_BASE_URL=http://127.0.0.1:18774/v1
export ADVISOR_MODEL=Qwen2.5-1.5B-Instruct-Q4_K_M
export ADVISOR_API_KEY=local-only-advisor-setting
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.protocol_validation.advisor_trials --out runs/frozen
```

Inspect `plan.json`, each response and the accepted YAMLs. The plan records the baseline and two primary prompts before the first request. `lock.json` records file hashes for replay. A rejected recommendation has a missing score. Preserve it and report the rejection. There is no automatic retry with a different prompt. Timing, numeric libraries and the inference engine can affect repeat calls. The archived responses allow offline repetition of the scoring stage.

### 2. Prepare the reference cells

Supply the original [MATR batches](../batteryml/preprocess/download.py) for 20170512, 20170630 and 20180412. This numerical study does not require the supplementary ZIP. Its cell IDs, cohort sizes and fallback counts are pinned to the reference files.

```bash
python -m scripts.protocol_validation.advisor_data --raw /data/MATR --out runs/matrices
```

This checks source identity and boundaries, extracts unscaled inputs and writes `dataset.npz` and `manifest.json`. Inspect the intervention results. A date or ID mismatch warrants checking the raw version. Do not adjust the split to improve scores.

### 3. Score frozen choices offline

```bash
python -m scripts.protocol_validation.advisor_compare \
  --data runs/matrices --frozen runs/frozen --out runs/comparison
python -m pytest -q tests/test_*advisor*.py
```

Optionally add `--soh-checks /path/to/soh_raw_checks.npz` to the comparison command for the exact audited [NP-03b](PROTOCOL_VALIDATION.md) matrix. The SOH comparison uses the same 5,570 training and 6,116 test observations, with a cell-disjoint split and no clipping. It estimates SOH from an observed cycle. It cannot establish forecasting before discharge.

### Interpret the output

* In `comparison.json`, read **primary** first. The target is total cycle life in cycles. The first two LLM choices use the standard ordering. Compare each against the original XGBoost configuration and the lowest training-only cross-validation MAE within the same menu. The default is the unchanged library configuration. The parameter study explicitly sets the seed and CPU thread count for reproducibility.
* Each candidate is fitted once on each of five folds and once on all 41 training cells. Split by cell, shuffle with seed 0, standardize features and log lifetime within each training fold, and pool out-of-fold absolute errors. Lowest error wins with ties broken by menu order. See `folds.csv` and `scores.json`. Methods selecting the same ID share a prediction vector.
* Compare cell-level results in `predictions.csv`. Negative MAE differences favor the selected configuration. Percentile intervals resample paired test cells 10,000 times with seed 0, conditional on the fitted models. The primary set has 21 fallback labels in 42 cells. All 40 secondary labels are fallback values. Secondary metrics measure agreement with the workflow labels.
* **observed** holds the original fit fixed and keeps the 21 measured primary crossings. **crossings_only_refit** refits the same choices on 21 observed training cells. Conditioning on a crossing can favor short-lived cells. Report each denominator.
* **order_sensitivity** repeats each prompt with reversed and rotated menus. Never substitute the best repeat for a primary result. **exploratory_shortlist_cv** is a post hoc analysis. It collects the distinct method selections across three orders and chooses by training CV. **exploratory_equal_budget** enumerates all equally sized subsets of the original menu and applies the same CV rule. It matches the number of candidates, excluding inference cost. This exploratory comparison does not establish a prospective benefit.
* The dataset prompts are planning examples. A valid ID alone does not establish fitness for the scientific endpoint. Check coverage and the intended split before changing the dataset.

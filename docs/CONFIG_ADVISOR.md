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

## Run the full paper suite

Load a project, prepare MATR and connect your model in **Settings → LLM Assistant**.
Open **Run Model → Configuration**, select **MATR → RUL prediction → xgb → matr_1.yaml → cpu**,
then expand **Compare default, LLM and Random Search**. Check the active model and
**Inspect both search spaces**. Click **Run full paper suite** once. Keep the page
open until the results appear. The controls under **Single comparison** apply only
to the separate custom run.

| Case | Presets to choose from | Candidate lists | Requests |
| --- | --- | --- | ---: |
| `xgb_fixed` | 4 XGBoost | Reused for seeds 0–9 | 1 |
| `xgb_refresh` | 4 XGBoost | New lists per seed | 10 |
| `method_fixed` | 9 across XGBoost, Ridge, PLSR and PCR | Reused for seeds 0–9 | 1 |
| `method_refresh` | The same 9 | New lists per seed | 10 |

A complete run makes **22 requests** to the current session's model. Provider charges
can apply. Each request asks for three distinct IDs and reasons. The random search
samples three different IDs uniformly without replacement. Each fixed random
shortlist uses seed 0, so it matches the random draw for seed 0 in the refreshed
case. Fixed and refreshed LLM requests are separate and may give identical replies.
Training seeds do not set the provider's sampling seed. Check both the requested
model and the model reported by the endpoint.

The app validates all replies before training. Each seed uses one set of five
training folds across all four cases. Each strategy picks the lowest pooled
out-of-fold MAE from its own shortlist. The BatteryML default remains fixed.
A preset appearing more than once within a seed shares the same validation fits
and final predictions. The app records all 40 sets of selections before evaluating
the 42 held-out cells. The 120 strategy results share a test set. Use the ten
paired differences within each case to describe variability across seeds.
The design gives no independent test population for each seed.

### Paper files

**Download tables (Excel)** saves the workbook directly. **Download paper suite ZIP**
includes the full record also saved at
`<project>/config_comparisons/matr_paper_<UTC>_<id>/paper_suite.zip`.

| File or directory | What to use it for |
| --- | --- |
| `tables/paper_tables.xlsx` | Two editable tables and eight sheets of source data |
| `tables/table_1.*`, `tables/table_2.*` | Paired MAE differences and wins, ties and losses, then MAE, RMSE, MAPE, R² and Acc@15 by strategy. CSV and LaTeX fragments. Load `graphicx` before including the TeX files. |
| `figures/figure_1.*` | Test MAE and paired LLM minus random MAE for all ten seeds, with mean and sample SD. Negative differences favor the LLM. |
| `figures/figure_2.*` | Counts of shortlist inclusion and final selection across seeds. A fixed shortlist contributes ten uses from one request. Both figures include editable SVG, vector PDF and 600 dpi PNG. |
| `source_data/` | Numeric CSVs including 120 strategy records, 240 candidate uses, counts, paired differences, and results limited to observed crossings |
| `methods_and_captions.md`, `suite.json`, `sha256.json` | English methods and figure legends, model and experiment metadata, and file checksums |
| Four case folders | Plans, splits, summaries, per-seed replies, YAML, fold assignments, training and test predictions and fitted parameters |

The three-of-four XGBoost lists must overlap by at least two presets. The
cross-model comparison allows a change of estimator family. Report the search
space and shortlist policy with each estimate. Check how many endpoint labels
were assigned by the fallback rule and examine the observed-only results.
Review replies and cell-level files before sharing the archive.

If the provider returns duplicate, incomplete or out-of-menu choices, or changes
the reported model, the run stops before training. Review `failure.json` and
the corresponding recommendation if present. No substitute choices are added.
A new click starts a new run and may incur provider charges. A failed experiment
does not yield a completed paper ZIP.

## Run a three-way comparison

**Prerequisites.** Load a project, connect an OpenAI-compatible model in **Settings → LLM Assistant**, and prepare MATR using BatteryML. Use only trusted, locally preprocessed files under `data/processed/MATR`. BatteryML reads Python pickles. An untrusted pickle can execute code.

1. Open **Run Model → Configuration**. Select **MATR → RUL prediction → xgb → matr_1.yaml** and **cpu**. The goal is to predict total cycle life from early features through source cycle 100. BatteryML's default XGBoost configuration stays fixed as the baseline.
2. Expand **Compare default, LLM and Random Search**. Check the connected model and the candidate table. Choose **XGBoost parameters** for four presets or **Method and configuration** for nine presets across XGBoost, Ridge, PLSR and PCR.
3. Set **Candidates per strategy** (K, default 3). The LLM recommends K distinct presets with a reason for each. Random Search samples K distinct presets uniformly without replacement from the same menu. Both lists may include the default.
4. Set **Seed** and **Number of seeds** (1–30). The app runs consecutive seeds from the starting value. The defaults run seeds 0 through 4 on the same 41 training and 42 test cells.
5. Choose whether to **Refresh both shortlists per seed**. Review the settings and click **Run three-way comparison** once. Stay on the page until the table appears. The separate **Get recommendation** button still gives advice only.
6. Use **Inspect shortlist for seed** to compare the drawn presets with the LLM recommendations and reasons for that seed. Click **Download comparison ZIP** to copy the results.

### Choose which variation to measure

| Refresh both shortlists per seed | Candidate generation | What can vary across seeds |
| --- | --- | --- |
| Off (default) | One request to the connected LLM and one random draw of K presets using the first seed. Reuse both lists throughout the run. | Training folds, randomized fits and the resulting winners |
| On | One fresh LLM request and one new random draw per seed | Candidate lists as well as folds, fits and winners |

Start with refresh off to assess how sensitive the results are to training variation for the chosen lists. Enable refresh to evaluate the whole selection process. Fresh requests can repeat earlier answers. A model-training seed does not guarantee a reproducible LLM reply.

With K = 1 each strategy has only one eligible winner. With K = 3 from four XGBoost presets, the lists must overlap by at least two. With K equal to the menu size, both strategies evaluate the full menu and must select the same winner. Equal K matches the number of candidates evaluated per strategy. Inference costs and fitting times can differ.

### How the comparison works

The app reads the trusted primary cells once. It verifies the reference YAML, cell identities, split sizes, disjoint sets and early-cycle inputs. The feature extractor sees the first 99 retained records after preprocessing drops source cycle 1. The native label annotator uses the full trajectory separately. The LLM receives task and catalog metadata only. The app collects all replies before training. It stops and records the failure if a reply contains duplicate, unknown or missing choices or if the reported model changes between requests.

For each seed, all candidates share the same shuffled five folds of the **training cells**. Each fit learns feature and log-lifetime scaling from its training fold alone. The app pools the 41 out-of-fold predictions and calculates MAE in cycles. Each strategy selects the lowest MAE within its own list. Ties go to the earlier preset in the fixed catalog order. Shared candidates reuse the same fits.

The app records the selections for every seed before scoring any test cells. It refits the baseline and both winners on all 41 training cells, fitting each distinct configuration once per seed. XGBoost uses one CPU thread. No test score feeds back into selection.

### Read the results

- **Mean and SD** summarize each strategy's per-seed metrics. The sample SD uses the number of seeds minus one in the denominator and is unavailable for a single seed. A deterministic baseline can have zero test SD even when its cross-validation MAE changes. Every seed reuses the same test cells, so this SD does not estimate uncertainty across independent test populations.
- **Paired MAE differences** subtract the default or Random Search MAE from LLM MAE within each seed. Negative values favor the LLM strategy. Check which configurations won before interpreting ties. Choose the menu and seed range before looking at test results.
- **Test metrics** use cycles for MAE and RMSE and percentages for MAPE and Acc@15. R² is undefined for a constant target. BatteryML uses the cycle after the last recorded one when an 80% crossing was never observed. Check the padding counts and observed-only scores. Restricting evaluation to observed crossings still leaves any padded training labels in the fit.

### What gets saved

Each click that passes preflight creates `<project>/config_comparisons/matr_<UTC>_<id>/`. A successful run contains a ZIP and its unpacked files. Review the model's rationales before sharing them.

| Top-level files | Contents |
| --- | --- |
| `plan.json`, `split.json` | Seeds, budget, ordered menu, versions, cell IDs, padding counts and input fingerprints |
| `summary.csv`, `paired_mae.csv` | Means and sample SDs by strategy, paired MAE differences and win, tie and loss counts |
| `metrics.csv`, `comparison.json` | Per-seed results and the combined report with selection frequencies in `choice_counts` |
| `sha256.json` | Checksums of the other ZIP members |

Multi-seed runs keep the following evidence in each `seed_<n>/` folder. A single-seed run keeps it at the top level.

| Per-seed files | Contents |
| --- | --- |
| `recommendation.json` | Prompt, redacted reply, requested and reported model, timestamps, preset IDs and reasons |
| `selection.json`, `folds.csv` | Candidate lists, training MAEs, winning IDs, fit arguments, fold membership and out-of-fold predictions |
| `default.yaml`, `llm.yaml`, `random_search.yaml` | Final presets for each strategy. For replay also apply the seed and thread settings in `selection.json`. |
| `fitted_parameters.json` | Fitted estimator settings, including resolved XGBoost defaults and boosting rounds |
| `predictions.csv`, `metrics.csv`, `comparison.json` | Aligned per-cell labels, padding flags and predictions, metrics by strategy and scores limited to observed crossings |

When both lists stay fixed, each seed folder contains a copy of the same recommendation record. Check `shortlist_source_seed` in each run and `llm_requests` in the plan to count actual requests.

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

# AQTP research starter: edge–cloud task partitioning

This repository is a runnable **research scaffold** for Adaptive QoS-Constrained Task
Partitioning (AQTP). It models a six-task smart-home workflow, enumerates task-level
edge/cloud placements, records outcomes, trains ML predictors, and screens placements.

## Important scope and assumptions

- **CASAS is the source of smart-environment sensor events**, not a ready-made dataset
  of agentic workflow outputs. You must define/annotate expected context, reasoning,
  and action outcomes for your selected CASAS deployment.
- The included `MockExecutor` is for testing the pipeline only. Its scores are
  synthetic and must never be reported as experimental findings.
- `AlbertAdapter` is deliberately an integration placeholder. The Albert API endpoint,
  authentication scheme, request body, and response parsing must be filled in from
  the current official Albert API documentation. No endpoint is guessed here.
- Laptop execution is an edge **emulator**; remote Albert inference is a cloud-service
  call. This is not a deployment on dedicated edge hardware.
- The first version is a contextual supervised-learning/chance-constrained approach,
  not reinforcement learning.

## 1. Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` only on your machine. Never commit API keys.

## 2. Run the end-to-end demo

```bash
python main.py demo
```

This creates a small synthetic demonstration dataset, trains baseline predictors,
and prints candidate placement recommendations. The demo is only a software smoke test.

## 3. Load CASAS events

Download a deployment from https://casas.wsu.edu/datasets/ and put the file(s) under
`datasets/raw/`. The generic loader accepts CSV or tab-separated text with columns
that can be mapped to timestamp, sensor, and value. See `config/data_mapping.yaml`.

```bash
python main.py inspect-casas --file datasets/raw/your_file.txt
```

The loader reports event counts and a basic session summary. It does not invent labels.
Create annotated workflow scenarios in `datasets/annotations/scenarios.csv` using
`datasets/annotations/scenarios_template.csv` as a starting point.

## 4. Generate an experimental run log

After implementing the workflow tasks and the Albert adapter, use:

```bash
python main.py collect --scenarios datasets/annotations/scenarios.csv --repeats 1
```

The starter collector uses `MockExecutor` unless you explicitly change the executor
construction in `aqtp/cli.py`. Replace it with a real local executor and configured
Albert adapter before collecting research data.

Each scenario is executed under all 2^6 = 64 placements by default. This can be
expensive. Start with a small pilot and a small, preselected placement subset.

## 5. Train predictors and screen placements

```bash
python main.py train --data results/observations.csv
python main.py recommend --data results/observations.csv --scenario-file datasets/annotations/scenarios.csv
```

The classifier's predicted probability is a **screening estimate**, not a statistical
QoS guarantee. A placement is not certified merely because the model predicts >= 0.95.

For a single fixed placement and a representative independent certification sample,
the one-sided 95% Clopper–Pearson lower confidence bound can be computed as:

```bash
python main.py certify --successes 59 --trials 59 --confidence 0.95
```

59/59 independent successes gives a one-sided 95% lower bound just above 0.95.
Repeated or near-identical scenarios may not be independent. Certification data must
be held out from model training and placement selection. If many placements are
selected using the same data, use a separate final certification set or adjust for
multiple comparisons. Re-certify when the workload distribution changes materially.

## 6. Research formulation

For placement vector `x` in `{edge, cloud}^6`, the target is:

- per-run workflow accuracy `A(x)` in [0, 1]
- QoS success `Y(x) = 1[A(x) >= 0.90]`
- requirement `P(A(x) >= 0.90 | scenario regime) >= 0.95`

The empirical certification target is a one-sided 95% lower confidence bound on the
success probability of at least 0.95. The objective among feasible certified placements
is to maximise expected workflow accuracy. The starter ML pipeline predicts expected
accuracy and QoS success probability; certification remains a separate statistical step.

## 7. Suggested experiment order

1. Validate sensor parsing and annotation protocol on one CASAS deployment.
2. Implement each workflow task with fixed prompts, model IDs, temperature, and output
   schemas. Record per-task outputs and correctness.
3. Test edge-only and cloud-only first; verify reproducibility and API cost.
4. Run a small pilot with 4–8 representative placements and a small scenario sample.
5. Expand the placement matrix only after estimating variance and API budget.
6. Split data by scenario/group into train, calibration, model-selection, and final
   certification partitions. Never randomly split repeated rows from the same scenario.
7. Compare edge-only, cloud-only, fixed hybrid, random, and AQTP. An offline oracle may
   be reported as an upper bound, not as a deployable baseline.

## Project structure

- `aqtp/workflow.py`: six-task DAG and placement enumeration
- `aqtp/data.py`: CASAS event loader and scenario reader
- `aqtp/execution.py`: executor interface, mock executor, Albert integration stub
- `aqtp/features.py`: placement/scenario features
- `aqtp/collection.py`: experiment collection
- `aqtp/models.py`: XGBoost regressors/classifiers and grouped splitting
- `aqtp/selection.py`: candidate screening
- `aqtp/certification.py`: exact binomial lower confidence bound
- `aqtp/cli.py`: command-line interface

## Dataset and annotation

CASAS source: https://casas.wsu.edu/datasets/

Keep raw data unchanged under `datasets/raw/`. Store derived data separately. The
scenario annotation template contains fields for a scenario ID, sensor window, expected
context, expected situation, expected action, and a group ID. Document annotation
guidelines and use independent annotators/adjudication where possible.

## Security

- `.env` is ignored by git.
- Do not place API keys in notebooks, source files, logs, or result CSVs.
- Check Albert's current official API docs before implementing `AlbertAdapter`.

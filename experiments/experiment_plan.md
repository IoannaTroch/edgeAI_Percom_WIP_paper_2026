# AQTP experiment plan

## Research question
How should a hybrid agentic workflow be partitioned over time across edge and cloud
to maximise end-to-end workflow accuracy while meeting a probabilistic QoS threshold?

## Fixed initial QoS definition
- Run-level workflow accuracy threshold: 0.90
- Required success probability: 0.95
- Statistical confidence for lower-bound certification: 0.95

These are three distinct quantities. The classifier's estimated probability is not the
same as a confidence bound on the true success probability.

## Baselines
1. Edge-only
2. Cloud-only
3. Fixed hybrid
4. Random feasible placement
5. AQTP adaptive placement
6. Offline best observed placement (oracle upper bound only)

## Primary outcomes
- Mean end-to-end workflow accuracy
- QoS satisfaction rate
- QoS violation rate
- One-sided exact lower confidence bound on success probability

## Secondary outcomes
- Per-task correctness
- CPU and memory usage on laptop
- Number of edge/cloud transitions
- Cloud invocation count/cost
- Execution time (record only; not the optimisation target in the first study)

## Design safeguards
- Split by home/scenario group, not random rows.
- Keep separate training, calibration, selection, and final certification data.
- Fix model versions, prompts, temperature, decoding settings, and evaluation rubric.
- Keep raw CASAS events immutable and preserve annotation provenance.
- Report API/model failures and missing observations; do not silently discard them.
- Repeat experiments across workload regimes and monitor distribution drift.
- Do not claim generalisation to all pervasive environments from one CASAS deployment.

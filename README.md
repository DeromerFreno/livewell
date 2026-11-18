# livewell

A perfused hepatocellular-carcinoma chip behaves like a small aquarium: a living
load sits inside a water loop whose chemistry drifts, and the only way to keep
the load on a chosen trajectory is to read the water continuously and adjust the
pumps. `livewell` is the control software for that loop. It reconstructs the
hidden remodeling state of the tumour microenvironment from a drifting
multimodal probe stream and steers perfusion, dissolved oxygen, and drug dosing
inside hard biological-safety limits, then correlates the resulting dynamics-aware
readout against documented organoid outcomes.

The package is laid out the way an aquarist keeps a system running:

| module | role |
| --- | --- |
| `reef` | the living plant - two-phase remodeling dynamics and the clean output map |
| `probes` | the in-situ sensor array - detection limits, multi-day drift, per-channel noise |
| `lens` | the Koopman observable dictionary and the lifted transition/identification |
| `sounding` | the moving-horizon estimator that reconstructs the latent state |
| `keeper` | the safety-constrained predictive controller and its hand-rolled QP |
| `pumps` | actuation, loop closure, and the hard safety set |
| `survey` | tracking, observability, and the clinical-correlation statistics |
| `hatchery` | the cohort container and the records loader for the access-controlled cohort |
| `cycling` | offline identification of the lift and the component-ablation sweep |
| `gear` | seeds, atomic checkpoints, logging, distributed wiring, configuration |
| `panel` | the command line |

## Filling the sump (installation)

```
python -m pip install -r requirements.txt
python -m pip install -e .
```

Conda:

```
conda env create -f environment.yml
conda activate livewell
python -m pip install -e .
```

Container:

```
docker build -t livewell .
docker run --gpus all livewell steer --config configs/experiment/main.yaml --seed 1
```

The pinned stack targets Python 3.8 with CUDA 11.7 and PyTorch 1.13.1; the
versions are fixed to keep the offline identification numerically repeatable.

## Water source (data)

There is no public training set. The matched clinical records that support the
clinical-correlation analysis are de-identified and are held under the access
terms of the governing ethics approval reported in the manuscript; they are not
redistributed here. Only the clinical-correlation step reads them, from your
access-controlled copy. `datasets.txt` lists the verified reference pages for the
three commercial cell lines named in the device characterization and records the
access terms.

This repository ships no cohort data. `panel correlate` reads the de-identified,
access-controlled cohort records from a file whose path you supply - either as
`--records PATH` or as `cohort.records` in the experiment configuration - and
exits non-zero with an explanatory message when none is given. The loader layout
is documented in `livewell/hatchery/cohort.py`. The required `patient_id` is a
flat list of nonempty de-identified strings aligned with the pair-level arrays;
all pairs from one patient must use the same key. It must come from the actual
access-controlled mapping, not be inferred from row order. The survival arrays
remain separately patient-level; this key is used for the pair-level bootstrap.

## Running the loop

Identify the lift offline (the heavy run; reduce it only through the
unit-test smoke profile):

```
python -m livewell.panel cycle --config configs/experiment/main.yaml --workdir runs
bash scripts/launch_cycle.sh configs/experiment/main.yaml runs
```

Steer a chip and compare against open-loop dosing:

```
python -m livewell.panel steer --config configs/experiment/main.yaml --seed 1
```

The command reports 100 times the mean of `abs(measured - setpoint) / setpoint`
over the five channels and all control steps. Each reference must be positive
and away from zero. The measurement is simulated sensor output. In particular,
the model's fifth output is negative hypoxia, not calibrated oxygen; the
simulation uses `1 - hypoxia` as a unit-baseline oxygen surrogate. This is a
model demonstration, not a reproduction of the clinical hardware or its
reported error. With the default configuration and seed 1 the model currently
gives approximately 76.34% open, 40.01% closed and 0.476 reduction.

To calculate this metric on measured long-form trajectories instead:

```
python -m scripts.tracking_from_csv /path/to/control_traces.csv
```

The CSV requires `run_id,arm,t_h,analyte,kind,value,unit`, with analytes IL6,
VEGF, TGFB1, TEER and O2 and kinds `measured` and `setpoint`. Each run needs
144 aligned time points at 0.5-hour spacing, matching channel units, and a
nonzero reference for every channel. The script returns per-run percentages;
the investigator must establish the records' provenance and pairing before
aggregating or drawing inferences.

Assemble the organoid clinical-correlation readout:

```
python -m livewell.panel correlate --config configs/experiment/main.yaml \
    --records /path/to/cohort_records.json
```

This step needs the de-identified, access-controlled cohort records, which are
not distributed with this repository, so the path is yours to supply. The command
prints AUROC, kappa and concordance point estimates and 95% patient-cluster
percentile intervals for both readouts, as well as the DeLong test, Cox fit and
lead-time summary. It draws `cohort.bootstrap` patients with replacement (2000
by default), includes all of each selected patient's pairs on every draw, and
uses `--seed` (default 0) for reproducibility. Single-class draws are excluded
from AUROC intervals; kappa draws whose expected agreement is one are excluded.
The output reports valid draw counts. The existing DeLong and McNemar tests
operate at pair level and do not account for patient clustering; they are not
patient-clustered tests. The Cox and lead-time intervals use their existing
methods and are not the patient bootstrap described above.

For a pair table with the local data package's `pairs.csv` column names, the
pair-level statistics and patient-cluster intervals can also be calculated
directly, without constructing a survival dataset:

```
python -m scripts.clinical_pairs_from_csv /path/to/pairs.csv --draws 2000 --seed 0
```

This maps `response_documented` to truth, `model_call` and `response_endpoint`
to calls, and `readout_dynamics` and `readout_endpoint` to scores; the scores
are assumed to increase with probability of response. Verify those semantics,
the de-identified patient keys and data provenance before interpreting results.

Sweep the component ablations:

```
python -m livewell.panel ablate --config configs/experiment/main.yaml --seed 1
```

These are model-plant ablations using the same simulated measurement metric;
they do not reproduce the manuscript's experimental ablation estimates.

Export the observable dictionary:

```
python -m livewell.panel export --config configs/experiment/main.yaml --out lift.onnx
```

## Power and plumbing budget (compute)

The offline identification in `configs/experiment/main.yaml` targets eight
A100-80GB devices in fp32 with a per-device batch of 4096 and gradient
accumulation of 4 - an effective batch of 131072. It runs for 4000 epochs at a
learning rate of 3e-6 with an 8000-step warmup. This is a multi-day run on the
full hardware; it is not meant to be shortened for reporting. The online
estimator and controller run on a single CPU at a per-step latency well under
the hours-scale biology they manage.

## Bench checks (tests)

```
pytest -q
ruff check .
mypy --strict livewell
```

The suite covers single-trajectory overfitting of the lift, the observability
property behind the estimator, optimality of the moving-horizon solve, hard
feasibility of every controller action, the closed-loop tracking margin, the
survival and concordance statistics, the lead-time summary, the rejection paths
of the cohort-records loader, and a two-step smoke of the offline
identification.

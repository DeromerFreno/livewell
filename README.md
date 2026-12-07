# livewell

`livewell` implements a computational demonstration of a liver tumour-on-chip
observer and controller. The biological plant, sensors, perfusion, oxygen and
drug inputs are represented in software. The package does not operate a physical
chip, collect sensor readings, or establish biological safety or clinical utility.

The default configuration runs in normalized units. A caller can supply sensor
calibration in a local experiment configuration and cohort records at analysis time.

## Modules

| Module | Role |
| --- | --- |
| `reef` | simulated remodelling dynamics and output map |
| `probes` | simulated sensor responses, drift and noise |
| `lens` | observable dictionary and lifted dynamics |
| `sounding` | moving-horizon estimator |
| `keeper` | predictive control and quadratic-program solver |
| `pumps` | simulated actuation, loop and input constraints |
| `survey` | tracking and statistical analysis |
| `hatchery` | caller-supplied simulation-cohort record loader |
| `cycling` | offline identification and ablation |
| `panel` | command-line interface |

## Installation

```sh
python -m pip install -r requirements.txt
python -m pip install -e .
```

The pinned environment targets Python 3.8, CUDA 11.7 and PyTorch 1.13.1.
The repository also contains `environment.yml` and a Dockerfile.

## Simulated control

```sh
python -m livewell.panel steer --config configs/experiment/main.yaml --seed 1
python -m livewell.panel ablate --config configs/experiment/main.yaml --seed 1
```

`steer` uses a five-coordinate affine demonstration by default. To use the
neural lift, train it offline and pass the resulting checkpoint to the controller.

```sh
python -m livewell.panel cycle --config configs/experiment/main.yaml --workdir runs
python -m livewell.panel steer --config configs/experiment/main.yaml --checkpoint runs/main.pt --seed 1
```

The tracking metric averages the absolute deviation from each positive channel
setpoint as a percentage, across the five simulated channels and control steps.
The eight zones share the affine output map in the manuscript's model definition.
For calibrated runs, set `probe.cytokine_scales`, `probe.teer_baseline` and
`probe.lod` in the experiment YAML. Each cytokine detection limit must use the
same units as its scale. The default uses unit cytokine and TEER scales, a zero
floor and zero drift. Oxygen uses the unit conversion in the model definition.

A caller-supplied `probe.retention_profile` is a list of elapsed-day and retained-
sensitivity pairs. The sensor interpolates from unit sensitivity at baseline,
holds the last supplied value thereafter and applies the curve to each zone.
With an empty profile, `probe.drift_per_day` controls a linear sensitivity loss.

The demo identifies its model on separate software-generated characterization
runs. Inputs vary across those runs and the fitted dynamics are frozen for
evaluation. The neural dictionary uses two linear layers with eight learned
outputs, concatenated with the four states. Its ridge penalty is 0.001.
The default reference is a constant illustrative vector. Supply a CSV with
one row per step and five normalized setpoints in IL-6, VEGF, TGF-beta1, TEER
and oxygen order to evaluate a specific trajectory.

```sh
python -m livewell.panel steer --reference reference.csv --trace paired.npz
```

Both arms start at the same state and receive the same process and sensor
draws. The archive includes time in hours, setpoints, measured and clean model
outputs, three commands and cumulative normalized input exposures for both
arms. Omitting the controller uses the same ramp-limited open-loop schedule.
Removing fusion suppresses the TGF-beta1 and TEER inputs to estimation in this
demo. The ablation sweep evaluates the six individual and three joint removals
with one frozen model. It accepts the same `--checkpoint` option as `steer`.
The three biological removals use coefficient changes in the simplified plant.
Use `--set horizon.adapt_noise=false` with the same seed and checkpoint for
the fixed-noise observer comparison.

The controller applies the configured uncertainty margins to command bounds
and the predicted TEER floor. It multiplies the hourly drug slew limit by the
control-step duration. The CLI reports applied input bounds, ADMM iteration-cap hits, unreachable
first-step TEER constraints and minimum realized model TEER separately. If the
first-step guard is unreachable, the simulation applies the admissible command
that maximizes predicted TEER in the default demonstration.

Calibrated runs can supply an independent `safety.viability_map` with four
`weights` in state order and an `offset`. The controller applies
`weights @ predicted_state + offset >= safety.viability_guard` at each
prediction step. The first command must satisfy both viability and TEER
when this map is supplied. The manuscript specifies the viability floor
but omits the map coefficients, so the default demonstration uses TEER alone.

The original trained weights, per-step references, paired run histories and
experimental calibration records are unavailable in this repository.

## Simulated cohort analysis

The manuscript describes simulated donors, organoid-outcome pairs and assigned
response labels. The cohort analysis requires an external records file. The
repository provides the loader and analysis routines.

`correlate` accepts a caller-supplied JSON object that explicitly declares
`"data_origin": "simulation"`. The field is a provenance declaration by the
caller, not independent verification. The schema is documented in
`livewell/hatchery/cohort.py`. The legacy field name `patient_id` represents a
simulated donor identifier: repeat it for every pair from the same simulated
donor. The remaining pair-level fields contain assigned labels, scores, calls
and simulated strata. Supply one survival row per donor after selecting the
earliest sample under the index therapy. Optional `survival_patient_id` values
allow the loader to check that every donor appears once. Legacy files without
these IDs are checked for row count only. Historical provenance is recorded in
`datasets.txt`.

```sh
python -m livewell.panel correlate --config configs/experiment/main.yaml \
    --records /path/to/simulation_records.json --seed 0
```

The output contains discrimination and agreement estimates, donor-cluster
percentile intervals, Cox and log-rank statistics, and pair-level DeLong and
McNemar statistics. The latter two tests do not adjust for donor clustering.
This working revision adds the paired AUROC difference to the earlier release
described in the manuscript. Each of 2,000 default draws samples donors with
replacement and retains all their labels and both scores. The interval uses the
2.5th and 97.5th percentiles of valid paired differences. The two-sided test
counts absolute null-centred differences at least as large as the absolute
observed difference, with one added to the numerator and denominator. This
tail convention is explicit here because the original bootstrap output and
test convention are unavailable. The report includes valid draw counts.
The Cox model uses Breslow ties, the supplied index-therapy group as its sole
covariate, and right censoring. Undefined statistics are serialized as null.

The separate CSV utility accepts simulated records only when explicitly marked:

```sh
python -m scripts.clinical_pairs_from_csv /path/to/simulated_pairs.csv --simulated --draws 2000 --seed 0
```

Its legacy CSV column names include `patient_id` and `response_documented`;
for this analysis they must contain simulated donor IDs and assigned labels.

## Tests

```sh
pytest -q
```

The tests exercise the numerical implementation and its data checks. Passing
them does not validate sensor hardware, physical cultures or clinical claims.

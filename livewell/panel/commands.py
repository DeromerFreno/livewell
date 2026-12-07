from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import torch
from cleo.commands.command import Command
from cleo.helpers import option

from livewell.cycling.ablation import ablation_sweep, evaluation_plant
from livewell.cycling.trainer import run_cycle
from livewell.gear.schema import ExperimentSpec
from livewell.gear.settings import build_experiment
from livewell.hatchery.cohort import load_cohort
from livewell.lens.affine import fit_affine_koopman
from livewell.lens.checkpoint import CheckpointModel
from livewell.lens.observables import KoopmanModel
from livewell.probes.array import SensorArray
from livewell.pumps.loop import ClosedLoop, LiftedModel
from livewell.reef.plant import Plant
from livewell.survey.report import assemble

_CONFIG = option(
    "config", None, "Experiment configuration file", flag=False, default="configs/experiment/main.yaml"
)
_SET = option("set", None, "Override as dotted.key=value", flag=False, multiple=True)


def _resolve(command: Command) -> ExperimentSpec:
    path = Path(str(command.option("config")))
    overrides = list(command.option("set") or [])
    return build_experiment(path, overrides)


class CycleCommand(Command):
    name = "cycle"
    description = "Identify the Koopman lift offline from chip state transitions"
    options = [
        _CONFIG,
        _SET,
        option("workdir", None, "Checkpoint directory", flag=False, default="runs"),
        option("steps", None, "Optimizer-step budget", flag=False, default=None),
    ]

    def handle(self) -> int:
        spec = _resolve(self)
        budget = self.option("steps")
        record = run_cycle(
            spec,
            Path(str(self.option("workdir"))),
            int(budget) if budget is not None else None,
        )
        self.line(f"steps={record.steps} final_loss={record.final:.6f} checkpoint={record.checkpoint}")
        return 0


class SteerCommand(Command):
    name = "steer"
    description = "Run the closed loop against open-loop dosing and report tracking error"
    options = [
        _CONFIG,
        _SET,
        option("seed", None, "Random seed", flag=False, default="1"),
        option("steps", None, "Loop steps (default: configured duration / time step)", flag=False, default=None),
        option("reference", None, "CSV of normalized setpoints, five columns, no header", flag=False, default=None),
        option("trace", None, "Write paired simulation trajectories to NPZ", flag=False, default=None),
        option("resistance", None, "Phenotype resistance", flag=False, default="0.6"),
        option("checkpoint", None, "Ridge-identified neural lift from cycle", flag=False, default=None),
    ]

    def handle(self) -> int:
        spec = _resolve(self)
        plant = Plant(spec.plant)
        sensors = SensorArray(spec.probe, spec.plant.n_output, spec.plant.dt_hours)
        checkpoint = self.option("checkpoint")
        model: LiftedModel
        if checkpoint is not None:
            model = CheckpointModel(spec, plant, Path(str(checkpoint)))
            self.line("model=neural checkpoint; results are a simulation demonstration")
        else:
            model = fit_affine_koopman(
                plant, spec.safety, float(str(self.option("resistance"))), np.random.default_rng(0)
            )
            self.line("model=affine demonstration (5 lifted coordinates); pass --checkpoint for neural lift")
        removals = frozenset(spec.ablate)
        plant = Plant(evaluation_plant(spec.plant, removals))
        loop = ClosedLoop(spec, plant, sensors, model, ablations=removals)
        report = loop.evaluate(
            resistance=float(str(self.option("resistance"))),
            seed=int(str(self.option("seed"))),
            steps=int(str(self.option("steps"))) if self.option("steps") is not None else None,
            reference=np.loadtxt(str(self.option("reference")), delimiter=",", ndmin=2)
            if self.option("reference") else None,
        )
        if self.option("trace"):
            with Path(str(self.option("trace"))).open("wb") as output:
                np.savez_compressed(
                    output, reference=report.reference,
                    time_h=(np.arange(len(report.reference)) + 1) * plant.dt,
                    open_measured=report.open_arm.measured, closed_measured=report.closed_arm.measured,
                    open_model_output=report.open_arm.model_outputs, closed_model_output=report.closed_arm.model_outputs,
                    open_inputs=report.open_arm.inputs, closed_inputs=report.closed_arm.inputs,
                    open_exposure=np.cumsum(report.open_arm.inputs, axis=0) * plant.dt,
                    closed_exposure=np.cumsum(report.closed_arm.inputs, axis=0) * plant.dt,
                )
        self.line(
            f"open_track={report.open_track:.2f} closed_track={report.closed_track:.2f} "
            f"reduction={report.reduction:.3f} input_bounds_met={report.feasible} "
            f"admm_cap_steps={report.closed_arm.cap_steps} "
            f"unreachable_teer_steps={report.closed_arm.unreachable_teer_steps} "
            f"min_model_teer={report.closed_arm.model_outputs[:, 3].min():.3f}"
        )
        return 0


class CorrelateCommand(Command):
    name = "correlate"
    description = "Analyze assigned labels in a simulated organoid cohort"
    options = [
        _CONFIG,
        _SET,
        option(
            "records",
            None,
            "Path to simulated cohort records JSON",
            flag=False,
            default=None,
        ),
        option("seed", None, "Simulated donor bootstrap random seed", flag=False, default="0"),
    ]

    def handle(self) -> int:
        spec = _resolve(self)
        configured = self.option("records") or spec.cohort.records
        if configured is None:
            self.line_error(
                "no simulated cohort records configured: pass --records PATH. "
                "Records are not distributed with this repository."
            )
            return 1
        path = Path(str(configured))
        if not path.is_file():
            self.line_error(
                f"simulated cohort records not found: {path}. "
                "Records are not distributed with this repository."
            )
            return 1
        report = assemble(
            load_cohort(path), bootstrap_draws=spec.cohort.bootstrap, seed=int(str(self.option("seed")))
        )
        self.line(json.dumps({"data_origin": "simulation", "metrics": report.as_dict()}, indent=2,
                             sort_keys=True, allow_nan=False))
        return 0


class AblateCommand(Command):
    name = "ablate"
    description = "Sweep component removals and report tracking error"
    options = [
        _CONFIG,
        _SET,
        option("seed", None, "Random seed", flag=False, default="1"),
        option("steps", None, "Loop steps", flag=False, default=None),
        option("checkpoint", None, "Frozen nominal neural lift from cycle", flag=False, default=None),
    ]

    def handle(self) -> int:
        spec = _resolve(self)
        plant = Plant(spec.plant)
        path = self.option("checkpoint")
        model = CheckpointModel(spec, plant, Path(str(path))) if path else None
        steps = int(str(self.option("steps"))) if self.option("steps") is not None else plant.horizon_steps()
        rows = ablation_sweep(spec, int(str(self.option("seed"))), steps, model)
        for row in rows:
            self.line(f"{row.name:18s} track={row.track_error:6.2f} reduction={row.reduction:.3f}")
        return 0


class ExportCommand(Command):
    name = "export"
    description = "Export the observable dictionary to ONNX"
    options = [
        _CONFIG,
        _SET,
        option("checkpoint", None, "Checkpoint to load", flag=False, default=None),
        option("out", None, "ONNX output path", flag=False, default="lift.onnx"),
    ]

    def handle(self) -> int:
        spec = _resolve(self)
        plant = Plant(spec.plant)
        ckpt = self.option("checkpoint")
        model = (CheckpointModel(spec, plant, Path(str(ckpt))).model if ckpt
                 else KoopmanModel(spec.lift, spec.plant, plant.output_matrix))
        model.eval()
        dummy = torch.zeros(1, spec.plant.n_state)
        torch.onnx.export(
            model.dictionary,
            (dummy,),
            str(self.option("out")),
            input_names=["state"],
            output_names=["observable"],
            dynamic_axes={"state": {0: "batch"}, "observable": {0: "batch"}},
            **({"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}),
        )
        self.line(f"wrote {self.option('out')}")
        return 0

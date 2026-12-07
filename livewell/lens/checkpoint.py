from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch

from livewell.gear.schema import ExperimentSpec
from livewell.lens.observables import KoopmanModel
from livewell.reef.plant import Plant

Array = npt.NDArray[np.float64]


class CheckpointModel:
    """NumPy interface to a fixed, offline-identified neural Koopman model."""

    def __init__(self, spec: ExperimentSpec, plant: Plant, path: Path) -> None:
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as exc:
            raise ValueError("unsupported checkpoint encoding; regenerate it with cycle") from exc
        if checkpoint.get("identification") != "ridge":
            raise ValueError("checkpoint lacks ridge identification; rerun cycle")
        config = (json.loads(checkpoint["config_json"]) if "config_json" in checkpoint else
                  {"lift": checkpoint.get("lift_spec"), "plant": checkpoint.get("plant_spec")})
        if config["lift"] is None or spec.lift.model_validate(config["lift"]) != spec.lift:
            raise ValueError("checkpoint lift configuration does not match")
        if config["plant"] != spec.plant.model_dump():
            raise ValueError("checkpoint plant configuration does not match")
        self.model = KoopmanModel(spec.lift, spec.plant, plant.output_matrix)
        weights = checkpoint["state"]
        if not torch.equal(weights["readout"], self.model.readout):
            raise ValueError("checkpoint sensor calibration does not match; regenerate it with cycle")
        self.model.load_state_dict(weights)
        self.model.eval()
        self.transition = self.model.transition.detach().numpy().astype(np.float64)
        self.control = self.model.control.detach().numpy().astype(np.float64)
        self.readout = self.model.readout.detach().numpy().astype(np.float64)
        self.select = self.model.select.detach().numpy().astype(np.float64)

    def lift(self, x: Array) -> Array:
        with torch.no_grad():
            return self.model.lift(torch.as_tensor(x, dtype=torch.float32)).numpy().astype(np.float64)

from __future__ import annotations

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
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint.get("identification") != "ridge":
            raise ValueError("checkpoint lacks ridge identification; rerun cycle")
        if not np.isclose(checkpoint.get("ridge", float("nan")), spec.lift.ridge):
            raise ValueError("checkpoint ridge does not match experiment configuration")
        if checkpoint.get("lift_spec") != spec.lift.model_dump():
            raise ValueError("checkpoint lift configuration does not match")
        if checkpoint.get("plant_spec") != spec.plant.model_dump():
            raise ValueError("checkpoint plant configuration does not match")
        self.model = KoopmanModel(spec.lift, spec.plant, plant.output_matrix)
        self.model.load_state_dict(checkpoint["state"])
        self.model.eval()
        self.transition = self.model.transition.detach().numpy().astype(np.float64)
        self.control = self.model.control.detach().numpy().astype(np.float64)
        self.readout = self.model.readout.detach().numpy().astype(np.float64)
        self.select = self.model.select.detach().numpy().astype(np.float64)

    def lift(self, x: Array) -> Array:
        with torch.no_grad():
            return self.model.lift(torch.as_tensor(x, dtype=torch.float32)).numpy().astype(np.float64)

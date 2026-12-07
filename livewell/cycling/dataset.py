from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch import Tensor

from livewell.gear.schema import ExperimentSpec
from livewell.pumps.safety import SafetySet
from livewell.reef.plant import Plant


def transition_tensors(spec: ExperimentSpec, seed: int, count: int) -> tuple[Tensor, Tensor, Tensor]:
    gen = np.random.default_rng(seed)
    plant = Plant(spec.plant)
    limits = SafetySet(spec.safety, plant.dt)
    low, high = limits.input_box(1)
    xs, us, nxt = plant.characterization_transitions(count, gen, low, high, limits.step_cap)
    return (
        torch.tensor(xs, dtype=torch.float32),
        torch.tensor(us, dtype=torch.float32),
        torch.tensor(nxt, dtype=torch.float32),
    )


class TransitionBank(torch.utils.data.Dataset[Tuple[Tensor, Tensor, Tensor]]):
    def __init__(self, x: Tensor, u: Tensor, x_next: Tensor) -> None:
        self.x = x
        self.u = u
        self.x_next = x_next

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.x[index], self.u[index], self.x_next[index]

from __future__ import annotations

from math import isfinite
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat, field_validator


class PlantSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    n_state: Literal[4] = 4
    n_input: Literal[3] = 3
    n_output: Literal[5] = 5
    dt_hours: float = Field(0.5, gt=0)
    horizon_hours: float = Field(72.0, gt=0)
    early_window_hours: float = 24.0
    hypoxia_floor: float = 0.008
    secretion_gain: float = 1.35
    stiffening_gain: float = 0.42
    barrier_decay: float = 0.27
    drug_efficacy: float = 0.6
    process_noise: float = 0.01


class ProbeSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    cytokine_scales: Tuple[PositiveFloat, PositiveFloat, PositiveFloat] = (1.0, 1.0, 1.0)
    lod: Tuple[NonNegativeFloat, NonNegativeFloat, NonNegativeFloat] = (0.0, 0.0, 0.0)
    teer_baseline: PositiveFloat = 1.0
    teer_resolution: Optional[PositiveFloat] = None
    oxygen_resolution: Optional[PositiveFloat] = None
    drift_per_day: NonNegativeFloat = 0.0
    retention_profile: Tuple[Tuple[float, float], ...] = ()
    measurement_noise: NonNegativeFloat = 0.02
    zone_count: int = Field(8, gt=0)

    @field_validator("retention_profile")
    @classmethod
    def check_retention_profile(cls, points: Tuple[Tuple[float, float], ...]) -> Tuple[Tuple[float, float], ...]:
        previous_day, previous_retention = 0.0, 1.0
        for day, retention in points:
            if not isfinite(day) or day <= previous_day or not 0 <= retention <= previous_retention:
                raise ValueError("calibration days must increase from zero and retention must decrease or stay level")
            previous_day, previous_retention = day, retention
        return points


class LiftSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    n_observable: int = 12
    hidden: Tuple[int, ...] = (64,)
    activation: Literal["tanh", "elu", "gelu"] = "tanh"
    ridge: float = 1.0e-3
    recon_weight: float = 1.0
    linear_weight: float = 1.0
    physics_weight: float = 0.5


class HorizonSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    estimation: int = Field(24, ge=2)
    control: int = Field(16, ge=1)
    arrival_weight: float = 4.0
    process_weight: float = 1.0
    physics_weight: float = 0.25
    noise_forget: float = 0.9
    adapt_noise: bool = True


class ViabilityMap(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    weights: Tuple[float, float, float, float]
    offset: float


class SafetySpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    shear_ceiling: float = 1.0
    oxygen_floor: float = 0.05
    oxygen_ceiling: float = 1.0
    drug_ceiling: float = 1.0
    drug_ramp_cap: float = 0.15
    viability_guard: float = 0.2
    viability_map: Optional[ViabilityMap] = None
    teer_guard: float = 0.60
    shear_margin_fraction: float = Field(0.10, ge=0, lt=1)
    oxygen_margin: float = Field(0.02, ge=0)
    drug_margin_fraction: float = Field(0.15, ge=0, lt=1)
    teer_margin_fraction: float = Field(0.08, ge=0, lt=1)
    track_weight: float = 1.0
    effort_weight: float = 0.05


class CohortSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Path to caller-supplied simulated cohort records consumed by
    # `panel correlate`. The records are not distributed with this repository;
    # supply a simulation records file here or with `--records`.
    records: Optional[str] = None
    # Analysis setting for the bootstrap confidence intervals, not a result.
    bootstrap: int = Field(2000, gt=0)


class TrainSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    epochs: int = 4000
    batch_size: int = 4096
    grad_accum: int = 4
    world_size: int = 8
    lr: float = 3.0e-6
    warmup_steps: int = 8000
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    precision: Literal["fp32", "tf32", "bf16"] = "fp32"
    amp: bool = False
    trajectories: int = 65536
    seed: int = 20240117
    log_every: int = 50
    ckpt_every: int = 500


class ExperimentSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = "main"
    device: Literal["cuda", "cpu"] = "cuda"
    plant: PlantSpec = Field(default_factory=PlantSpec)
    probe: ProbeSpec = Field(default_factory=ProbeSpec)
    lift: LiftSpec = Field(default_factory=LiftSpec)
    horizon: HorizonSpec = Field(default_factory=HorizonSpec)
    safety: SafetySpec = Field(default_factory=SafetySpec)
    cohort: CohortSpec = Field(default_factory=CohortSpec)
    train: TrainSpec = Field(default_factory=TrainSpec)
    ablate: Tuple[Literal["stiffness_gradient", "hypoxia_chamber", "tri_culture",
                          "multimodal_fusion", "koopman_mhe", "safety_mpc"], ...] = ()

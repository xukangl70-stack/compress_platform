from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass
class QuantizationSpec:
    """Uniform quantization spec shared by source/param/process/output stages."""

    enabled: bool = True
    bitwidth: int = 6
    signed: bool = True
    codebook: str = "symmetric"
    qmin: int = -31
    qmax: int = 31
    scale_strategy: str = "max_abs"
    granularity: str = "per_component"
    percentile: float = 0.999
    std_factor: float = 3.0
    mode_axis: int = -1
    round_mode: str = "round"
    clip_mode: str = "clip"
    dequant_mode: str = "scale"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QuantizationRuntimeConfig:
    """Top-level quantization runtime control used by task/method/reconstructor."""

    enabled: bool = False
    mode: str = "source_quant"
    input_quant: bool = True
    param_quant: bool = False
    process_requant: bool = False
    output_quant: bool = True
    requant_policy: str = "none"
    log_process: bool = True
    input_granularity: str = "per_component"
    param_granularity: str = "per_core"
    process_granularity: str = "per_component"
    output_granularity: str = "per_component"
    bitwidth: int = 6
    signed: bool = True
    codebook: str = "symmetric"
    qmin: int = -31
    qmax: int = 31
    scale_strategy: str = "max_abs"
    granularity: str = "per_component"
    percentile: float = 0.999
    std_factor: float = 3.0
    mode_axis: int = -1
    round_mode: str = "round"
    clip_mode: str = "clip"
    dequant_mode: str = "scale"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def build_spec(self, *, granularity: str | None = None) -> QuantizationSpec:
        spec = QuantizationSpec(
            enabled=bool(self.enabled),
            bitwidth=int(self.bitwidth),
            signed=bool(self.signed),
            codebook=str(self.codebook),
            qmin=int(self.qmin),
            qmax=int(self.qmax),
            scale_strategy=str(self.scale_strategy),
            granularity=str(granularity or self.granularity),
            percentile=float(self.percentile),
            std_factor=float(self.std_factor),
            mode_axis=int(self.mode_axis),
            round_mode=str(self.round_mode),
            clip_mode=str(self.clip_mode),
            dequant_mode=str(self.dequant_mode),
        )
        return spec


def merge_quant_config(
    base: Mapping[str, Any] | None,
    override: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Deep-merge quantization dictionaries."""

    merged: dict[str, Any] = deepcopy(dict(base or {}))
    for key, value in dict(override or {}).items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = merge_quant_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def runtime_config_from_mapping(mapping: Mapping[str, Any] | None) -> QuantizationRuntimeConfig:
    payload = dict(mapping or {})
    return QuantizationRuntimeConfig(**payload)


def spec_from_mapping(
    mapping: Mapping[str, Any] | None,
    *,
    granularity: str | None = None,
) -> QuantizationSpec:
    runtime = runtime_config_from_mapping(mapping)
    return runtime.build_spec(granularity=granularity)

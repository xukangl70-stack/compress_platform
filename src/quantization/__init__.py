from .config import (
    QuantizationRuntimeConfig,
    QuantizationSpec,
    merge_quant_config,
    runtime_config_from_mapping,
    spec_from_mapping,
)
from .process import (
    ContractionStep,
    RequantizationTrace,
    apply_requant_policy,
    contract_steps_with_hooks,
    contract_with_requantization,
    iter_contraction_steps,
    maybe_apply_process_requant,
)
from .quantizer import (
    ComplexUniformQuantizer,
    QuantizationResult,
    dequantize_tensor,
    quantize_tensor,
    requantize_tensor,
)
from .source import SourceQuantResult, maybe_apply_source_quant
from .storage import ParamStorageQuantResult, quantize_param_storage


def build_quantizer(spec: QuantizationSpec) -> ComplexUniformQuantizer:
    """Create a quantizer without exposing implementation details to callers."""
    return ComplexUniformQuantizer(spec)

__all__ = [
    "ComplexUniformQuantizer",
    "ContractionStep",
    "ParamStorageQuantResult",
    "QuantizationResult",
    "QuantizationRuntimeConfig",
    "QuantizationSpec",
    "RequantizationTrace",
    "SourceQuantResult",
    "apply_requant_policy",
    "build_quantizer",
    "contract_steps_with_hooks",
    "contract_with_requantization",
    "dequantize_tensor",
    "iter_contraction_steps",
    "maybe_apply_process_requant",
    "maybe_apply_source_quant",
    "merge_quant_config",
    "quantize_tensor",
    "quantize_param_storage",
    "requantize_tensor",
    "runtime_config_from_mapping",
    "spec_from_mapping",
]

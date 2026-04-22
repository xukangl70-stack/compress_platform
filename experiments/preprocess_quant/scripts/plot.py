from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import SimulinkData
from src.data.base import quantize_dense_array
from src.metrics import val_NMSE_dense


DATA_CFG = {
    "path": "data/5GNR_CDLC_Cell0_256T4R_16UE_15kHzSCS_363nsDS.mat",
    "cache_path": "data/preprocessed_tensors.npz",
    "use_cache": True,
    "num_users": 16,
    "num_tx": 256,
    "num_rx": 4,
    "num_subc": 816,
    "num_time": 8,
    "subc_per_rbg": 48,
    "num_sum": 12,
    "num_streams": 4,
    "alpha": 1e-9,
}


def _pick_font() -> str | None:
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return None


def _quant_cfg_for_bitwidth(bitwidth: int) -> dict[str, int | bool]:
    return {
        "quant_enabled": True,
        "quant_bitwidth": bitwidth,
    }


def _compute_curve(tensor_name: str, bitwidths: list[int]) -> list[float]:
    dataset = SimulinkData(tensor_name=tensor_name, **DATA_CFG)
    ref = np.asarray(dataset.get(split="eval").dense)
    values: list[float] = []
    for bitwidth in bitwidths:
        quant = quantize_dense_array(ref, _quant_cfg_for_bitwidth(bitwidth))
        nmse = val_NMSE_dense(ref, quant)
        values.append(float(10.0 * np.log10(nmse)))
    return values


def _style_plot() -> None:
    font_name = _pick_font()
    if font_name:
        plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "#fcfbf7"
    plt.rcParams["axes.facecolor"] = "#fcfbf7"
    plt.rcParams["savefig.facecolor"] = "#fcfbf7"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"


def build_figure(bitwidths: list[int], channel_nmse_db: list[float], weights_nmse_db: list[float], output_path: Path) -> None:
    _style_plot()

    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=180)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.96, bottom=0.16)

    ax.plot(
        bitwidths,
        channel_nmse_db,
        color="#1d4ed8",
        linewidth=2.8,
        marker="o",
        markersize=7,
        markerfacecolor="#eff6ff",
        markeredgewidth=1.2,
        label="信道张量",
        zorder=3,
    )
    ax.plot(
        bitwidths,
        weights_nmse_db,
        color="#b45309",
        linewidth=2.8,
        marker="D",
        markersize=6.5,
        markerfacecolor="#fff7ed",
        markeredgewidth=1.2,
        label="权值张量",
        zorder=3,
    )

    ax.set_xlabel("比特数 / bit", fontsize=12.5, color="#1c1917", labelpad=8)
    ax.set_ylabel("量化误差 / NMSE(dB)", fontsize=12.5, color="#1c1917", labelpad=8)
    ax.set_xticks(bitwidths)
    ax.set_xlim(min(bitwidths) - 0.2, max(bitwidths) + 0.2)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.85, color="#d6d3d1", alpha=0.9)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.55, color="#e7e5e4", alpha=0.75)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#a8a29e")
        ax.spines[spine].set_linewidth(0.95)

    ax.tick_params(axis="both", labelsize=10.5, colors="#44403c")
    legend = ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="#fcfbf7",
        edgecolor="#d6d3d1",
        fontsize=10.5,
    )
    legend.get_frame().set_linewidth(0.9)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_all_formats(bitwidths: list[int], channel_nmse_db: list[float], weights_nmse_db: list[float], output_path: Path) -> list[Path]:
    targets = [
        output_path.with_suffix(".png"),
        output_path.with_suffix(".pdf"),
        output_path.with_suffix(".svg"),
    ]
    for target in targets:
        build_figure(bitwidths, channel_nmse_db, weights_nmse_db, target)
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot quantization error versus bitwidth.")
    parser.add_argument("--min-bit", type=int, default=4, help="Minimum bitwidth to evaluate.")
    parser.add_argument("--max-bit", type=int, default=9, help="Maximum bitwidth to evaluate.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/preprocess_quant/artifacts/figures/quantization_error_vs_bitwidth"),
        help="Output image path.",
    )
    args = parser.parse_args()

    if args.min_bit < 2:
        raise ValueError("min-bit must be >= 2 for signed symmetric quantization.")
    if args.max_bit < args.min_bit:
        raise ValueError("max-bit must be >= min-bit.")

    bitwidths = list(range(args.min_bit, args.max_bit + 1))
    channel_nmse_db = _compute_curve("channel", bitwidths)
    weights_nmse_db = _compute_curve("weights", bitwidths)
    saved_files = save_all_formats(bitwidths, channel_nmse_db, weights_nmse_db, args.output)

    print("bitwidths:", bitwidths)
    print("channel_nmse_db:", [round(v, 4) for v in channel_nmse_db])
    print("weights_nmse_db:", [round(v, 4) for v in weights_nmse_db])
    print("saved_to:", [str(p) for p in saved_files])


if __name__ == "__main__":
    main()


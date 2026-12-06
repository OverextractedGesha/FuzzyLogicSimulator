"""Matplotlib visualizations for the Mamdani Fuzzy Logic AC Fan Speed Controller.

Uses the object-oriented Figure API (no global pyplot state) so figures render
cleanly in both headless CLI exports and Streamlit reruns.
"""

from __future__ import annotations

import io
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from fuzzy_ac import (
    FAN_SPEED_TERMS,
    HUMIDITY_TERMS,
    TEMP_TERMS,
    InferenceResult,
    sample_humidity_curves,
    sample_temp_curves,
)

# Color palette matching Assignment.pdf Figures 1 & 2
TERM_COLORS: dict[str, str] = {
    "T_Low": "#1f77b4",
    "T_Medium": "#ff7f0e",
    "T_High": "#2ca02c",
    "H_Low": "#1f77b4",
    "H_Medium": "#ff7f0e",
    "H_High": "#2ca02c",
    "FS_Slow": "#1f77b4",
    "FS_Medium": "#ff7f0e",
    "FS_Fast": "#2ca02c",
}

ACCENT_RED = "#d62728"
SLATE_TEXT = "#1f2328"
GRID_COLOR = "#d0d7de"


def _style_axis(ax, title: str, xlabel: str, ylabel: str = "μ value", xlim=None) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold", color=SLATE_TEXT, pad=8)
    ax.set_xlabel(xlabel, fontsize=9.5, color=SLATE_TEXT)
    ax.set_ylabel(ylabel, fontsize=9.5, color=SLATE_TEXT)
    ax.set_ylim(-0.02, 1.08)
    if xlim is not None:
        ax.set_xlim(xlim)
    ax.grid(True, linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_membership_functions(result: InferenceResult) -> Figure:
    """Plot IMF Temperature, IMF Humidity (with crisp input markers), and OMF Fan Speed."""
    fig = Figure(figsize=(14, 4.4), dpi=150)
    axes = fig.subplots(1, 3)

    # 1. IMF Temperature
    ax_t = axes[0]
    t_xs, t_curves = sample_temp_curves()
    for term in TEMP_TERMS:
        ax_t.plot(t_xs, t_curves[term], label=term, color=TERM_COLORS[term], linewidth=2.2)
    ax_t.axvline(result.temp, color=ACCENT_RED, linestyle="--", linewidth=1.4, label=f"Input = {result.temp:.1f}°C")
    for term, mu in result.temp_mf.items():
        if mu > 0.0:
            ax_t.scatter([result.temp], [mu], color=TERM_COLORS[term], edgecolor="white", s=45, zorder=5)
            ax_t.annotate(
                f"{term}: {mu:.2f}",
                xy=(result.temp, mu),
                xytext=(6, 6 if term == "T_High" else -14),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color=TERM_COLORS[term],
            )
    _style_axis(ax_t, "IMF Temperature", "Temperature (°C)", xlim=(0, 50))
    ax_t.legend(loc="center right", fontsize=8, frameon=True)

    # 2. IMF Humidity
    ax_h = axes[1]
    h_xs, h_curves = sample_humidity_curves()
    for term in HUMIDITY_TERMS:
        ax_h.plot(h_xs, h_curves[term], label=term, color=TERM_COLORS[term], linewidth=2.2)
    ax_h.axvline(result.humidity, color=ACCENT_RED, linestyle="--", linewidth=1.4, label=f"Input = {result.humidity:.1f}%")
    for term, mu in result.humidity_mf.items():
        if mu > 0.0:
            ax_h.scatter([result.humidity], [mu], color=TERM_COLORS[term], edgecolor="white", s=45, zorder=5)
            ax_h.annotate(
                f"{term}: {mu:.2f}",
                xy=(result.humidity, mu),
                xytext=(6, 6 if term == "H_Medium" else -14),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color=TERM_COLORS[term],
            )
    _style_axis(ax_h, "IMF Humidity", "Humidity (%)", xlim=(0, 100))
    ax_h.legend(loc="center right", fontsize=8, frameon=True)

    # 3. OMF Fan Speed
    ax_o = axes[2]
    for term in FAN_SPEED_TERMS:
        ax_o.plot(result.z, result.omf_curves[term], label=term, color=TERM_COLORS[term], linewidth=2.2)
    _style_axis(ax_o, "OMF Fan Speed", "Fan Speed", xlim=(0.0, 3.0))
    ax_o.legend(loc="center right", fontsize=8, frameon=True)

    fig.tight_layout(pad=1.6)
    return fig


def plot_mamdani_inference(result: InferenceResult) -> Figure:
    """Graphical representation of the Mamdani max-min inference process."""
    active = result.active_rules
    n_rules = max(len(active), 1)

    t_xs, t_curves = sample_temp_curves()
    h_xs, h_curves = sample_humidity_curves()

    fig = Figure(figsize=(13.5, 2.5 * n_rules + 3.2), dpi=150)
    gs = fig.add_gridspec(n_rules + 1, 3, height_ratios=[1.0] * n_rules + [1.25], hspace=0.48, wspace=0.28)

    for idx, rule in enumerate(active):
        # Col 0: Temperature antecedent
        ax0 = fig.add_subplot(gs[idx, 0])
        c_t = TERM_COLORS[rule.temp_term]
        ax0.plot(t_xs, t_curves[rule.temp_term], color=c_t, linewidth=2.0)
        ax0.axvline(result.temp, color=ACCENT_RED, linestyle="--", linewidth=1.2)
        ax0.hlines(rule.temp_degree, 0.0, result.temp, color=c_t, linestyle=":", linewidth=1.3)
        ax0.scatter([result.temp], [rule.temp_degree], color=c_t, edgecolor="white", s=40, zorder=5)
        _style_axis(
            ax0,
            f"{rule.rule_id}: {rule.temp_term} (μ={rule.temp_degree:.2f})",
            "Temperature (°C)" if idx == n_rules - 1 else "",
            xlim=(0, 50),
        )

        # Col 1: Humidity antecedent
        ax1 = fig.add_subplot(gs[idx, 1])
        c_h = TERM_COLORS[rule.humidity_term]
        ax1.plot(h_xs, h_curves[rule.humidity_term], color=c_h, linewidth=2.0)
        ax1.axvline(result.humidity, color=ACCENT_RED, linestyle="--", linewidth=1.2)
        ax1.hlines(rule.humidity_degree, 0.0, result.humidity, color=c_h, linestyle=":", linewidth=1.3)
        ax1.scatter([result.humidity], [rule.humidity_degree], color=c_h, edgecolor="white", s=40, zorder=5)
        _style_axis(
            ax1,
            f"AND {rule.humidity_term} (μ={rule.humidity_degree:.2f})",
            "Humidity (%)" if idx == n_rules - 1 else "",
            ylabel="",
            xlim=(0, 100),
        )

        # Col 2: Clipped consequent (MIN)
        ax2 = fig.add_subplot(gs[idx, 2])
        c_o = TERM_COLORS[rule.output_term]
        base_curve = result.omf_curves[rule.output_term]
        clipped = [min(rule.firing_strength, mu) for mu in base_curve]
        ax2.plot(result.z, base_curve, color=c_o, linewidth=1.4, linestyle="--", alpha=0.55)
        ax2.fill_between(result.z, 0.0, clipped, color=c_o, alpha=0.35)
        ax2.plot(result.z, clipped, color=c_o, linewidth=2.0)
        ax2.axhline(rule.firing_strength, color=c_o, linestyle=":", linewidth=1.1)
        _style_axis(
            ax2,
            f"THEN {rule.output_term} (α = min = {rule.firing_strength:.2f})",
            "Fan Speed" if idx == n_rules - 1 else "",
            ylabel="",
            xlim=(0.0, 3.0),
        )

    # Bottom row spanning all 3 columns: Aggregated output + Centroid
    ax_agg = fig.add_subplot(gs[n_rules, :])
    for term in FAN_SPEED_TERMS:
        ax_agg.plot(
            result.z,
            result.omf_curves[term],
            color=TERM_COLORS[term],
            linestyle="--",
            linewidth=1.1,
            alpha=0.45,
            label=f"{term} (α={result.aggregated_levels[term]:.2f})",
        )
    ax_agg.fill_between(result.z, 0.0, result.mu_agg, color="#1f77b4", alpha=0.25, label="Aggregated (MAX)")
    ax_agg.plot(result.z, result.mu_agg, color="#0b3d91", linewidth=2.4)
    ax_agg.axvline(
        result.fan_speed,
        color=ACCENT_RED,
        linestyle="--",
        linewidth=2.0,
        label=f"Centroid z* = {result.fan_speed:.4f}",
    )
    ax_agg.scatter([result.fan_speed], [0.0], color=ACCENT_RED, s=55, zorder=6)
    _style_axis(
        ax_agg,
        f"Aggregated Output & Centroid Defuzzification (Temp={result.temp:.1f}°C, Humidity={result.humidity:.1f}% → Fan Speed = {result.fan_speed:.4f})",
        "Fan Speed",
        xlim=(0.0, 3.0),
    )
    ax_agg.legend(loc="upper left", fontsize=8.5, ncol=3, frameon=True)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.06)
    return fig


def plot_defuzzification(result: InferenceResult) -> Figure:
    """Detailed plot of the aggregated OMF and Centroid defuzzification."""
    fig = Figure(figsize=(9.5, 4.8), dpi=150)
    ax = fig.subplots(1, 1)

    for term in FAN_SPEED_TERMS:
        ax.plot(
            result.z,
            result.omf_curves[term],
            color=TERM_COLORS[term],
            linestyle="--",
            linewidth=1.3,
            alpha=0.45,
            label=f"{term} OMF",
        )
        level = result.aggregated_levels[term]
        if level > 0.0:
            ax.plot(
                result.z,
                result.clipped_curves[term],
                color=TERM_COLORS[term],
                linewidth=1.8,
                alpha=0.9,
                label=f"{term} clipped (α={level:.2f})",
            )

    ax.fill_between(result.z, 0.0, result.mu_agg, color="#1f77b4", alpha=0.22, label="Aggregated Area (MAX)")
    ax.plot(result.z, result.mu_agg, color="#0b3d91", linewidth=2.5, label="Aggregated Envelope μ_agg(z)")

    ax.axvline(
        result.fan_speed,
        color=ACCENT_RED,
        linestyle="--",
        linewidth=2.2,
        label=f"Centroid z* = {result.fan_speed:.4f}",
    )
    ax.annotate(
        f"Centroid z* = {result.fan_speed:.4f}\nArea = {result.area:.4f}\nMoment = {result.first_moment:.4f}",
        xy=(result.fan_speed, 0.55),
        xytext=(14, 0),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color=SLATE_TEXT,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#ffffff", "edgecolor": ACCENT_RED, "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": ACCENT_RED, "lw": 1.4},
    )

    _style_axis(
        ax,
        f"Centroid Defuzzification — Fan Speed Output (Temp={result.temp:.1f}°C, Humidity={result.humidity:.1f}%)",
        "Fan Speed (z)",
        xlim=(0.0, 3.0),
    )
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)
    fig.tight_layout(pad=1.4)
    return fig


def figure_to_png_bytes(fig: Figure) -> bytes:
    """Render a Matplotlib Figure to PNG bytes without touching pyplot."""
    buf = io.BytesIO()
    FigureCanvasAgg(fig).print_png(buf)
    return buf.getvalue()


def save_all_plots(result: InferenceResult, out_dir: str | Path = "output") -> dict[str, Path]:
    """Save all three assignment figures as PNGs in `out_dir`."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    outputs = {
        "membership_functions": (target / "membership_functions.png", plot_membership_functions(result)),
        "mamdani_inference": (target / "mamdani_inference.png", plot_mamdani_inference(result)),
        "defuzzification": (target / "defuzzification.png", plot_defuzzification(result)),
    }
    saved: dict[str, Path] = {}
    for key, (path, fig) in outputs.items():
        path.write_bytes(figure_to_png_bytes(fig))
        saved[key] = path
    return saved

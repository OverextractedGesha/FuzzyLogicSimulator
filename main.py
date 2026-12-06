"""CLI entrypoint for the Mamdani Fuzzy Logic AC Fan Speed Controller."""

from __future__ import annotations

import argparse
from pathlib import Path

from fuzzy_ac import InferenceResult, evaluate_flc
from plotting import save_all_plots


def format_report(result: InferenceResult) -> str:
    lines: list[str] = [
        "=" * 66,
        "MAMDANI FUZZY LOGIC CONTROLLER — AC FAN SPEED (FROM SCRATCH)",
        "=" * 66,
        f"Inputs: Temperature = {result.temp:.2f} °C | Humidity = {result.humidity:.2f} %",
        "",
        "1. Fuzzification (IMF)",
        "-" * 66,
        "  Temperature : "
        + "  |  ".join(f"{k} = {v:.4f}" for k, v in result.temp_mf.items()),
        "  Humidity    : "
        + "  |  ".join(f"{k} = {v:.4f}" for k, v in result.humidity_mf.items()),
        "",
        "2. Rule Evaluation (Mamdani MIN)",
        "-" * 66,
    ]
    for r in result.rules:
        status = "ACTIVE" if r.firing_strength > 0.0 else "      "
        lines.append(
            f"  {r.rule_id} [{status}] IF {r.temp_term:<8} ({r.temp_degree:.4f}) "
            f"AND {r.humidity_term:<8} ({r.humidity_degree:.4f}) "
            f"THEN {r.output_term:<9} -> α = {r.firing_strength:.4f}"
        )

    lines.extend(
        [
            "",
            "3. Aggregation (Mamdani MAX)",
            "-" * 66,
            "  " + "  |  ".join(f"{k} = {v:.4f}" for k, v in result.aggregated_levels.items()),
            "",
            "4. Defuzzification (Centroid / Center of Gravity)",
            "-" * 66,
            f"  Area  ∫ μ_agg(z) dz     = {result.area:.6f}",
            f"  Moment ∫ z·μ_agg(z) dz  = {result.first_moment:.6f}",
            f"  Centroid Fan Speed (z*) = {result.fan_speed:.6f}",
            "=" * 66,
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mamdani Fuzzy Logic AC Fan Speed Controller (from scratch)."
    )
    parser.add_argument("--temp", type=float, default=32.9, help="Room temperature in °C (0-50).")
    parser.add_argument("--humidity", type=float, default=64.0, help="Room humidity in %% (0-100).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output"),
        help="Directory to save membership, inference, and defuzzification PNG plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_flc(temp=args.temp, humidity=args.humidity)
    print(format_report(result))

    saved = save_all_plots(result, out_dir=args.out_dir)
    print("\nSaved plots:")
    for name, path in saved.items():
        print(f"  - {name}: {path.resolve()}")


if __name__ == "__main__":
    main()

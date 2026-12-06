"""TDD test suite for the from-scratch Mamdani Fuzzy Logic AC Fan Speed Controller."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import fuzzy_ac  # noqa: E402
import plotting  # noqa: E402


def test_fuzzy_ac_uses_zero_third_party_libraries() -> None:
    """fuzzy_ac.py calculation code must use Python standard library only."""
    source = (PROJECT_ROOT / "fuzzy_ac.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    stdlib = sys.stdlib_module_names
    imported_roots: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    third_party = imported_roots - stdlib
    assert third_party == set(), f"Non-stdlib imports found in fuzzy_ac.py: {third_party}"


class TestMembershipFunctions:
    def test_trimf_boundaries_and_slopes(self) -> None:
        assert fuzzy_ac.trimf(10.0, 15.0, 25.0, 35.0) == 0.0
        assert fuzzy_ac.trimf(15.0, 15.0, 25.0, 35.0) == 0.0
        assert fuzzy_ac.trimf(20.0, 15.0, 25.0, 35.0) == pytest.approx(0.5)
        assert fuzzy_ac.trimf(25.0, 15.0, 25.0, 35.0) == 1.0
        assert fuzzy_ac.trimf(32.9, 15.0, 25.0, 35.0) == pytest.approx(0.21)
        assert fuzzy_ac.trimf(35.0, 15.0, 25.0, 35.0) == 0.0
        assert fuzzy_ac.trimf(40.0, 15.0, 25.0, 35.0) == 0.0

    def test_trapmf_left_shoulder(self) -> None:
        assert fuzzy_ac.trapmf(0.0, 0.0, 0.0, 10.0, 20.0) == 1.0
        assert fuzzy_ac.trapmf(10.0, 0.0, 0.0, 10.0, 20.0) == 1.0
        assert fuzzy_ac.trapmf(15.0, 0.0, 0.0, 10.0, 20.0) == pytest.approx(0.5)
        assert fuzzy_ac.trapmf(20.0, 0.0, 0.0, 10.0, 20.0) == 0.0
        assert fuzzy_ac.trapmf(25.0, 0.0, 0.0, 10.0, 20.0) == 0.0

    def test_trapmf_right_shoulder(self) -> None:
        assert fuzzy_ac.trapmf(25.0, 30.0, 40.0, 50.0, 50.0) == 0.0
        assert fuzzy_ac.trapmf(30.0, 30.0, 40.0, 50.0, 50.0) == 0.0
        assert fuzzy_ac.trapmf(32.9, 30.0, 40.0, 50.0, 50.0) == pytest.approx(0.29)
        assert fuzzy_ac.trapmf(40.0, 30.0, 40.0, 50.0, 50.0) == 1.0
        assert fuzzy_ac.trapmf(50.0, 30.0, 40.0, 50.0, 50.0) == 1.0


class TestAssignmentCase:
    """Exact verification for Assignment.pdf: Temperature = 32.9°C, Humidity = 64%."""

    def test_fuzzification(self) -> None:
        res = fuzzy_ac.evaluate_flc(temp=32.9, humidity=64.0)
        assert res.temp_mf["T_Low"] == pytest.approx(0.0)
        assert res.temp_mf["T_Medium"] == pytest.approx(0.21)
        assert res.temp_mf["T_High"] == pytest.approx(0.29)

        assert res.humidity_mf["H_Low"] == pytest.approx(0.0)
        assert res.humidity_mf["H_Medium"] == pytest.approx(0.30)
        assert res.humidity_mf["H_High"] == pytest.approx(0.20)

    def test_rule_evaluation(self) -> None:
        res = fuzzy_ac.evaluate_flc(temp=32.9, humidity=64.0)
        assert len(res.rules) == 9
        by_id = {r.rule_id: r for r in res.rules}

        expected_active = {
            "R5": ("T_Medium", "H_Medium", "FS_Medium", 0.21),
            "R6": ("T_Medium", "H_High", "FS_Fast", 0.20),
            "R8": ("T_High", "H_Medium", "FS_Fast", 0.29),
            "R9": ("T_High", "H_High", "FS_Fast", 0.20),
        }
        for rid, r in by_id.items():
            if rid in expected_active:
                t_term, h_term, fs_term, alpha = expected_active[rid]
                assert (r.temp_term, r.humidity_term, r.output_term) == (t_term, h_term, fs_term)
                assert r.firing_strength == pytest.approx(alpha)
            else:
                assert r.firing_strength == pytest.approx(0.0)

    def test_aggregation(self) -> None:
        res = fuzzy_ac.evaluate_flc(temp=32.9, humidity=64.0)
        assert res.aggregated_levels["FS_Slow"] == pytest.approx(0.0)
        assert res.aggregated_levels["FS_Medium"] == pytest.approx(0.21)
        assert res.aggregated_levels["FS_Fast"] == pytest.approx(0.29)

    def test_centroid_matches_exact_analytical_integral(self) -> None:
        """Compare pure-Python trapezoidal centroid against closed-form piecewise integral."""
        res = fuzzy_ac.evaluate_flc(temp=32.9, humidity=64.0, n_points=3001)

        # Analytical piecewise integration of max(min(0.21, FS_Med(z)), min(0.29, FS_Fast(z))):
        # Seg 1 [1.000, 1.105]: 2z - 2  (triangle)
        # Seg 2 [1.105, 1.605]: 0.21    (rectangle)
        # Seg 3 [1.605, 1.645]: 2z - 3  (trapezoid)
        # Seg 4 [1.645, 3.000]: 0.29    (rectangle)
        a1 = 0.5 * 0.105 * 0.21
        m1 = a1 * (1.0 + (2.0 / 3.0) * 0.105)

        a2 = (1.605 - 1.105) * 0.21
        m2 = a2 * (0.5 * (1.105 + 1.605))

        def int_z_lin(z: float, slope: float, intercept: float) -> float:
            return (slope / 3.0) * (z**3) + (intercept / 2.0) * (z**2)

        a3 = 0.5 * (0.21 + 0.29) * (1.645 - 1.605)
        m3 = int_z_lin(1.645, 2.0, -3.0) - int_z_lin(1.605, 2.0, -3.0)

        a4 = (3.0 - 1.645) * 0.29
        m4 = a4 * (0.5 * (1.645 + 3.0))

        exact_area = a1 + a2 + a3 + a4
        exact_moment = m1 + m2 + m3 + m4
        exact_centroid = exact_moment / exact_area

        assert math.isclose(res.area, exact_area, abs_tol=1e-4)
        assert math.isclose(res.first_moment, exact_moment, abs_tol=1e-4)
        assert math.isclose(res.fan_speed, exact_centroid, abs_tol=1e-4)
        assert res.fan_speed == pytest.approx(2.086716, abs=1e-4)


class TestEdgeCasesAndPlots:
    def test_extreme_cold_dry_produces_slow_fan(self) -> None:
        res = fuzzy_ac.evaluate_flc(temp=5.0, humidity=10.0)
        assert res.aggregated_levels == {"FS_Slow": 1.0, "FS_Medium": 0.0, "FS_Fast": 0.0}
        # Exact centroid of trap(0, 0, 1.0, 1.5):
        # Rect [0,1]: A=1, M=0.5; Tri [1,1.5]: A=0.25, c=1+1/6=7/6, M=7/24 -> z* = (19/24)/(5/4) = 19/30 = 0.633333
        assert res.fan_speed == pytest.approx(19.0 / 30.0, abs=1e-4)

    def test_extreme_hot_humid_produces_fast_fan(self) -> None:
        res = fuzzy_ac.evaluate_flc(temp=45.0, humidity=90.0)
        assert res.aggregated_levels == {"FS_Slow": 0.0, "FS_Medium": 0.0, "FS_Fast": 1.0}
        # Exact centroid of trap(1.5, 2.0, 3.0, 3.0):
        # Tri [1.5,2.0]: A=0.25, c=1.5+1/3=11/6, M=11/24; Rect [2,3]: A=1, M=2.5 -> z* = (71/24)/(5/4) = 71/30 = 2.366667
        assert res.fan_speed == pytest.approx(71.0 / 30.0, abs=1e-4)

    def test_plot_export_creates_all_three_pngs(self, tmp_path: Path) -> None:
        res = fuzzy_ac.evaluate_flc(temp=32.9, humidity=64.0)
        paths = plotting.save_all_plots(res, out_dir=tmp_path)
        assert len(paths) == 3
        for p in paths.values():
            assert p.exists()
            assert p.stat().st_size > 5_000

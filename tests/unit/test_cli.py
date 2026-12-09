"""Tests for the CLI entry point."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from surrogate_safety_abm import cli
from surrogate_safety_abm.behaviour import EvasiveBrakingModel


def _run(monkeypatch, argv: list[str]) -> int:
    monkeypatch.setattr(sys, "argv", ["surrogate-safety", "simulate", *argv])
    return cli.main(argv)


@pytest.mark.integration
def test_cli_runs_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """Default (4-vehicle demo) runs, writes CSV, has expected header."""
    out = tmp_path / "conflicts.csv"
    rc = _run(
        monkeypatch,
        ["--duration", "8.0", "--dt", "0.1", "--seed", "42", "--out", str(out)],
    )
    assert rc == 0
    assert out.exists()
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "time_s,agent_a,agent_b,ttc_s,drac_ms2,distance_m"
    assert len(lines) > 1


def test_cli_vehicle_count_dry_run(tmp_path: Path, monkeypatch, capsys) -> None:
    """--vehicle-count N is reflected in the dry-run header."""
    rc = _run(
        monkeypatch,
        ["--city", "vadodara", "--vehicle-count", "30", "--dry-run"],
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "agents:           30" in out
    assert "city:             Vadodara" in out
    assert not (tmp_path / "conflicts.csv").exists()


def test_cli_dry_run_writes_no_csv(tmp_path: Path, monkeypatch) -> None:
    """--dry-run exits without touching the output CSV."""
    out = tmp_path / "should_not_exist.csv"
    rc = _run(monkeypatch, ["--dry-run", "--out", str(out)])
    assert rc == 0
    assert not out.exists()


@pytest.mark.parametrize("kind", ["none", "standard", "calibrated"])
def test_cli_each_behaviour_kind_dry_runs(kind: str, monkeypatch) -> None:
    """Each --behaviours choice parses and dry-runs cleanly."""
    rc = _run(monkeypatch, ["--behaviours", kind, "--dry-run"])
    assert rc == 0


def test_cli_calibrated_uses_gentler_braking() -> None:
    """calibrated -> EvasiveBrakingModel with soft=2.0, hard=1.0."""
    behaviours = cli._resolve_behaviours("calibrated")
    evasive = [b for b in behaviours if isinstance(b, EvasiveBrakingModel)]
    assert len(evasive) == 1
    assert evasive[0].soft_brake_ttc_s == 2.0
    assert evasive[0].hard_brake_ttc_s == 1.0


def test_cli_standard_uses_default_braking() -> None:
    """standard -> EvasiveBrakingModel with its default soft/hard."""
    behaviours = cli._resolve_behaviours("standard")
    evasive = [b for b in behaviours if isinstance(b, EvasiveBrakingModel)]
    assert len(evasive) == 1
    assert evasive[0].soft_brake_ttc_s == 3.0
    assert evasive[0].hard_brake_ttc_s == 1.5


def test_cli_none_returns_empty_behaviour_list() -> None:
    """none -> no behaviour models at all."""
    assert cli._resolve_behaviours("none") == []


@pytest.mark.parametrize("city", ["vadodara", "surat", "ahmedabad"])
def test_cli_each_city_dry_runs(city: str, monkeypatch, capsys) -> None:
    """Each city is selectable and dry-runs cleanly."""
    rc = _run(monkeypatch, ["--city", city, "--dry-run"])
    assert rc == 0


def test_cli_rejects_invalid_vehicle_count(monkeypatch, capsys) -> None:
    """--vehicle-count 0 exits 2 and prints an error."""
    rc = _run(monkeypatch, ["--vehicle-count", "0"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "vehicle-count" in err.lower()


@pytest.mark.integration
def test_cli_vehicle_count_produces_csv(tmp_path: Path, monkeypatch) -> None:
    """--vehicle-count runs the full pipeline and writes a CSV."""
    out = tmp_path / "conflicts.csv"
    rc = _run(
        monkeypatch,
        [
            "--city",
            "vadodara",
            "--vehicle-count",
            "20",
            "--behaviours",
            "calibrated",
            "--duration",
            "3.0",
            "--out",
            str(out),
        ],
    )
    assert rc == 0
    assert out.exists()
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "time_s,agent_a,agent_b,ttc_s,drac_ms2,distance_m"


import pytest as _pytest
from pathlib import Path as _Path
from surrogate_safety_abm import cli as cli_mod
from surrogate_safety_abm.environment import Intersection as _RealIntersection


class TestResolveBehavioursUnknown:
    def test_unknown_raises(self):
        with _pytest.raises(ValueError, match="unknown behaviours kind"):
            cli_mod._resolve_behaviours("bogus")


class TestSitePath:
    def test_no_manifest_returns_2(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        rc = cli_mod.main(["--site", "qismat_chowck", "--dry-run"])
        assert rc == 2
        assert "manifest.json not found" in capsys.readouterr().err

    def test_unknown_site_returns_2(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        d = tmp_path / "data" / "intersections"
        d.mkdir(parents=True)
        (d / "manifest.json").write_text('{"other": {"node_id": 1}}')
        rc = cli_mod.main(["--site", "qismat_chowck", "--dry-run"])
        assert rc == 2
        assert "unknown site" in capsys.readouterr().err

    def test_happy_path_calls_from_osm(self, tmp_path, monkeypatch):
        calls = []
        class _FakeIntersection:
            @staticmethod
            def from_osm(graphml, node_id, intersection_id=None,
                         min_arm_length_m=5.0):
                calls.append((_Path(graphml).resolve(), node_id, intersection_id))
                return _RealIntersection.four_legged(intersection_id=intersection_id)
            @staticmethod
            def four_legged(intersection_id=None):
                return _RealIntersection.four_legged(intersection_id=intersection_id)
        monkeypatch.setattr(cli_mod, "Intersection", _FakeIntersection)
        monkeypatch.chdir(tmp_path)
        d = tmp_path / "data" / "intersections"
        d.mkdir(parents=True)
        (d / "manifest.json").write_text('{"qismat_chowck": {"node_id": 42}}')
        (d / "qismat_chowck.graphml").write_text("<xml/>")
        rc = cli_mod.main(["--site", "qismat_chowck", "--dry-run"])
        assert rc == 0
        assert calls == [((d / "qismat_chowck.graphml").resolve(), 42, "qismat_chowck")]

    def test_manifest_found_in_parent_dir(self, tmp_path, monkeypatch):
        calls = []
        class _FakeIntersection:
            @staticmethod
            def from_osm(graphml, node_id, intersection_id=None,
                         min_arm_length_m=5.0):
                calls.append(node_id)
                return _RealIntersection.four_legged(intersection_id=intersection_id)
            @staticmethod
            def four_legged(intersection_id=None):
                return _RealIntersection.four_legged(intersection_id=intersection_id)
        monkeypatch.setattr(cli_mod, "Intersection", _FakeIntersection)
        root = tmp_path / "repo"
        (root / "data" / "intersections").mkdir(parents=True)
        (root / "data" / "intersections" / "manifest.json").write_text(
            '{"qismat_chowck": {"node_id": 7}}')
        sub = root / "sub"
        sub.mkdir()
        monkeypatch.chdir(sub)
        rc = cli_mod.main(["--site", "qismat_chowck", "--dry-run"])
        assert rc == 0
        assert calls == [7]


class TestConflictCsvWrite:
    def test_one_conflict_writes_one_row(self, tmp_path, monkeypatch):
        from surrogate_safety_abm.simulation.recorder import ConflictEvent
        class _Rec:
            conflicts = [ConflictEvent(time_s=1.0, agent_a="a", agent_b="b",
                                       ttc_s=2.5, drac_ms2=4.5, distance_m=5.0)]
            snapshots = []
            pet_events = []
        class _Res:
            steps_completed = 10
            recorder = _Rec()
        class _Eng:
            def __init__(self, **kw): pass
            def run(self): return _Res()
        monkeypatch.setattr(cli_mod, "SimulationEngine", _Eng)
        out = tmp_path / "conflicts.csv"
        rc = cli_mod.main(["--out", str(out)])
        assert rc == 0
        lines = out.read_text().splitlines()
        assert len(lines) == 2
        assert lines[0].startswith("time_s,agent_a,agent_b")
        assert lines[1] == "1.0,a,b,2.5,4.5,5.0"


class TestResolveBehavioursErrorPath:
    """Cover the except-ValueError branch in main() (lines 150-152)."""

    def test_unknown_behaviour_returns_2(self, monkeypatch, capsys):
        # Force _resolve_behaviours to raise, simulating a future
        # behaviour choice added to _BEHAVIOURS_CHOICES but not handled
        # in _resolve_behaviours — the safety net at lines 148-152.
        def _raise(kind):
            raise ValueError(f"unknown behaviours kind: {kind!r}")
        monkeypatch.setattr(cli_mod, "_resolve_behaviours", _raise)
        rc = cli_mod.main(["--dry-run"])
        assert rc == 2
        err = capsys.readouterr().err
        assert "unknown behaviours kind" in err

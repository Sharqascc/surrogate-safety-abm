"""Tests for the `analyse` subcommand."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from surrogate_safety_abm import analyse


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s","agent_a","agent_b","ttc_s","drac_ms2","distance_m"])
        for r in rows:
            w.writerow(r)


@pytest.fixture
def csv_path(tmp_path):
    # 6 events: 3 "serious" (low TTC or high DRAC), 2 slight, 1 safe
    rows = [
        (5.1, "A", "B", 0.5,  1.0, 10.0),   # serious: TTC<1.5
        (5.2, "A", "B", 0.6,  1.2, 10.2),   # serious
        (5.3, "A", "B", 0.7,  1.4, 10.5),   # serious
        (7.0, "C", "D", 2.0,  0.5,  8.0),   # slight
        (7.1, "C", "D", 2.5,  0.6,  8.3),   # slight
        (9.0, "E", "F", 4.5,  0.3, 12.0),   # safe
    ]
    path = tmp_path / "conflicts.csv"
    _write_csv(path, rows)
    return path


def test_descriptive(csv_path, tmp_path, capsys):
    out = tmp_path / "out.json"
    rc = analyse.main(["--csv", str(csv_path), "--mode", "descriptive", "--out", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["n_events"] == 6
    assert "ttc" in data and "drac" in data
    assert data["ttc"]["n"] == 6


def test_severity(csv_path, tmp_path):
    out = tmp_path / "out.json"
    rc = analyse.main(["--csv", str(csv_path), "--mode", "severity", "--out", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["n_events"] == 6
    assert data["counts"]["SERIOUS"] == 3
    assert data["counts"]["SLIGHT"] == 2
    assert data["counts"]["SAFE"] == 1
    assert abs(sum(data["proportions"].values()) - 1.0) < 1e-9


def test_episodes(csv_path, tmp_path):
    out = tmp_path / "out.json"
    rc = analyse.main(["--csv", str(csv_path), "--mode", "episodes", "--out", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    # AB run (3 events, max gap 0.1) + CD run (2, gap 0.1) + EF (1) = 3 episodes
    assert data["n_episodes"] == 3
    assert data["n_events"] == 6


def test_gpd_too_few_exceedances(csv_path, tmp_path):
    out = tmp_path / "out.json"
    rc = analyse.main(["--csv", str(csv_path), "--mode", "gpd",
                       "--gpd-threshold", "1.0", "--out", str(out)])
    # only 3 exceedances < 1.0 -> fit_ttc_gpd raises -> error JSON, rc=1
    assert rc == 1
    data = json.loads(out.read_text())
    assert "error" in data


def test_missing_file(tmp_path):
    rc = analyse.main(["--csv", str(tmp_path/"nope.csv"),
                       "--mode", "descriptive", "--out", str(tmp_path/"o.json")])
    assert rc == 1


def test_missing_column(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("time_s,agent_a,agent_b\n1,2,3\n")
    rc = analyse.main(["--csv", str(bad), "--mode", "descriptive",
                       "--out", str(tmp_path/"o.json")])
    assert rc == 1


def test_empty_csv(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("time_s,agent_a,agent_b,ttc_s,drac_ms2,distance_m\n")
    rc = analyse.main(["--csv", str(empty), "--mode", "descriptive",
                       "--out", str(tmp_path/"o.json")])
    assert rc == 1

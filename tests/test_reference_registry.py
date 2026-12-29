import csv
from collections import Counter

from hyperplane_sweep.benchmarks.registry import ROOT, list_graphs


def _rows(filename):
    path = ROOT / "data/benchmarks/references" / filename
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_gset_and_snap_reference_registries_are_complete_and_not_stop_targets():
    gset = list_graphs("gset")
    snap = list_graphs("snap_dimacs10")
    assert len(gset) == 71
    assert len(snap) == 15
    assert all(record.reference_cut is not None for record in gset)
    assert all(not record.stop_on_reference_optimum for record in gset)
    assert all(not record.stop_on_reference_optimum for record in snap)
    adaptive = next(record for record in snap if record.name == "adaptive")
    assert adaptive.reference_cut is None
    assert adaptive.reference_status == "unavailable"


def test_biqmac_reference_registry_has_178_unique_published_optima():
    rows = _rows("biqmac-reference-values.csv")
    assert len(rows) == 178
    assert len({row["graph"] for row in rows}) == 178
    assert Counter(row["family"] for row in rows) == {
        "g05": 30, "pm1s": 20, "pm1d": 20, "wd": 30, "pwd": 30,
        "ising2.5": 15, "ising3.0": 15, "t2g": 9, "t3g": 9,
    }
    assert all(row["reference_status"] == "published_optimum" for row in rows)
    assert all(row["stop_on_reference_optimum"] == "true" for row in rows)
    assert all(row["objective_convention"] == "sum of edge weights crossing the cut" for row in rows)
    assert all(row["source_url"] == "https://biqmac.aau.at/biqmaclib.pdf" for row in rows)
    assert all(row["source_table"] in {"Table 6", "Table 7", "Table 8", "Table 9", "Table 10"} for row in rows)
    assert all(float(row["reference_tolerance"]) > 0 for row in rows)

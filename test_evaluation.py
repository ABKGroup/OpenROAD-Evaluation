"""Offline regression tests for the study census and input contract."""

from collections import Counter
from decimal import Decimal
import hashlib
import json
from statistics import mean
import subprocess
import sys
import unittest

from evaluate import full
from flows import analyze, archive, census, waterfall
from modules import compare, number, table, transfer
from project import ROOT


class Measurements(unittest.TestCase):
    def setUp(self):
        self.pairs = table("contrasts")[:1]
        p = self.pairs[0]
        self.runs = [r for r in table("runs") if r["section"] == p["section"] and
                     r["experiment"] == p["experiment"] and r["variant"] in (p["control"], p["treatment"])]

    def test_intervals(self):
        self.assertEqual(compare(Decimal(10), 11, 7, Decimal(8)), ("faster", Decimal(20)))
        self.assertEqual(compare(10, 11, 7, 10)[0], "overlap")
        self.assertEqual(compare(10, 11, 11, 12)[0], "overlap")
        self.assertEqual(compare(10, 11, 12, 14)[0], "slower")
        for case in ((0, 1, 1, 2), (20, 19, 1, 2), (1, 2, 3, 2)):
            self.assertRaises(ValueError, compare, *case)

    def test_bad_values(self):
        for key, v in (("cpu_s", "-1"), ("power", "NaN"), ("area", "Inf"), ("setup_ps", "-Infinity"),
                       ("cap", "0.5"), ("tech", ""), ("threads", "8"), ("design", "unmatched"),
                       ("ordinal", "0"), ("drt_s", "10000")):
            with self.subTest(field=key):
                changed = [dict(self.runs[0], **{key: v})] + self.runs[1:]
                self.assertRaises(ValueError, analyze, changed, self.pairs)

    def test_duplicate_or_missing(self):
        self.assertEqual(len(self.runs), 4)
        self.assertRaises(ValueError, analyze, self.runs[1:], self.pairs)
        self.assertRaises(ValueError, analyze, [], self.pairs)
        self.assertRaises(ValueError, analyze, self.runs * 2, self.pairs)
        self.assertRaises(ValueError, analyze, self.runs, self.pairs * 2)
        self.assertRaises(ValueError, analyze, self.runs, self.pairs, number("-1"))

    def test_constraint_boundary(self):
        for r in self.runs:
            r.update(setup_ps="0", hold_ps="0", drc="0", area="10", power="1", cpu_s="70")
            if r["variant"] != self.pairs[0]["control"]:
                r.update(cpu_s="69", area="10.1")
        self.assertEqual(analyze(self.runs, self.pairs)[0]["verdict"], "quality tradeoff")
        self.assertEqual(analyze(self.runs, self.pairs, number("1"))[0]["verdict"], "joint gain")
        self.runs[0]["hold_ps"] = "-0.00001"
        self.assertEqual(analyze(self.runs, self.pairs, number("1"))[0]["verdict"], "ineligible control")


class Studies(unittest.TestCase):
    def test_cli(self):
        cli = [sys.executable, "-B", "evaluate.py"]
        example = ["--runs", "data/runs.csv", "--pairs", "data/contrasts.csv"]
        for args in ([], example):
            result = json.loads(subprocess.check_output(cli + args, cwd=ROOT))
            self.assertEqual(result["flows"]["joint_designs"], {"ibex": 9})
            detail = json.loads(subprocess.check_output(cli + args + ["--details", "--allow-pct", "0.5"], cwd=ROOT))
            self.assertEqual(sum(v["verdict"] == "joint gain" for v in detail), 11)
        bad = subprocess.run(cli + example[:2], cwd=ROOT, capture_output=True)
        self.assertEqual(bad.returncode, 2)

    def test_manifest(self):
        for line in (ROOT / "DATA.sha256").read_text().splitlines():
            digest, name = line.split("  ")
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest)
        reg = json.loads((ROOT / "studies.json").read_text())
        self.assertEqual(len(reg), 16)
        for row in table("inputs"):
            self.assertEqual(reg[row["study"]]["revision"], row["revision"])

    def test_claims(self):
        records = transfer()
        self.assertEqual(len(records), 11)
        self.assertEqual([sum(x["n"] for k, x in records.items() if k.startswith(c)) for c in "OG"], [22, 13])
        self.assertEqual(records["O-ORK"]["counts"], {"overlap": 9})
        self.assertEqual(records["G-GRT"]["counts"], {"faster": 1, "slower": 6})
        self.assertEqual(records["O-RSZ"]["issues"], ["changed DEF"])
        self.assertEqual(records["O-EQY"]["gaps"], ["unfinished"])
        self.assertEqual(records["O-GRT"]["gaps"], ["cost model"])
        self.assertEqual([k for k, r in records.items() if r["credit"]], ["O-DPL"])
        self.assertEqual(set(full(Decimal(0))), {"modules", "flows", "power_area_allowance_pct"})

    def test_flows(self):
        rows = archive()
        self.assertEqual(len(table("runs")), 328)
        self.assertEqual(len({r["experiment"] for r in rows}), 80)
        self.assertEqual(list(waterfall(rows).values()), [84, 67, 60, 30, 20, 11, 10, 9])
        self.assertEqual(Counter((r["control_clean"], r["treatment_clean"]) for r in rows),
                         {(False, False): 49, (True, False): 13, (True, True): 22})
        self.assertEqual(census(rows)["elapsed_ranges"], dict(faster=60, slower=14, overlap=10))
        self.assertEqual(sum(r["reversal"] for r in rows), 23)
        self.assertEqual(sum(r["reversal_with_drt"] for r in rows), 0)
        self.assertEqual(sum(r["control_clean"] and r["control_limits"] for r in rows), 0)
        hits = [r for r in rows if r["verdict"] == "joint gain"]
        self.assertEqual(Counter(r["initial_label"] for r in hits), dict(within_noise=8, speedup=1))
        self.assertEqual(len({r["experiment"] for r in hits}), 5)
        self.assertTrue(all(r["control_first"] and r["treatment_limits"] and r["design"] == "ibex"
                            and r["d_hold_ps"] < 0 and r["timing"] == "faster" for r in hits))
        self.assertEqual(census(archive(number("0.5")))["joint_designs"], {"ibex": 11})

    def test_gcd_four_actions(self):
        # Tables 43 and 70 use fractional 19-stage times, before plan preparation.
        block = "nangate45-gcd-m5ppl-m1dplregen-m3rszregen-m2grt-top10fb-nom4-l2"
        pair, = [r for r in table("contrasts") if r["experiment"] == block]
        runs = [r for r in table("runs") if r["experiment"] == block]
        self.assertEqual(len(runs), 4)
        self.assertTrue(all(number(r["setup_ps"]) < 0 for r in runs))
        times = [mean(number(r["wall_s"]) for r in runs if r["variant"] == pair[k])
                 for k in ("control", "treatment")]
        self.assertEqual(times, [Decimal("37.470"), Decimal("34.785")])
        self.assertEqual(round(times[0] / times[1], 3), Decimal("1.077"))


if __name__ == "__main__":
    unittest.main()

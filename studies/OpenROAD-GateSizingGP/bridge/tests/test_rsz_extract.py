from __future__ import annotations

from orfs.extract_rsz import (
    _timing_path_delay_enum,
    collect_cell_master_metadata,
    extract_timing_path_operating_points,
    extract_operating_points,
    load_report_checks,
    summarize_checks,
    summarize_liberty_coverage,
    summarize_operating_points,
)


def test_extract_operating_points_from_report_checks_json():
    report = {
        "checks": [
            {
                "path_group": "clk",
                "path_type": "max",
                "endpoint": "u2/D",
                "slack": 0.123,
                "source_path": [
                    {"instance": "u1", "cell": "NAND2_X1", "pin": "u1/A1", "arrival": 1.0, "slew": 0.02},
                    {
                        "instance": "u1",
                        "cell": "NAND2_X1",
                        "pin": "u1/ZN",
                        "arrival": 1.07,
                        "slew": 0.04,
                        "capacitance": 0.006,
                    },
                    {"instance": "u2", "cell": "DFF_X1", "pin": "u2/D", "arrival": 1.09, "slew": 0.045},
                ],
            }
        ]
    }

    points = extract_operating_points(report)

    assert points == [
        {
            "check_index": 0,
            "path_key": "source_path",
            "path_type": "max",
            "path_group": "clk",
            "endpoint": "u2/D",
            "slack": 0.123,
            "entry_index": 0,
            "instance": "u1",
            "cell": "NAND2_X1",
            "from_pin": "A1",
            "to_pin": "ZN",
            "input_slew": 0.02,
            "load_capacitance": 0.006,
            "output_slew": 0.04,
            "arc_delay": 0.07000000000000006,
            "input_arrival": 1.0,
            "output_arrival": 1.07,
            "successor_net_delay": 0.020000000000000018,
            "successor_instance": "u2",
            "successor_cell": "DFF_X1",
            "successor_pin": "D",
            "successor_entry_index": 2,
        }
    ]


def test_summarize_rsz_operating_points():
    points = [
        {"cell": "INV_X1", "from_pin": "A", "to_pin": "Y", "input_slew": 0.01, "load_capacitance": 0.1, "output_slew": 0.03, "arc_delay": 0.02},
        {"cell": "INV_X1", "from_pin": "A", "to_pin": "Y", "input_slew": 0.03, "load_capacitance": 0.3, "output_slew": 0.09, "arc_delay": 0.06},
        {"cell": "NAND_X1", "from_pin": "A", "to_pin": "Y", "input_slew": 0.02, "load_capacitance": 0.2, "output_slew": 0.06, "arc_delay": None},
    ]
    summary = summarize_operating_points(points)

    assert summary["point_count"] == 3
    assert summary["input_slew"]["median"] == 0.02
    assert summary["arc_delay"]["count"] == 2
    assert summary["top_cells"][0] == {"name": "INV_X1", "count": 2}
    assert summary["top_arcs"][0] == {"name": "INV_X1/A->Y", "count": 2}


class _FakeDbObj:
    def __init__(self, name):
        self._name = name

    def getName(self):
        return self._name


class _FakeMaster(_FakeDbObj):
    def __init__(self, name, site=None, width=0, height=0, is_core=True, master_type="CORE"):
        super().__init__(name)
        self._site = site
        self._width = width
        self._height = height
        self._is_core = is_core
        self._type = _FakeDbObj(master_type)

    def getSite(self):
        return self._site

    def getWidth(self):
        return self._width

    def getHeight(self):
        return self._height

    def isCore(self):
        return self._is_core

    def getType(self):
        return self._type


class _FakeInst(_FakeDbObj):
    pass


class _FakeMTerm(_FakeDbObj):
    pass


class _FakeITerm(_FakeDbObj):
    def __init__(self, inst, mterm):
        super().__init__(f"{inst.getName()}/{mterm.getName()}")
        self._inst = inst
        self._mterm = mterm

    def getInst(self):
        return self._inst

    def getMTerm(self):
        return self._mterm


class _FakeArc:
    def __init__(self, from_iterm, to_iterm, master, delay, slew, load, is_rising):
        self.from_iterm = from_iterm
        self.to_iterm = to_iterm
        self.master = master
        self.delay = delay
        self.slew = slew
        self.load = load
        self.is_rising = is_rising


class _FakePath:
    def __init__(self, arcs):
        self.arcs = arcs
        self.start_bterm = None
        self.end_iterm = arcs[-1].to_iterm
        self.end_bterm = None
        self.path_group = "clk"
        self.slack = 0.1
        self.logic_depth = 1


class _FakeDesign:
    def __init__(self, sequential_masters):
        self.sequential_masters = sequential_masters

    def isSequential(self, master):
        return master.getName() in self.sequential_masters


class _FakeLib:
    def __init__(self, masters):
        self._masters = masters

    def getMasters(self):
        return self._masters


class _FakeDb:
    def __init__(self, libs):
        self._libs = libs

    def getLibs(self):
        return self._libs


class _FakeBlock:
    def __init__(self, db):
        self._db = db

    def getDataBase(self):
        return self._db


class _FakeMasterDesign:
    def __init__(self, masters):
        self._block = _FakeBlock(_FakeDb([_FakeLib(masters)]))

    def getBlock(self):
        return self._block


def test_extract_timing_path_points_skip_launch_clock_and_keep_transition():
    clkbuf = _FakeMaster("CLKBUF_X1")
    dff = _FakeMaster("DFF_X1")
    inv = _FakeMaster("INV_X1")
    clk_i = _FakeInst("clkbuf")
    reg_i = _FakeInst("reg")
    inv_i = _FakeInst("u1")
    arcs = [
        _FakeArc(_FakeITerm(clk_i, _FakeMTerm("A")), _FakeITerm(clk_i, _FakeMTerm("Z")), clkbuf, 0.01, 0.02, 0.1, True),
        _FakeArc(_FakeITerm(reg_i, _FakeMTerm("CK")), _FakeITerm(reg_i, _FakeMTerm("Q")), dff, 0.03, 0.04, 0.2, True),
        _FakeArc(_FakeITerm(reg_i, _FakeMTerm("Q")), _FakeITerm(inv_i, _FakeMTerm("A")), None, 0.005, 0.05, 0.0, True),
        _FakeArc(_FakeITerm(inv_i, _FakeMTerm("A")), _FakeITerm(inv_i, _FakeMTerm("ZN")), inv, 0.02, 0.06, 0.3, False),
    ]

    points = extract_timing_path_operating_points([_FakePath(arcs)], _FakeDesign({"DFF_X1"}), path_type="min")

    assert len(points) == 1
    assert points[0]["path_type"] == "min"
    assert points[0]["cell"] == "INV_X1"
    assert points[0]["from_pin"] == "A"
    assert points[0]["to_pin"] == "ZN"
    assert points[0]["transition"] == "fall"
    assert points[0]["input_slew"] == 0.05
    assert points[0]["output_slew"] == 0.06
    assert points[0]["load_capacitance"] == 0.3


def test_timing_path_delay_enum_supports_min_and_max_only():
    class _FakeTiming:
        Min = "min"
        Max = "max"

    class _FakeOpenRoad:
        Timing = _FakeTiming

    assert _timing_path_delay_enum(_FakeOpenRoad, "min") == "min"
    assert _timing_path_delay_enum(_FakeOpenRoad, "max") == "max"

    try:
        _timing_path_delay_enum(_FakeOpenRoad, "min_max")
    except ValueError as exc:
        assert "min or max" in str(exc)
    else:
        raise AssertionError("min_max should not be accepted for timing_paths extraction")


def test_extract_timing_path_points_record_successor_net_delay():
    inv = _FakeMaster("INV_X1")
    buf = _FakeMaster("BUF_X1")
    src_i = _FakeInst("src")
    inv_i = _FakeInst("u1")
    buf_i = _FakeInst("u2")
    arcs = [
        _FakeArc(_FakeITerm(src_i, _FakeMTerm("Z")), _FakeITerm(inv_i, _FakeMTerm("A")), None, 0.004, 0.05, 0.0, False),
        _FakeArc(_FakeITerm(inv_i, _FakeMTerm("A")), _FakeITerm(inv_i, _FakeMTerm("ZN")), inv, 0.02, 0.06, 0.3, False),
        _FakeArc(_FakeITerm(inv_i, _FakeMTerm("ZN")), _FakeITerm(buf_i, _FakeMTerm("A")), None, 0.007, 0.061, 0.0, False),
        _FakeArc(_FakeITerm(buf_i, _FakeMTerm("A")), _FakeITerm(buf_i, _FakeMTerm("Z")), buf, 0.03, 0.08, 0.2, True),
    ]

    points = extract_timing_path_operating_points([_FakePath(arcs)], _FakeDesign(set()))

    assert len(points) == 2
    assert points[0]["successor_net_delay"] == 0.007
    assert points[0]["successor_instance"] == "u2"
    assert points[0]["successor_pin"] == "A"
    assert points[0]["successor_entry_index"] == 2
    assert "successor_net_delay" not in points[1]


def test_collect_cell_master_metadata_from_openroad_db_shape():
    site = _FakeDbObj("core_site")
    design = _FakeMasterDesign([_FakeMaster("INV_X1", site=site, width=120, height=80, is_core=True)])

    metadata = collect_cell_master_metadata(design)

    assert metadata["cell_count"] == 1
    assert metadata["cells"]["INV_X1"] == {
        "site_name": "core_site",
        "width_dbu": 120,
        "height_dbu": 80,
        "is_core": True,
        "type": "CORE",
    }


def test_summarize_report_checks():
    summary = summarize_checks(
        {
            "checks": [
                {"slack": "0.1", "source_path": [{}, {}, {}]},
                {"slack": "-0.2", "source_path": [{}]},
            ]
        }
    )

    assert summary["check_count"] == 2
    assert summary["slack"]["min"] == -0.2
    assert summary["source_path_length"]["max"] == 3.0


def test_load_report_checks_skips_opensta_warning(tmp_path):
    path = tmp_path / "checks.json"
    path.write_text('[WARNING STA-0502] ignored\n{"checks": []}\n')

    assert load_report_checks(path) == {"checks": []}


def test_summarize_liberty_coverage_converts_si_units(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(
        """
library (toy) {
  time_unit : "1ns";
  capacitive_load_unit (1,ff);
  lu_table_template (Timing_2_2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.04");
    index_2 ("1.0, 4.0");
  }
  cell (INV_X1) {
    area : 1.0;
    pin (A) { direction : input; capacitance : 1.0; }
    pin (Y) {
      direction : output;
      timing () {
        related_pin : "A";
        cell_rise(Timing_2_2) { values ("0.02, 0.04", "0.08, 0.16"); }
        rise_transition(Timing_2_2) { values ("0.02, 0.04", "0.08, 0.16"); }
      }
    }
  }
}
"""
    )
    points = [
        {
            "cell": "INV_X1",
            "from_pin": "A",
            "to_pin": "Y",
            "input_slew": 2.0e-11,
            "load_capacitance": 2.0e-15,
        }
    ]

    coverage = summarize_liberty_coverage(points, [liberty])

    assert coverage["matched_point_count"] == 1
    assert coverage["in_axis_range_point_count"] == 1
    assert coverage["table_match_count_total"] == 2
    assert abs(coverage["input_slew_library_units"]["median"] - 0.02) < 1e-12
    assert coverage["load_capacitance_library_units"]["median"] == 2.0

from __future__ import annotations

from dataclasses import replace
import json
import re

import numpy as np
import pytest

from orfs.apply_rsz import (
    RecoverCandidate,
    SelectedCandidate,
    TimingGate,
    attach_timing_price_debts,
    candidate_source_context,
    context_passes_filters,
    evaluate_snap_frontier_gate,
    filter_selected_by_sta_candidate_audit,
    filter_selected_by_context,
    find_largest_clean_prefix,
    limit_selected_by_context_budgets,
    load_candidates,
    load_solution_x,
    load_timing_price_debts,
    report_checks_command,
    select_candidates,
    select_sta_candidate_audit_subjects,
    selected_payload,
    sort_selected_by_context,
    sta_candidate_audit_row,
    sta_candidate_prefix_audit_row,
    timing_gate_result,
)


def _candidate(
    index: int,
    instance: str,
    saving: float,
    delta: float = 1.0,
    current_area: float = 2.0,
    candidate_area: float = 1.0,
) -> RecoverCandidate:
    return RecoverCandidate(
        index=index,
        instance=instance,
        current_cell="INV_X2",
        candidate_cell=f"INV_X{index}",
        leakage_saving=saving,
        max_delta_ps=delta,
        current_area=current_area,
        candidate_area=candidate_area,
    )


class _FakeMaster:
    def __init__(self, name: str = "INV_X2") -> None:
        self.name = name

    def getName(self) -> str:
        return self.name

    def getWidth(self) -> int:
        return 100

    def getHeight(self) -> int:
        return 200


class _FakeMTerm:
    def __init__(self, io_type: str) -> None:
        self.io_type = io_type

    def getIoType(self) -> str:
        return self.io_type


class _FakeITerm:
    def __init__(self, io_type: str, net: "_FakeNet") -> None:
        self.mterm = _FakeMTerm(io_type)
        self.net = net
        self.inst: _FakeInst | None = None

    def getMTerm(self) -> _FakeMTerm:
        return self.mterm

    def getNet(self) -> "_FakeNet":
        return self.net

    def getInst(self) -> "_FakeInst | None":
        return self.inst


class _FakeBTerm:
    def __init__(self, box: tuple[int, int, int, int]) -> None:
        self.box = box

    def getBBox(self) -> tuple[int, int, int, int]:
        return self.box


class _FakeNet:
    def __init__(
        self,
        name: str,
        bterm_count: int = 0,
        sig_type: str = "SIGNAL",
        bterms: list[_FakeBTerm] | None = None,
    ) -> None:
        self.name = name
        self.bterm_count = bterm_count
        self.sig_type = sig_type
        self.iterms: list[_FakeITerm] = []
        self.bterms = bterms

    def getName(self) -> str:
        return self.name

    def getSigType(self) -> str:
        return self.sig_type

    def getITerms(self) -> list[_FakeITerm]:
        return self.iterms

    def getBTerms(self) -> list[object] | list[_FakeBTerm]:
        if self.bterms is not None:
            return self.bterms
        return [object() for _ in range(self.bterm_count)]


class _FakeInst:
    def __init__(self, name: str, iterms: list[_FakeITerm], location: tuple[int, int] = (10, 20)) -> None:
        self.name = name
        self.iterms = iterms
        self.location = location
        for iterm in iterms:
            iterm.inst = self

    def getMaster(self) -> _FakeMaster:
        return _FakeMaster()

    def getITerms(self) -> list[_FakeITerm]:
        return self.iterms

    def getLocation(self) -> tuple[int, int]:
        return self.location


class _FakeBlock:
    def __init__(self) -> None:
        self.insts: dict[str, _FakeInst] = {}

    def findInst(self, name: str) -> _FakeInst | None:
        return self.insts.get(name)


def test_select_candidates_keeps_integral_above_threshold():
    candidates = [_candidate(0, "u0", 5.0), _candidate(1, "u1", 10.0), _candidate(2, "u2", 20.0)]
    selected = select_candidates(candidates, np.asarray([1.0, 0.5, 0.9999]), min_fraction=0.999, max_swaps=None)

    assert [item.candidate.index for item in selected] == [2, 0]
    assert [round(item.fraction, 4) for item in selected] == [0.9999, 1.0]


def test_select_candidates_ranked_frontier_keeps_positive_fractions():
    candidates = [_candidate(0, "u0", 5.0), _candidate(1, "u1", 10.0), _candidate(2, "u2", 20.0)]

    selected = select_candidates(
        candidates,
        np.asarray([1.0e-6, 0.0, 2.0e-6]),
        min_fraction=0.999,
        max_swaps=None,
        selection_mode="ranked_frontier",
    )

    assert [item.candidate.index for item in selected] == [2, 0]
    assert [item.fraction for item in selected] == [2.0e-6, 1.0e-6]


def test_select_candidates_rejects_unknown_selection_mode():
    candidates = [_candidate(0, "u0", 5.0)]

    with pytest.raises(ValueError, match="Unsupported selection mode"):
        select_candidates(
            candidates,
            np.asarray([1.0]),
            min_fraction=0.999,
            max_swaps=None,
            selection_mode="bogus",
        )


def test_report_checks_command_default_preserves_existing_capture_shape(tmp_path):
    out = tmp_path / "checks.json"

    command = report_checks_command(out, endpoint_count=50, fields="slew cap input_pins net fanout")

    assert command.startswith("report_checks -path_delay max -format json")
    assert " -endpoint_path_count 50" in command
    assert " -unique_paths_to_endpoint" in command
    assert " -group_path_count" not in command
    assert " -sort_by_slack" not in command
    assert command.endswith(f" > {{{out.resolve()}}}")


def test_report_checks_command_can_enable_broad_sorted_capture(tmp_path):
    out = tmp_path / "checks.json"

    command = report_checks_command(
        out,
        endpoint_count=1,
        fields="slew cap",
        group_path_count=2000,
        sort_by_slack=True,
    )

    assert " -endpoint_path_count 1" in command
    assert " -group_path_count 2000" in command
    assert " -sort_by_slack" in command


def test_load_candidates_accepts_gp_leakage_fields(tmp_path):
    path = tmp_path / "gp-candidates.json"
    path.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "index": 3,
                        "instance": "u3",
                        "current_cell": "BUF_X2",
                        "candidate_cell": "CLKBUF_X2",
                        "current_leakage": 43.06082,
                        "candidate_leakage": 22.91762,
                        "max_delta_ps": 5.641613,
                    }
                ]
            }
        )
    )

    _, candidates = load_candidates(path)

    assert len(candidates) == 1
    assert candidates[0].index == 3
    assert abs(candidates[0].leakage_saving - 20.1432) < 1e-9


def test_snap_frontier_gate_passes_matching_integral_row(tmp_path):
    path = tmp_path / "snap-summary.json"
    path.write_text(
        json.dumps(
            {
                "schema": "gpu-boyd.rsz.conic-snap-summary.v6",
                "rows": [
                    {
                        "label": "gcd_depth2",
                        "platform": "nangate45",
                        "design": "gcd",
                        "max_fraction": 0.99999,
                        "thresholds": [
                            {
                                "threshold": 0.999,
                                "candidate_count": 2,
                                "predicted_full_snap_leakage_saved": 12.5,
                            }
                        ],
                    }
                ],
            }
        )
    )

    gate = evaluate_snap_frontier_gate(
        path,
        label="gcd_depth2",
        platform="nangate45",
        design="gcd",
        min_fraction=0.999,
        min_candidates=1,
    )

    assert gate["ok"] is True
    assert gate["reason"] == "ok"
    assert gate["threshold_candidate_count"] == 2
    assert gate["row_max_fraction"] == 0.99999


def test_snap_frontier_gate_blocks_low_fraction_and_ambiguous_design(tmp_path):
    path = tmp_path / "snap-summary.json"
    path.write_text(
        json.dumps(
            {
                "schema": "gpu-boyd.rsz.conic-snap-summary.v6",
                "rows": [
                    {
                        "label": "jpeg_low_a",
                        "platform": "nangate45",
                        "design": "jpeg",
                        "max_fraction": 2.8e-6,
                        "thresholds": [{"threshold": 0.999, "candidate_count": 0}],
                    },
                    {
                        "label": "jpeg_low_b",
                        "platform": "nangate45",
                        "design": "jpeg",
                        "max_fraction": 3.0e-6,
                        "thresholds": [{"threshold": 0.999, "candidate_count": 0}],
                    },
                ],
            }
        )
    )

    ambiguous = evaluate_snap_frontier_gate(path, platform="nangate45", design="jpeg")
    blocked = evaluate_snap_frontier_gate(path, label="jpeg_low_a", min_fraction=0.999, min_candidates=1)

    assert ambiguous["ok"] is False
    assert ambiguous["reason"] == "ambiguous_matching_rows"
    assert ambiguous["matched_labels"] == ["jpeg_low_a", "jpeg_low_b"]
    assert blocked["ok"] is False
    assert blocked["reason"] == "max_fraction_below_min"


def test_select_candidates_deduplicates_instance_by_weighted_saving():
    candidates = [_candidate(0, "u0", 5.0), _candidate(1, "u0", 8.0), _candidate(2, "u1", 4.0)]
    selected = select_candidates(candidates, np.asarray([1.0, 1.0, 1.0]), min_fraction=0.999, max_swaps=None)

    assert [item.candidate.index for item in selected] == [1, 2]


def test_select_candidates_honors_max_swaps():
    candidates = [_candidate(0, "u0", 5.0), _candidate(1, "u1", 8.0), _candidate(2, "u2", 4.0)]
    selected = select_candidates(candidates, np.ones(3), min_fraction=0.999, max_swaps=2)

    assert [item.candidate.index for item in selected] == [1, 0]


def test_select_candidates_can_sort_by_min_delay():
    candidates = [_candidate(0, "u0", 50.0, 10.0), _candidate(1, "u1", 8.0, 1.0), _candidate(2, "u2", 4.0, 2.0)]
    selected = select_candidates(
        candidates,
        np.ones(3),
        min_fraction=0.999,
        max_swaps=2,
        selection_order="min_delay",
    )

    assert [item.candidate.index for item in selected] == [1, 2]


def test_select_candidates_can_filter_area_reducing_swaps():
    candidates = [
        _candidate(0, "u0", 50.0, 1.0, current_area=2.0, candidate_area=1.0),
        _candidate(1, "u1", 8.0, 2.0, current_area=2.0, candidate_area=2.0),
        _candidate(2, "u2", 4.0, 3.0, current_area=2.0, candidate_area=1.99),
    ]
    selected = select_candidates(
        candidates,
        np.ones(3),
        min_fraction=0.999,
        max_swaps=None,
        min_candidate_area_ratio=0.999,
    )

    assert [item.candidate.index for item in selected] == [1]


def test_select_candidates_can_filter_by_candidate_delay_delta():
    candidates = [
        _candidate(0, "u0", 50.0, 4.0),
        _candidate(1, "u1", 8.0, 5.0),
        _candidate(2, "u2", 4.0, 5.1),
    ]
    selected = select_candidates(
        candidates,
        np.ones(3),
        min_fraction=0.999,
        max_swaps=None,
        max_candidate_delay_delta_ps=5.0,
        selection_order="min_delay",
    )

    assert [item.candidate.index for item in selected] == [0, 1]


def test_load_and_attach_timing_price_debts(tmp_path):
    path = tmp_path / "certificate.json"
    path.write_text(
        json.dumps(
            {
                "certificate": {
                    "candidate_timing_price_debts": [
                        {
                            "index": 1,
                            "instance": "u1",
                            "current_cell": "INV_X2",
                            "candidate_cell": "INV_X1",
                            "timing_price_debt_leakage_units": 2.5,
                        }
                    ]
                }
            }
        )
    )

    debts = load_timing_price_debts(path)
    annotated = attach_timing_price_debts([_candidate(1, "u1", 8.0)], debts)

    assert annotated[0].timing_price_debt_leakage_units == 2.5


def test_select_candidates_can_filter_by_timing_price_debt():
    candidates = [
        _candidate(0, "u0", 50.0, 4.0),
        _candidate(1, "u1", 8.0, 5.0),
        _candidate(2, "u2", 4.0, 5.1),
    ]
    candidates = [
        candidates[0],
        replace(candidates[1], timing_price_debt_leakage_units=1.0),
        replace(candidates[2], timing_price_debt_leakage_units=3.0),
    ]

    selected = select_candidates(
        candidates,
        np.ones(3),
        min_fraction=0.999,
        max_swaps=None,
        max_timing_price_debt=2.0,
        selection_order="min_timing_price_debt",
    )

    assert [item.candidate.index for item in selected] == [1]


def test_select_candidates_can_sort_by_dual_net_benefit():
    candidates = [
        _candidate(0, "u0", 50.0, 1.0),
        _candidate(1, "u1", 40.0, 1.0),
        _candidate(2, "u2", 20.0, 1.0),
    ]
    candidates = [
        replace(candidates[0], timing_price_debt_leakage_units=45.0),
        replace(candidates[1], timing_price_debt_leakage_units=5.0),
        replace(candidates[2], timing_price_debt_leakage_units=1.0),
    ]

    selected = select_candidates(
        candidates,
        np.ones(3),
        min_fraction=0.999,
        max_swaps=None,
        selection_order="dual_net_benefit",
    )

    assert [item.candidate.index for item in selected] == [1, 2, 0]


def test_select_candidates_can_sort_route_stable_first():
    candidates = [
        _candidate(0, "u0", 50.0, 1.0, current_area=2.0, candidate_area=1.0),
        _candidate(1, "u1", 8.0, 2.0, current_area=2.0, candidate_area=2.0),
        _candidate(2, "u2", 4.0, 1.0, current_area=2.0, candidate_area=1.5),
    ]
    selected = select_candidates(
        candidates,
        np.ones(3),
        min_fraction=0.999,
        max_swaps=None,
        selection_order="area_stable_min_delay",
    )

    assert [item.candidate.index for item in selected] == [1, 2, 0]


def test_select_candidates_can_include_instance_regex():
    candidates = [_candidate(0, "output0", 5.0), _candidate(1, "place1", 8.0), _candidate(2, "output2", 4.0)]
    selected = select_candidates(
        candidates,
        np.ones(3),
        min_fraction=0.999,
        max_swaps=None,
        include_instance_regex=re.compile(r"^output"),
    )

    assert [item.candidate.index for item in selected] == [0, 2]


def test_select_candidates_can_exclude_instance_regex():
    candidates = [_candidate(0, "output0", 5.0), _candidate(1, "place1", 8.0), _candidate(2, "output2", 4.0)]
    selected = select_candidates(
        candidates,
        np.ones(3),
        min_fraction=0.999,
        max_swaps=None,
        exclude_instance_regex=re.compile(r"^output"),
    )

    assert [item.candidate.index for item in selected] == [1]


def test_select_candidates_can_include_current_cell_regex():
    candidates = [
        replace(_candidate(0, "u0", 5.0), current_cell="BUF_X1", candidate_cell="CLKBUF_X1"),
        replace(_candidate(1, "u1", 8.0), current_cell="AOI21_X2", candidate_cell="AOI21_X1"),
        replace(_candidate(2, "u2", 4.0), current_cell="OAI21_X4", candidate_cell="OAI21_X2"),
    ]
    selected = select_candidates(
        candidates,
        np.ones(3),
        min_fraction=0.999,
        max_swaps=None,
        include_current_cell_regex=re.compile(r"AOI|OAI"),
    )

    assert [item.candidate.index for item in selected] == [1, 2]


def test_select_candidates_can_exclude_candidate_cell_regex():
    candidates = [
        replace(_candidate(0, "u0", 5.0), current_cell="BUF_X1", candidate_cell="CLKBUF_X1"),
        replace(_candidate(1, "u1", 8.0), current_cell="AOI21_X2", candidate_cell="AOI21_X1"),
        replace(_candidate(2, "u2", 4.0), current_cell="BUF_X2", candidate_cell="CLKBUF_X2"),
    ]
    selected = select_candidates(
        candidates,
        np.ones(3),
        min_fraction=0.999,
        max_swaps=None,
        exclude_candidate_cell_regex=re.compile(r"^CLKBUF"),
    )

    assert [item.candidate.index for item in selected] == [1]


def test_select_candidates_can_include_candidate_cell_regex():
    candidates = [
        replace(_candidate(0, "u0", 5.0), current_cell="BUF_X1", candidate_cell="CLKBUF_X1"),
        replace(_candidate(1, "u1", 8.0), current_cell="AOI21_X2", candidate_cell="AOI21_X1"),
        replace(_candidate(2, "u2", 4.0), current_cell="BUF_X2", candidate_cell="CLKBUF_X2"),
    ]
    selected = select_candidates(
        candidates,
        np.ones(3),
        min_fraction=0.999,
        max_swaps=None,
        include_candidate_cell_regex=re.compile(r"^CLKBUF"),
    )

    assert [item.candidate.index for item in selected] == [0, 2]


def test_candidate_source_context_summarizes_output_net_loads():
    candidate = _candidate(0, "u0", 5.0)
    block = _FakeBlock()
    net = _FakeNet("n0", bterms=[_FakeBTerm((100, 100, 120, 140))])
    input_net = _FakeNet("n_in")
    power_net = _FakeNet("VDD", bterm_count=1, sig_type="POWER")
    driver = _FakeITerm("OUTPUT", net)
    input_pin = _FakeITerm("INPUT", input_net)
    input_driver = _FakeITerm("OUTPUT", input_net)
    power_pin = _FakeITerm("INOUT", power_net)
    sink0 = _FakeITerm("INPUT", net)
    sink1 = _FakeITerm("INPUT", net)
    _FakeInst("sink0", [sink0], location=(70, 80))
    _FakeInst("sink1", [sink1], location=(40, 50))
    _FakeInst("src0", [input_driver], location=(300, 20))
    net.iterms = [driver, sink0, sink1]
    input_net.iterms = [input_driver, input_pin]
    power_net.iterms = [power_pin, _FakeITerm("INOUT", power_net)]
    block.insts["u0"] = _FakeInst("u0", [driver, input_pin, power_pin])

    context = candidate_source_context(block, candidate)

    assert context["found"]
    assert context["output_net_count"] == 1
    assert context["signal_net_count"] == 2
    assert context["output_net_sink_count_max"] == 2
    assert context["output_net_bterm_count_max"] == 1
    assert context["output_nets"][0]["driver_count"] == 1
    assert context["output_nets"][0]["pin_location_count"] == 4
    assert context["output_nets"][0]["hpwl_dbu"] == 200
    assert context["output_net_hpwl_dbu_max"] == 200
    assert context["signal_net_hpwl_dbu_max"] == 290
    assert context["signal_net_sink_count_max"] == 2
    assert [net["name"] for net in context["output_nets"]] == ["n0"]
    assert [net["name"] for net in context["signal_nets"]] == ["n0", "n_in"]


def test_context_filters_use_output_net_sinks_and_bterms():
    candidates = [_candidate(0, "u0", 5.0), _candidate(1, "u1", 4.0)]
    selected = [SelectedCandidate(candidates[0], 1.0), SelectedCandidate(candidates[1], 1.0)]
    contexts = {
        0: {
            "output_net_sink_count_max": 1,
            "output_net_bterm_count_max": 0,
            "output_net_span_x_dbu_max": 100,
            "output_net_span_y_dbu_max": 20,
            "signal_net_sink_count_max": 2,
            "signal_net_bterm_count_max": 0,
            "signal_net_hpwl_dbu_max": 150,
        },
        1: {
            "output_net_sink_count_max": 4,
            "output_net_bterm_count_max": 2,
            "output_net_hpwl_dbu_max": 300,
            "output_net_span_x_dbu_max": 280,
            "output_net_span_y_dbu_max": 20,
            "signal_net_sink_count_max": 8,
            "signal_net_bterm_count_max": 3,
            "signal_net_hpwl_dbu_max": 500,
        },
    }

    assert context_passes_filters(contexts[0], max_output_net_sinks=1, max_output_net_bterms=0)
    assert context_passes_filters(contexts[0], max_signal_net_sinks=2, max_signal_net_hpwl_dbu=150)
    assert not context_passes_filters(contexts[1], max_output_net_sinks=1)
    assert not context_passes_filters(contexts[1], max_output_net_bterms=1)
    assert not context_passes_filters(contexts[1], max_output_net_hpwl_dbu=200)
    assert not context_passes_filters(contexts[1], max_output_net_span_x_dbu=200)
    assert not context_passes_filters(contexts[1], max_signal_net_sinks=2)
    assert not context_passes_filters(contexts[1], max_signal_net_bterms=1)
    assert not context_passes_filters(contexts[1], max_signal_net_hpwl_dbu=200)
    assert context_passes_filters(contexts[1], max_output_net_span_y_dbu=20)
    assert [item.candidate.index for item in filter_selected_by_context(
        selected,
        contexts,
        max_output_net_sinks=1,
        max_output_net_bterms=0,
        max_output_net_span_x_dbu=150,
        max_signal_net_hpwl_dbu=200,
    )] == [0]


def test_context_selection_order_can_sort_by_route_context():
    candidates = [
        _candidate(0, "u0", 50.0, 1.0, current_area=2.0, candidate_area=1.0),
        _candidate(1, "u1", 20.0, 2.0, current_area=2.0, candidate_area=2.0),
        _candidate(2, "u2", 10.0, 1.0, current_area=2.0, candidate_area=2.0),
    ]
    selected = [SelectedCandidate(candidate, 1.0) for candidate in candidates]
    contexts = {
        0: {
            "output_net_bterm_count_max": 0,
            "output_net_sink_count_max": 3,
            "output_net_hpwl_dbu_max": 50,
            "signal_net_bterm_count_max": 0,
            "signal_net_sink_count_max": 5,
            "signal_net_hpwl_dbu_max": 500,
        },
        1: {
            "output_net_bterm_count_max": 0,
            "output_net_sink_count_max": 1,
            "output_net_hpwl_dbu_max": 200,
            "signal_net_bterm_count_max": 0,
            "signal_net_sink_count_max": 2,
            "signal_net_hpwl_dbu_max": 300,
        },
        2: {
            "output_net_bterm_count_max": 1,
            "output_net_sink_count_max": 1,
            "output_net_hpwl_dbu_max": 10,
            "signal_net_bterm_count_max": 0,
            "signal_net_sink_count_max": 1,
            "signal_net_hpwl_dbu_max": 700,
        },
    }

    hpwl_order = sort_selected_by_context(selected, contexts, context_selection_order="min_output_net_hpwl")
    route_order = sort_selected_by_context(selected, contexts, context_selection_order="route_stable_context")
    local_order = sort_selected_by_context(selected, contexts, context_selection_order="route_local_context")
    signal_order = sort_selected_by_context(
        selected,
        contexts,
        context_selection_order="signal_route_stable_context",
    )

    assert [item.candidate.index for item in hpwl_order] == [2, 0, 1]
    assert [item.candidate.index for item in route_order] == [1, 0, 2]
    assert [item.candidate.index for item in local_order] == [0, 1, 2]
    assert [item.candidate.index for item in signal_order] == [2, 1, 0]


def test_context_budget_limits_cumulative_route_risk_and_keeps_later_candidates():
    candidates = [
        _candidate(0, "u0", 50.0),
        _candidate(1, "u1", 40.0),
        _candidate(2, "u2", 30.0),
    ]
    selected = [SelectedCandidate(candidate, 1.0) for candidate in candidates]
    contexts = {
        0: {"output_net_sink_count_max": 1, "output_net_bterm_count_max": 0, "output_net_hpwl_dbu_max": 4000},
        1: {"output_net_sink_count_max": 1, "output_net_bterm_count_max": 0, "output_net_hpwl_dbu_max": 90000},
        2: {"output_net_sink_count_max": 1, "output_net_bterm_count_max": 0, "output_net_hpwl_dbu_max": 3000},
    }

    kept, summary = limit_selected_by_context_budgets(
        selected,
        contexts,
        max_output_net_hpwl_sum_dbu=10000,
        max_output_net_sinks_sum=3,
    )

    assert [item.candidate.index for item in kept] == [0, 2]
    assert summary["enabled"] is True
    assert summary["input_count"] == 3
    assert summary["kept_count"] == 2
    assert summary["rejected_count"] == 1
    assert summary["rejected_reason_counts"] == {"output_net_hpwl_dbu_sum_budget": 1}
    assert summary["totals"]["output_net_hpwl_dbu_sum"] == 7000
    assert summary["totals"]["output_net_sinks_sum"] == 2
    assert summary["rejected"][0]["instance"] == "u1"
    assert summary["mode"] == "prefix"


def test_context_budget_limits_cumulative_route_span():
    candidates = [
        _candidate(0, "u0", 50.0),
        _candidate(1, "u1", 40.0),
        _candidate(2, "u2", 30.0),
    ]
    selected = [SelectedCandidate(candidate, 1.0) for candidate in candidates]
    contexts = {
        0: {"output_net_span_x_dbu_max": 4000, "output_net_span_y_dbu_max": 1000},
        1: {"output_net_span_x_dbu_max": 7000, "output_net_span_y_dbu_max": 1000},
        2: {"output_net_span_x_dbu_max": 2000, "output_net_span_y_dbu_max": 9000},
    }

    kept, summary = limit_selected_by_context_budgets(
        selected,
        contexts,
        max_output_net_span_x_sum_dbu=6000,
        max_output_net_span_y_sum_dbu=3000,
    )

    assert [item.candidate.index for item in kept] == [0]
    assert summary["rejected_reason_counts"] == {
        "output_net_span_x_dbu_sum_budget": 1,
        "output_net_span_y_dbu_sum_budget": 1,
    }
    assert summary["totals"]["output_net_span_x_dbu_sum"] == 4000
    assert summary["totals"]["output_net_span_y_dbu_sum"] == 1000


def test_context_budget_limits_connected_signal_net_risk():
    candidates = [
        _candidate(0, "local", 50.0),
        _candidate(1, "input_wide", 40.0),
        _candidate(2, "local2", 30.0),
    ]
    selected = [SelectedCandidate(candidate, 1.0) for candidate in candidates]
    contexts = {
        0: {"signal_net_sink_count_max": 2, "signal_net_hpwl_dbu_max": 3000},
        1: {"signal_net_sink_count_max": 8, "signal_net_hpwl_dbu_max": 90000},
        2: {"signal_net_sink_count_max": 1, "signal_net_hpwl_dbu_max": 2500},
    }

    kept, summary = limit_selected_by_context_budgets(
        selected,
        contexts,
        max_signal_net_sinks_sum=4,
        max_signal_net_hpwl_sum_dbu=10000,
    )

    assert [item.candidate.index for item in kept] == [0, 2]
    assert summary["rejected_reason_counts"] == {
        "signal_net_sinks_sum_budget": 1,
        "signal_net_hpwl_dbu_sum_budget": 1,
    }
    assert summary["totals"]["signal_net_sinks_sum"] == 3
    assert summary["totals"]["signal_net_hpwl_dbu_sum"] == 5500


def test_context_budget_can_choose_leakage_optimal_subset():
    candidates = [
        _candidate(0, "local_low", 10.0),
        _candidate(1, "local_high", 35.0),
        _candidate(2, "wide_mid", 25.0),
    ]
    selected = [SelectedCandidate(candidate, 1.0) for candidate in candidates]
    contexts = {
        0: {"output_net_sink_count_max": 1, "output_net_bterm_count_max": 0, "output_net_hpwl_dbu_max": 3000},
        1: {"output_net_sink_count_max": 1, "output_net_bterm_count_max": 0, "output_net_hpwl_dbu_max": 4700},
        2: {"output_net_sink_count_max": 1, "output_net_bterm_count_max": 0, "output_net_hpwl_dbu_max": 86000},
    }

    kept, summary = limit_selected_by_context_budgets(
        selected,
        contexts,
        max_output_net_hpwl_sum_dbu=5000,
        max_output_net_sinks_sum=2,
        budget_mode="leakage_optimal",
    )

    assert [item.candidate.index for item in kept] == [1]
    assert summary["mode"] == "leakage_optimal"
    assert summary["enabled"] is True
    assert summary["input_count"] == 3
    assert summary["kept_count"] == 1
    assert summary["rejected_count"] == 2
    assert summary["rejected_reason_counts"] == {
        "not_in_leakage_optimal_subset": 1,
        "output_net_hpwl_dbu_sum_budget": 1,
    }
    assert summary["totals"]["output_net_hpwl_dbu_sum"] == 4700
    assert summary["totals"]["output_net_sinks_sum"] == 1
    assert summary["optimal_score"]["leakage_saved"] == 35.0


def test_context_budget_leakage_optimal_honors_route_span_caps():
    candidates = [
        _candidate(0, "wide_high", 60.0),
        _candidate(1, "local_pair_a", 35.0),
        _candidate(2, "local_pair_b", 30.0),
    ]
    selected = [SelectedCandidate(candidate, 1.0) for candidate in candidates]
    contexts = {
        0: {"output_net_span_x_dbu_max": 9000},
        1: {"output_net_span_x_dbu_max": 3000},
        2: {"output_net_span_x_dbu_max": 2000},
    }

    kept, summary = limit_selected_by_context_budgets(
        selected,
        contexts,
        max_output_net_span_x_sum_dbu=5000,
        budget_mode="leakage_optimal",
    )

    assert [item.candidate.index for item in kept] == [1, 2]
    assert summary["rejected_reason_counts"] == {"output_net_span_x_dbu_sum_budget": 1}
    assert summary["totals"]["output_net_span_x_dbu_sum"] == 5000
    assert summary["optimal_score"]["leakage_saved"] == 65.0


def test_selected_payload_can_attach_source_context():
    candidate = _candidate(0, "u0", 5.0)
    payload = selected_payload(
        [SelectedCandidate(candidate, 1.0)],
        {0: {"output_net_sink_count_max": 3}},
    )

    assert payload[0]["source_context"]["output_net_sink_count_max"] == 3


def test_load_solution_x_slices_conic_candidate_fraction_vector(tmp_path):
    path = tmp_path / "localgp.solution.npz"
    metadata = {
        "problem": {
            "metadata": {
                "variable_order": {
                    "candidate_fraction_start": 1,
                    "candidate_fraction_count": 3,
                }
            }
        }
    }
    np.savez_compressed(
        path,
        schema=np.asarray("gpu-boyd.conic.solution.v1"),
        success=np.asarray(True),
        x=np.asarray([99.0, 0.25, 1.0, 0.75, 42.0]),
        metadata_json=np.asarray(__import__("json").dumps(metadata)),
    )

    x = load_solution_x(path)

    np.testing.assert_allclose(x, [0.25, 1.0, 0.75])


def test_timing_gate_uses_picosecond_delta_limits():
    pre = {"setup_wns": -0.100, "setup_tns": -0.250, "hold_wns": 0.040, "hold_tns": 0.0}
    post = {"setup_wns": -0.1000000000000005, "setup_tns": -0.250, "hold_wns": 0.040 - 3.0e-12, "hold_tns": 0.0}

    result = timing_gate_result(
        pre,
        post,
        TimingGate(
            setup_wns_min_delta_ps=-0.001,
            setup_tns_min_delta_ps=-0.001,
            hold_wns_min_delta_ps=-5.0,
            hold_tns_min_delta_ps=-0.001,
        ),
    )

    assert result["ok"]
    assert round(result["deltas_ps"]["setup_wns"], 4) == -0.0005
    assert round(result["deltas_ps"]["hold_wns"], 4) == -3.0


def test_timing_gate_rejects_setup_regression():
    pre = {"setup_wns": -0.100, "setup_tns": -0.250, "hold_wns": 0.040, "hold_tns": 0.0}
    post = {"setup_wns": -0.100010, "setup_tns": -0.250, "hold_wns": 0.040, "hold_tns": 0.0}

    result = timing_gate_result(
        pre,
        post,
        TimingGate(
            setup_wns_min_delta_ps=-0.001,
            setup_tns_min_delta_ps=-0.001,
            hold_wns_min_delta_ps=-5.0,
            hold_tns_min_delta_ps=-0.001,
        ),
    )

    assert not result["ok"]
    assert not result["checks"]["setup_wns"]


def test_timing_gate_accepts_absolute_post_slack_limits():
    pre = {"setup_wns": -8.0e-12, "setup_tns": -20.0e-12, "hold_wns": 5.0e-12, "hold_tns": 0.0}
    post = {"setup_wns": -7.5e-12, "setup_tns": -19.0e-12, "hold_wns": 6.0e-12, "hold_tns": 0.0}

    result = timing_gate_result(
        pre,
        post,
        TimingGate(
            setup_wns_min_delta_ps=-0.001,
            setup_tns_min_delta_ps=-0.001,
            hold_wns_min_delta_ps=-5.0,
            hold_tns_min_delta_ps=-0.001,
            post_setup_wns_min_ps=-8.0,
            post_setup_tns_min_ps=-20.0,
            post_hold_wns_min_ps=0.0,
            post_hold_tns_min_ps=0.0,
        ),
    )

    assert result["ok"]
    assert result["post_ps"]["setup_wns"] == -7.5
    assert result["checks"]["post_setup_wns"]


def test_timing_gate_rejects_absolute_post_slack_limit():
    pre = {"setup_wns": -8.0e-12, "setup_tns": -20.0e-12, "hold_wns": 5.0e-12, "hold_tns": 0.0}
    post = {"setup_wns": -7.5e-12, "setup_tns": -19.0e-12, "hold_wns": 6.0e-12, "hold_tns": 0.0}

    result = timing_gate_result(
        pre,
        post,
        TimingGate(
            setup_wns_min_delta_ps=-0.001,
            setup_tns_min_delta_ps=-0.001,
            hold_wns_min_delta_ps=-5.0,
            hold_tns_min_delta_ps=-0.001,
            post_setup_wns_min_ps=0.0,
        ),
    )

    assert not result["ok"]
    assert result["checks"]["setup_wns"]
    assert not result["checks"]["post_setup_wns"]


def test_sta_candidate_audit_row_summarizes_single_swap_evaluation():
    candidate = replace(_candidate(4, "u4", 12.0, delta=3.5), timing_price_debt_leakage_units=2.0)
    selected = SelectedCandidate(candidate, 0.75)
    evaluation = {
        "ok": False,
        "reasons": ["timing_gate_failed"],
        "apply": {
            "attempted_swaps": 1,
            "applied_swaps": 1,
            "skipped_swaps": 0,
            "predicted_leakage_saved": 12.0,
            "skipped": [],
        },
        "timing_gate": {
            "ok": False,
            "deltas_ps": {
                "setup_wns": -4.25,
                "setup_tns": -1.5,
                "hold_wns": 0.0,
                "hold_tns": -0.5,
            },
            "post_ps": {"setup_wns": -7.0},
        },
        "check_placement": {"ok": True},
        "elapsed_seconds": 1.25,
    }

    row = sta_candidate_audit_row(selected, evaluation, {"output_net_hpwl_dbu_max": 100})

    assert row["index"] == 4
    assert row["timing_gate_ok"] is False
    assert row["ok"] is False
    assert row["setup_wns_regression_ps"] == 4.25
    assert row["setup_tns_regression_ps"] == 1.5
    assert row["hold_wns_regression_ps"] == 0.0
    assert row["hold_tns_regression_ps"] == 0.5
    assert row["setup_wns_regression_minus_predicted_max_delta_ps"] == 0.75
    assert row["weighted_timing_price_debt_leakage_units"] == 1.5
    assert row["check_placement_ok"] is True
    assert row["source_context"]["output_net_hpwl_dbu_max"] == 100


def test_sta_candidate_prefix_audit_row_summarizes_cumulative_evaluation():
    selected = [
        SelectedCandidate(_candidate(1, "u1", 10.0, delta=2.0), 1.0),
        SelectedCandidate(_candidate(2, "u2", 8.0, delta=3.0), 0.5),
    ]
    evaluation = {
        "ok": True,
        "reasons": [],
        "apply": {
            "attempted_swaps": 2,
            "applied_swaps": 2,
            "skipped_swaps": 0,
            "predicted_leakage_saved": 18.0,
            "skipped": [],
        },
        "timing_gate": {
            "ok": True,
            "deltas_ps": {
                "setup_wns": -1.25,
                "setup_tns": 0.0,
                "hold_wns": -0.5,
                "hold_tns": 0.0,
            },
            "post_ps": {"setup_wns": -6.0},
        },
        "check_placement": {"ok": True},
        "elapsed_seconds": 2.5,
    }

    row = sta_candidate_prefix_audit_row(selected, evaluation)

    assert row["count"] == 2
    assert row["indices"] == [1, 2]
    assert row["predicted_max_delta_ps_sum"] == 5.0
    assert row["predicted_leakage_saving_sum"] == 18.0
    assert row["weighted_leakage_saving_sum"] == 14.0
    assert row["setup_wns_regression_ps"] == 1.25
    assert row["setup_wns_regression_minus_predicted_max_delta_ps_sum"] == -3.75
    assert row["hold_wns_regression_ps"] == 0.5
    assert row["check_placement_ok"] is True


def test_select_sta_candidate_audit_subjects_supports_scopes_and_cap():
    pools = {
        "pre_context_selected": [SelectedCandidate(_candidate(0, "u0", 1.0), 1.0)],
        "context_selected": [SelectedCandidate(_candidate(1, "u1", 1.0), 1.0)],
        "ordered_context_selected": [
            SelectedCandidate(_candidate(2, "u2", 1.0), 1.0),
            SelectedCandidate(_candidate(3, "u3", 1.0), 1.0),
        ],
        "initial_selected": [SelectedCandidate(_candidate(4, "u4", 1.0), 1.0)],
        "final_selected": [SelectedCandidate(_candidate(5, "u5", 1.0), 1.0)],
    }

    final, final_requested = select_sta_candidate_audit_subjects("final", **pools)
    context, context_requested = select_sta_candidate_audit_subjects("context", max_count=1, **pools)
    pre_context, pre_context_requested = select_sta_candidate_audit_subjects("pre_context", **pools)

    assert final_requested == 1
    assert [item.candidate.index for item in final] == [5]
    assert context_requested == 2
    assert [item.candidate.index for item in context] == [2]
    assert pre_context_requested == 1
    assert [item.candidate.index for item in pre_context] == [0]


def test_filter_selected_by_sta_candidate_audit_keeps_only_passing_rows():
    selected = [
        SelectedCandidate(_candidate(0, "u0", 10.0), 1.0),
        SelectedCandidate(_candidate(1, "u1", 9.0), 1.0),
        SelectedCandidate(_candidate(2, "u2", 8.0), 1.0),
    ]
    rows = [
        {"index": 0, "ok": True, "reasons": []},
        {"index": 1, "ok": False, "reasons": ["timing_gate_failed"]},
    ]

    kept, summary = filter_selected_by_sta_candidate_audit(selected, rows)

    assert [item.candidate.index for item in kept] == [0]
    assert summary["input_count"] == 3
    assert summary["kept_count"] == 1
    assert summary["rejected_count"] == 2
    assert summary["rejected_reason_counts"] == {
        "timing_gate_failed": 1,
        "missing_candidate_sta_audit": 1,
    }
    assert summary["rejected"][0]["instance"] == "u1"
    assert summary["rejected"][1]["instance"] == "u2"


def test_find_largest_clean_prefix_linear_stops_at_first_failure():
    calls: list[int] = []

    def evaluate(count: int) -> dict[str, object]:
        calls.append(count)
        return {"count": count, "ok": count <= 3}

    best, evaluations = find_largest_clean_prefix(6, "linear", evaluate)

    assert best == 3
    assert calls == [1, 2, 3, 4]
    assert [item["count"] for item in evaluations] == calls


def test_find_largest_clean_prefix_binary_uses_monotone_gate():
    calls: list[int] = []

    def evaluate(count: int) -> dict[str, object]:
        calls.append(count)
        return {"count": count, "ok": count <= 20}

    best, evaluations = find_largest_clean_prefix(30, "binary", evaluate)

    assert best == 20
    assert calls == [15, 23, 19, 21, 20]
    assert [item["count"] for item in evaluations] == calls

from __future__ import annotations

from orfs.analyze_ppl_scale import PinSketch, classify_full_extract_risk, estimate_assignment_counts


def test_estimate_assignment_counts_reports_policy_sizes() -> None:
    pins = [
        PinSketch("a", "metal5", "left", mirrored_pin="b"),
        PinSketch("b", "metal5", "right", mirrored_pin="a"),
        PinSketch("c", "metal6", "top"),
        PinSketch("d", "metal6", "top"),
    ]

    estimate = estimate_assignment_counts(pins)

    assert estimate["pin_count"] == 4
    assert estimate["full_all_slots"]["variables"] == 16
    assert estimate["full_all_slots"]["rows_without_mirror"] == 8
    assert estimate["full_all_slots"]["mirror_pair_count"] == 1
    assert estimate["full_all_slots"]["estimated_mirror_rows_upper_bound"] == 4
    assert estimate["same_edge_only"]["variables"] == 6
    assert estimate["same_layer_only"]["variables"] == 8
    assert estimate["same_edge_and_layer"]["variables"] == 6
    assert estimate["risk"] == "small_full_extract_ok"


def test_classify_full_extract_risk_thresholds() -> None:
    assert classify_full_extract_risk(100_000) == "small_full_extract_ok"
    assert classify_full_extract_risk(100_001) == "medium_full_extract_ok"
    assert classify_full_extract_risk(1_000_001) == "large_use_timeout_or_pruning"
    assert classify_full_extract_risk(5_000_001) == "prune_before_full_extract"

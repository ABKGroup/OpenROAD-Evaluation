"""Summarize the study or compare new paired implementation records."""

import argparse
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from flows import analyze, archive, census
from modules import coverage, number, transfer
from project import read_csv


def full(tolerance):
    studies = transfer()
    results = archive(tolerance)
    indices = {key: sum(x[key] for x in studies.values()) for key in ("best", "typical", "by_name", "credit")}
    indices["multiple_names"] = sum(x["by_name"] for x in studies.values() if x["names"] > 1)
    return dict(modules=studies, effect_sums_pct_points=indices, flows=census(results),
                power_area_allowance_pct=tolerance,
                publications={str(y): coverage(y) for y in (2023, 2024, 2025)},
                local_2024=coverage(local=True), numerical_abstracts_2024=coverage(numeric=True),
                local_numerical_2024=coverage(numeric=True, local=True))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, help="run CSV with complete records")
    cli.add_argument("--pairs", type=Path, help="comparison CSV identifying matched arms")
    cli.add_argument("--details", action="store_true", help="emit all flow contrasts instead of summary")
    cli.add_argument("--allow-pct", default="0", help="percent increase allowed in mean area and power")
    args = cli.parse_args()
    if bool(args.runs) != bool(args.pairs):
        cli.error("--runs and --pairs must be supplied together")
    try:
        t = number(args.allow_pct)
        if args.runs:
            rows = analyze(read_csv(args.runs), read_csv(args.pairs), t)
            result = rows if args.details else dict(flows=census(rows), power_area_allowance_pct=t)
        else:
            result = archive(t) if args.details else full(t)
    except (KeyError, InvalidOperation, ValueError, OSError) as error:
        cli.error("Invalid measurement input: " + str(error))
    print(json.dumps(result, indent=2, default=lambda v: float(v) if isinstance(v, Decimal) else str(v),
                     allow_nan=False))


if __name__ == "__main__":
    main()

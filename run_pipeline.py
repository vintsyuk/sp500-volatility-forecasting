"""Run the whole project, or single stages.

Usage (from the full_project folder):
    python run_pipeline.py                      # all stages
    python run_pipeline.py --stage evaluate     # one stage (reads earlier outputs)
    python run_pipeline.py --stage forecast --stage evaluate
    python run_pipeline.py --refresh            # download fresh data first

Stages: data -> forecast -> evaluate -> risk -> report
The data stage reuses the raw snapshot in data/raw/ unless --refresh is given.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # scripts only write image files; notebooks keep inline plots

from volforecast.pipeline import STAGES, run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", action="append", choices=list(STAGES),
                        help="stage(s) to run; default: all, in order")
    parser.add_argument("--refresh", action="store_true", help="download fresh data from Yahoo Finance")
    args = parser.parse_args()
    stages = [s for s in STAGES if s in (args.stage or STAGES)]
    run(stages, refresh=args.refresh)


if __name__ == "__main__":
    main()

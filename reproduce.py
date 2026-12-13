#!/usr/bin/env python3
"""Reproduce every figure, table and quoted number of the paper.

    python reproduce.py                  everything, in paper order
    python reproduce.py figure_3         one display
    python reproduce.py --recompute      also rebuild the stored analyses from the data
    python reproduce.py --list           what there is to run

Results appear in results/. Analyses that take minutes are read from
precomputed/ unless --recompute is given; everything else is computed from
data/ each time.
"""

import argparse
import importlib
import time

DISPLAYS = [
    "figure_1",
    "figure_2",
    "figure_3",
    "figure_4",
    "extended_data_figure_1",
    "extended_data_figure_2",
    "extended_data_figure_3",
    "extended_data_figure_4",
    "extended_data_figure_5",
    "extended_data_table_1",
    "extended_data_table_2",
    "extended_data_table_3",
    "extended_data_table_4",
    "extended_data_table_5",
    "extended_data_table_6",
    "numbers_in_text",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("displays", nargs="*", metavar="display", help="displays to produce (default: all)")
    ap.add_argument("--recompute", action="store_true", help="rebuild stored analyses from the data")
    ap.add_argument("--list", action="store_true", help="list the displays and exit")
    args = ap.parse_args()
    if args.list:
        for name in DISPLAYS:
            doc = importlib.import_module(f"paper.{name}").__doc__.strip().splitlines()[0]
            print(f"{name:26s} {doc}")
        return
    unknown = [d for d in args.displays if d not in DISPLAYS]
    if unknown:
        ap.error(f"unknown display: {', '.join(unknown)}; see --list")
    from silicon_crowd import data, results

    data.verify_checksums()
    results.RECOMPUTE = args.recompute
    start = time.monotonic()
    for name in args.displays or DISPLAYS:
        print(f"\n== {name}", flush=True)
        importlib.import_module(f"paper.{name}").main()
    print(f"\nDone in {(time.monotonic() - start) / 60:.1f} min. Results are in results/.")


if __name__ == "__main__":
    main()

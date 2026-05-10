"""
sweep_recent_window.py -- run compare_predictors logic at multiple
recent_window values to test whether caveat 2 (predictor trained at
recent_window=8 vs simulator default 64) explains the Stage 2
heuristic-vs-learned regression.

For each recent_window in {8, 16, 32, 64}, runs heuristic + learned
at the standard 5 capacities and prints a per-window block. Final
summary tabulates the smallest N' for which learned beats
heuristic@(window, 128) at each window value.

Usage:
  python scripts/sweep_recent_window.py
  python scripts/sweep_recent_window.py --json-out sweep_rw.json --quiet
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from kelle_simulator.config import MODELS
from kelle_simulator.run_simulation import (
    DEFAULT_PREDICTOR_MODELS_DIR,
    _resolve_models_dir,
)
from scripts.compare_predictors import (
    CAPACITIES,
    _run_one,
    _print_table,
    _decide,
    _print_footer,
)


RECENT_WINDOWS: List[int] = [8, 16, 32, 64]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Sweep --recent-window to test whether caveat 2 "
                    "explains the heuristic-vs-learned gap.")
    p.add_argument("--model",   default="opt-125m", choices=list(MODELS.keys()))
    p.add_argument("--prompt",  type=int, default=128)
    p.add_argument("--generate", type=int, default=64)
    p.add_argument("--predictor-models-dir", type=str, default=None,
                   help=f"Default: {DEFAULT_PREDICTOR_MODELS_DIR}")
    p.add_argument("--json-out", type=str, default=None)
    p.add_argument("--quiet",   action="store_true",
                   help="Suppress per-run progress lines.")
    return p


def _print_summary(per_window: Dict[int, Dict]) -> None:
    print()
    print("=" * 96)
    print("SUMMARY -- learned vs heuristic@(window, N'=128) across recent_window")
    print("=" * 96)
    smallest_hdr = "smallest Nprime learned <= heur@128"
    learn_hdr = "learn evict @ Nprime"
    print(f"{'recent_window':>14} | {'heur evict@128':>14} | "
          f"{smallest_hdr:>36} | {learn_hdr:>20}")
    print("-" * 96)
    for rw in RECENT_WINDOWS:
        heur = per_window[rw]["heuristic"]
        learn = per_window[rw]["learned"]
        decision = per_window[rw]["decision"]
        baseline = decision["baseline_evictions_at_128"]
        winner = decision["smallest_match_or_beat"]
        winner_str = str(winner) if winner is not None else "NONE in sweep"
        learn_evict = (learn[winner]["eviction_events"]
                       if winner is not None else
                       min(learn[c]["eviction_events"] for c in CAPACITIES))
        print(f"{rw:>14} | {baseline:>14} | "
              f"{winner_str:>36} | {learn_evict:>20}")
    print("=" * 96)
    print()


def main() -> None:
    args = build_parser().parse_args()
    models_dir = _resolve_models_dir(args.predictor_models_dir)

    per_window: Dict[int, Dict] = {}

    for rw in RECENT_WINDOWS:
        print()
        print("#" * 96)
        print(f"# recent_window = {rw}")
        print("#" * 96)

        heur: Dict[int, Dict] = {}
        learn: Dict[int, Dict] = {}

        for cap in CAPACITIES:
            if not args.quiet:
                print(f"[heuristic rw={rw}] cap={cap} ...", flush=True)
            heur[cap] = _run_one(args.model, cap, args.prompt, args.generate,
                                 "heuristic", None, rw)
            if not args.quiet:
                print(f"  -> evictions={heur[cap]['eviction_events']}  "
                      f"decode_ms={heur[cap]['decode_ms']:.2f}  "
                      f"wall={heur[cap]['wall_clock_s']:.1f}s")

        for cap in CAPACITIES:
            if not args.quiet:
                print(f"[learned   rw={rw}] cap={cap} ...", flush=True)
            learn[cap] = _run_one(args.model, cap, args.prompt, args.generate,
                                  "learned", models_dir, rw)
            if not args.quiet:
                print(f"  -> evictions={learn[cap]['eviction_events']}  "
                      f"decode_ms={learn[cap]['decode_ms']:.2f}  "
                      f"wall={learn[cap]['wall_clock_s']:.1f}s")

        _print_table(heur, learn)
        decision = _decide(heur, learn)
        _print_footer(heur, learn, decision)

        per_window[rw] = {
            "heuristic": heur,
            "learned":   learn,
            "decision":  decision,
        }

    _print_summary(per_window)

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({
                "model": args.model,
                "prompt": args.prompt,
                "generate": args.generate,
                "recent_windows": RECENT_WINDOWS,
                "capacities": CAPACITIES,
                "predictor_models_dir": str(models_dir),
                "per_window": {str(rw): per_window[rw] for rw in RECENT_WINDOWS},
            }, f, indent=2)
        print(f"Results written to {args.json_out}")


if __name__ == "__main__":
    main()

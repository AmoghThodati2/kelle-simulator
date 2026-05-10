"""
compare_predictors.py -- run --sweep-kv-capacity in heuristic and learned
modes and emit a side-by-side table plus a decision footer.

Decision metric: smallest N' at which learned eviction_events <= heuristic
eviction_events at N'=128.

Usage:
  python scripts/compare_predictors.py
  python scripts/compare_predictors.py --predictor-models-dir /path/to/models
  python scripts/compare_predictors.py --json-out compare.json --quiet
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from kelle_simulator.config import MODELS, HardwareConfig
from kelle_simulator.simulator import KelleSimulator
from kelle_simulator.run_simulation import (
    DEFAULT_PREDICTOR_MODELS_DIR,
    _resolve_models_dir,
)


CAPACITIES: List[int] = [32, 64, 128, 256, 512]


def _run_one(model_key: str,
             cap: int,
             prompt: int,
             generate: int,
             predictor: str,
             models_dir: Optional[Path],
             recent_window: int = 64) -> Dict:
    model_cfg = MODELS[model_key]
    hw = HardwareConfig(
        kv_cache_capacity_tokens=cap,
        recent_window_tokens=recent_window,
    )
    t0 = time.perf_counter()
    sim = KelleSimulator(model_cfg, hw,
                         predictor=predictor,
                         predictor_models_dir=models_dir)
    sim.simulate(prompt, generate, verbose=False)
    wall = time.perf_counter() - t0
    s = sim.stats
    return {
        "capacity": cap,
        "recent_window":    recent_window,
        "eviction_events":  s.eviction_events,
        "recompute_events": s.recompute_events,
        "decode_ms":        s.decode_latency_ms,
        "energy_uj":        s.total_energy_pj / 1e6,
        "throughput_tps":   s.throughput_tokens_per_sec(),
        "wall_clock_s":     wall,
    }


def _print_table(heur: Dict[int, Dict], learn: Dict[int, Dict]) -> None:
    print()
    print("Heuristic vs Learned predictor -- KV-cache capacity sweep")
    print("=" * 96)
    print(f"{'Cap':>5} | {'Evictions':>21} | {'Decode ms':>21} | {'Energy uJ':>21}")
    print(f"{'':>5} | {'heur':>10} {'learned':>10} | "
          f"{'heur':>10} {'learned':>10} | {'heur':>10} {'learned':>10}")
    print("-" * 96)
    for cap in CAPACITIES:
        h, l = heur[cap], learn[cap]
        print(f"{cap:>5} | "
              f"{h['eviction_events']:>10} {l['eviction_events']:>10} | "
              f"{h['decode_ms']:>10.3f} {l['decode_ms']:>10.3f} | "
              f"{h['energy_uj']:>10.2f} {l['energy_uj']:>10.2f}")
    print("=" * 96)


def _decide(heur: Dict[int, Dict], learn: Dict[int, Dict]) -> Dict:
    baseline = heur[128]["eviction_events"]
    winner: Optional[int] = None
    for cap in sorted(CAPACITIES):
        if learn[cap]["eviction_events"] <= baseline:
            winner = cap
            break
    return {"baseline_evictions_at_128": baseline, "smallest_match_or_beat": winner}


def _print_footer(heur: Dict[int, Dict],
                  learn: Dict[int, Dict],
                  decision: Dict) -> None:
    baseline = decision["baseline_evictions_at_128"]
    winner = decision["smallest_match_or_beat"]
    print()
    print(f"Decision metric: eviction_events")
    print(f"  heuristic@128 baseline = {baseline}")
    if winner is None:
        print(f"  learned: NO break-even within {CAPACITIES} "
              f"(min learned evictions = "
              f"{min(learn[c]['eviction_events'] for c in CAPACITIES)})")
    else:
        l = learn[winner]
        h = heur[winner]
        print(f"  learned: smallest N' with evictions <= {baseline}: {winner}  "
              f"(learned evictions = {l['eviction_events']})")
        print(f"  at N'={winner}: decode_ms heur/learned = "
              f"{h['decode_ms']:.3f} / {l['decode_ms']:.3f}  "
              f"({l['decode_ms']/h['decode_ms']:.2f}x)")
        print(f"  at N'={winner}: energy_uJ heur/learned = "
              f"{h['energy_uj']:.2f} / {l['energy_uj']:.2f}  "
              f"({l['energy_uj']/h['energy_uj']:.2f}x)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare heuristic and learned token-importance predictors "
                    "over a KV-cache capacity sweep.")
    p.add_argument("--model",   default="opt-125m", choices=list(MODELS.keys()))
    p.add_argument("--prompt",  type=int, default=128)
    p.add_argument("--generate", type=int, default=64)
    p.add_argument("--predictor-models-dir", type=str, default=None,
                   help=f"Default: {DEFAULT_PREDICTOR_MODELS_DIR}")
    p.add_argument("--recent-window", type=int, default=64,
                   help="Recent-token window size (default: 64).")
    p.add_argument("--json-out", type=str, default=None)
    p.add_argument("--quiet",   action="store_true",
                   help="Suppress per-run progress lines.")
    return p


def main() -> None:
    args = build_parser().parse_args()
    models_dir = _resolve_models_dir(args.predictor_models_dir)

    heur: Dict[int, Dict] = {}
    learn: Dict[int, Dict] = {}

    for cap in CAPACITIES:
        if not args.quiet:
            print(f"[heuristic] cap={cap} ...", flush=True)
        heur[cap] = _run_one(args.model, cap, args.prompt, args.generate,
                             "heuristic", None, args.recent_window)
        if not args.quiet:
            print(f"  -> evictions={heur[cap]['eviction_events']}  "
                  f"decode_ms={heur[cap]['decode_ms']:.2f}  "
                  f"wall={heur[cap]['wall_clock_s']:.1f}s")

    for cap in CAPACITIES:
        if not args.quiet:
            print(f"[learned]   cap={cap} ...", flush=True)
        learn[cap] = _run_one(args.model, cap, args.prompt, args.generate,
                              "learned", models_dir, args.recent_window)
        if not args.quiet:
            print(f"  -> evictions={learn[cap]['eviction_events']}  "
                  f"decode_ms={learn[cap]['decode_ms']:.2f}  "
                  f"wall={learn[cap]['wall_clock_s']:.1f}s")

    _print_table(heur, learn)
    decision = _decide(heur, learn)
    _print_footer(heur, learn, decision)

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({
                "model": args.model,
                "prompt": args.prompt,
                "generate": args.generate,
                "recent_window": args.recent_window,
                "capacities": CAPACITIES,
                "predictor_models_dir": str(models_dir),
                "heuristic": heur,
                "learned":   learn,
                "decision":  decision,
            }, f, indent=2)
        print(f"\nResults written to {args.json_out}")


if __name__ == "__main__":
    main()

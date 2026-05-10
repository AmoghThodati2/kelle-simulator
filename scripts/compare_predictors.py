"""
compare_predictors.py -- run --sweep-kv-capacity in heuristic and learned
modes and emit a side-by-side table plus a decision footer.

Decision metric: smallest N' at which learned decode_ms <= heuristic
decode_ms at N'=128 (primary). energy_uJ at the matching N' reported as
a secondary check; eviction_events kept in the table for context.

What this comparison IS: a within-simulator apples-to-apples cost
comparison. Both modes go through the same _decode_step path; the
only differences are the per-head attention-weight callback and the
KV-cache capacity. decode_ms charges all RSA / SFU / eDRAM / DRAM /
refresh / recompute cycles.

What this comparison is NOT: a deployment cost. The learned predictor
runs on the host CPU in this Python prototype (~12 ms/step, 144 calls
x ~82 us at OPT-125M) and the simulator charges ZERO cycles for it.
A real chip needs an on-die MLP inference block with its own area/
power/latency budget; that cost is not in the model. Treat any
'learned wins' result as 'on Kelle assuming an oracle predictor'.

Restrictions: results above are for OPT-125M, prompt 128, generate 64.
The predictor was trained on SmolLM 30Lx9H (caveat 1 in simulator.py)
so the rel_layer/rel_head features see a different distribution here.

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
    """
    Primary metric: decode_ms vs heur@N'=128 (the original Stage 2 baseline).
    Secondary metric: energy_uJ vs the same baseline.

    Returns the smallest N' for which learned decode_ms <= heur@128 decode_ms,
    and reports the energy_uJ ratio at that N' as a secondary check.
    """
    baseline_decode = heur[128]["decode_ms"]
    baseline_energy = heur[128]["energy_uj"]
    winner: Optional[int] = None
    for cap in sorted(CAPACITIES):
        if learn[cap]["decode_ms"] <= baseline_decode:
            winner = cap
            break
    return {
        "baseline_decode_ms_at_128":  baseline_decode,
        "baseline_energy_uj_at_128":  baseline_energy,
        "smallest_match_or_beat":     winner,
    }


def _print_footer(heur: Dict[int, Dict],
                  learn: Dict[int, Dict],
                  decision: Dict) -> None:
    bd = decision["baseline_decode_ms_at_128"]
    be = decision["baseline_energy_uj_at_128"]
    winner = decision["smallest_match_or_beat"]
    print()
    print(f"Decision metric: decode_ms (primary) + energy_uJ (secondary)")
    print(f"  heuristic@128 baseline: decode_ms={bd:.3f}  energy_uJ={be:.2f}")
    if winner is None:
        min_dec = min(learn[c]['decode_ms'] for c in CAPACITIES)
        min_dec_cap = min(CAPACITIES,
                          key=lambda c: learn[c]['decode_ms'])
        print(f"  learned: NO N' in {CAPACITIES} matches heur@128 decode "
              f"(min learned decode_ms = {min_dec:.3f} at N'={min_dec_cap})")
    else:
        l = learn[winner]
        h = heur[winner]
        print(f"  learned: smallest N' with decode_ms <= {bd:.3f}: {winner}  "
              f"(learned decode_ms = {l['decode_ms']:.3f}, "
              f"{l['decode_ms']/bd:.2f}x baseline)")
        print(f"  at N'={winner}: energy_uJ heur/learned = "
              f"{h['energy_uj']:.2f} / {l['energy_uj']:.2f}  "
              f"({l['energy_uj']/h['energy_uj']:.2f}x same-N), "
              f"learned/baseline = {l['energy_uj']/be:.2f}x")
        print(f"  at N'={winner}: eviction_events heur/learned = "
              f"{h['eviction_events']} / {l['eviction_events']}  "
              f"(reported for context; not the decision metric)")
    print()
    print("  Caveat: predictor compute is not charged into decode_ms. "
          "Treat any 'learned wins' result as 'on Kelle with an oracle "
          "predictor'. See module docstring.")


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

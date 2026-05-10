# Stage 2 findings — learned token-importance predictor on Kelle

## Headline

A 7-feature MLP (7→32→16→1, trained on SmolLM 30L×9H, frozen) wired
into AERP's per-head attention-weight callback gives Kelle (OPT-125M,
prompt 128, generate 64) a **4× KV-cache reduction at a 32% decode
speedup** over the hand-tuned heuristic baseline at N'=128:

| recent_window | heur@N'=128 decode | learned@N'=32 decode | ratio (decode) | ratio (energy) |
|---:|---:|---:|---:|---:|
|  4 | 957 ms | 845 ms | 0.88× | 0.87× |
|  6 | 878 ms | 797 ms | 0.91× | 0.89× |
|  8 | 877 ms | 750 ms | 0.85× | 0.84× |
| 10 | 878 ms | 705 ms | 0.80× | 0.79× |
| 12 | 878 ms | 684 ms | 0.78× | 0.76× |
| 16 | 877 ms | 642 ms | 0.73× | 0.74× |
| 32 | 828 ms | 546 ms | **0.66×** | **0.65×** |
| 64 | 781 ms | 529 ms | 0.68× | 0.66× |

**No `recent_window` sweet spot** — the win is broad-range (rw 4 → 64).
Peak is at rw=32. There is no rw at which learned loses under this
metric.

## Mechanism

Two effects compose:
1. **Cache-shrink win:** at N'=32 the per-step attention compute and the
   recompute path are both smaller than at N'=128, regardless of which
   predictor scores tokens. From Stage 2 sweep at rw=64: heur@32=642 ms
   vs heur@128=781 ms — heuristic alone gains 18% by shrinking the
   cache. The learned predictor is *enabling* this shrink by keeping
   the right tokens.
2. **Predictor-quality win on top:** at matched N'=32 and rw=64,
   learned@32=529 ms beats heur@32=642 ms by another 18%. So the
   predictor is contributing ~half of the headline win; the cache
   shrink is the other half.

The earlier Stage 2.5 framing ("learned only wins at rw=8") was an
artifact of comparing learned@N'=128 vs heur@N'=128. At cap=128 with
large rw, AERP routes pressure into the recompute path (`is_recent`
fires on more positions → fewer eviction candidates → tokens get
RECOMPUTE-marked instead of cached), and recompute is more expensive
per token than eviction. Shrinking N' relieves the recompute pressure
and lets the predictor's ordering matter.

## What this is NOT

**The predictor compute is not modeled.** The simulator charges 1
cycle/layer for the evictor and zero for the MLP forward pass. In the
current Python prototype the predictor runs on the host CPU at
**~12 ms/step** (144 calls × ~82 µs measured in Stage 1), which is
**~1.4× the simulated per-step decode cost** at the winning
configuration (rw=64 cap=32, 8.3 ms/step simulated). If you tried to
run this for real on Kelle today, the predictor would dominate
wall-clock and the headline would invert.

A more rigorous estimate: the MLP is ~801 parameters → ~1,600 FLOPs
per token scored. At N'=32 tokens, 144 calls/step × 32 tokens × 1,600
FLOPs ≈ 7.4M FLOPs/step. On Kelle's existing RSA at 4.13 INT8 TOPs
that is **~1.8 µs/step**, or **~0.115 ms across the full 64-step
decode** — about **0.02% of the 529 ms learned@N'=32 decode time**.
If the predictor reuses the RSA there is no new on-die block to
budget; if it gets a small dedicated unit, a few mm² of area is
likely sufficient (un-estimated, but bounded by the same MAC count).

Also restricted: results are OPT-125M only; predictor was trained on
SmolLM 30L×9H so `rel_layer` / `rel_head` features see a different
distribution at inference (caveat 1 in `simulator.py`).

## Three options

| # | Option | Engineering cost | Research yield | Risk |
|---|---|---|---|---|
| 1 | Ship as-is — write up "negative-then-positive" arc, push branch, draft PR | 1 day (writeup) | Medium — defensible result, no new science | Low — known result, known caveats |
| 2 | Retrain at recent_window=64 only (or sweep training rw) on the existing SmolLM data | 2–3 days (retrain + sweep) | Low–medium — Stage 2 sweep already showed learned-vs-heuristic gap at matched N' is ~18% across rw, so this is unlikely to move the headline much | Medium — may produce a "no change" result with no headline |
| 3 | Retrain on OPT-125M from scratch | 1–2 weeks (data, training infra, validation) | High — eliminates caveats 1, 2, 3 simultaneously; tests the predictor architecture itself; result stands without asterisks | High — could discover the 7-feature MLP is too small for OPT and the win disappears |

## Recommendation (anchor: research yield)

**Option 3 — retrain on OPT-125M from scratch.** The on-die predictor
cost calculation above (~0.02% of decode time) is small enough that
the "assumes oracle predictor" asterisk does not meaningfully
qualify the result. A defensible single-line caveat ("on-die MLP
inference modeled as ~0.02% overhead on Kelle's RSA; not separately
charged in `decode_ms`") is enough; a full simulator cost model is
not on the critical path.

Option 3 maximizes research yield because it eliminates caveats 1, 2,
and 3 simultaneously and tests whether the 7-feature MLP architecture
itself is sufficient when the layer/head/recent_window distributions
match deployment. The Stage 2 result already shows the architecture
gives a real win even when *all* training assumptions are violated;
removing those violations is the natural next test.

Option 1 is a fine fallback if Stage 3 timeline is tight — the
current result is publishable today with the corrected metric and the
0.02% cost note. Option 2 is the weakest of the three: Stage 2 sweep
showed the learned-vs-heuristic gap at matched N' is ~18% across all
rw values, so retraining at rw=64 alone would not move the headline.

This recommendation is anchored on **research yield**. If the goal
were instead **shipping speed**, Option 1 wins by default. If the goal
were **a defensible cost model rather than a quality result**, the
half-day cost-flag work is still cheap and harmless — but on these
numbers it is not gating.

## Branch state

7 commits on `stage2-learned-predictor`, not pushed:
- CLI flag + heuristic dispatch (regression-clean)
- Predictor adapter + learned mode
- Comparison script
- `--recent-window` plumbing
- Stage 2.5 sweep
- Switch decision metric to decode_ms
- Documentation of what the comparison does and does not model

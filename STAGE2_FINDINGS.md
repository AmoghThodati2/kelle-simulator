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

A hypothetical on-die MLP block (752 MACs × 144 calls = 108K MACs/step)
would cost ~14–108 µs/step at 1 GHz depending on parallelism (~0.1%
overhead — negligible). But that block does not exist in the Kelle
spec; adding it has its own area / power / latency cost that no one
has estimated.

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

**Option 3, but precede it with a half-day of simulator work to add a
predictor cost model.** Without that, any Stage 3 retrain inherits the
"assumes oracle predictor on chip" asterisk and the headline number
will keep needing a paragraph of explanation. Two concrete things to
add to the simulator:

1. A `--predictor-cycles-per-call N` flag that charges N cycles per
   `_attn_weight_fn(...)` call, defaulting to 0 (today's behavior).
   Lets the user dial in a hardware-MLP cost estimate and see the
   sensitivity.
2. A printed line in `print_summary` showing total predictor cycles
   and their share of decode_ms, so the cost is never invisible.

Once that exists, Option 3 produces a result that stands on its own:
"a properly-trained MLP, charged at a realistic hardware cost, gives
an N% decode speedup at M× cache reduction on OPT-125M."

Option 1 is a fine fallback if Option 3's cost is too high; the
result is publishable today as a single-page negative-result-corrected
finding. Option 2 is the weakest of the three — the marginal gain over
Option 1 doesn't justify the retrain cost.

This recommendation is anchored on **research yield**. If the goal
were instead **shipping speed**, Option 1 wins by default. If the goal
were **predictor quality alone** (independent of Kelle), Option 3 is
still right but the simulator cost model is unnecessary.

## Branch state

7 commits on `stage2-learned-predictor`, not pushed:
- CLI flag + heuristic dispatch (regression-clean)
- Predictor adapter + learned mode
- Comparison script
- `--recent-window` plumbing
- Stage 2.5 sweep
- Switch decision metric to decode_ms
- Documentation of what the comparison does and does not model

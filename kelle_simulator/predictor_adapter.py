"""
Adapter that lifts the learned token-importance predictor (Stage 1, separate
repo) into the simulator's per-head attention-weight callback contract.

Loaded only when --predictor learned. Heuristic mode never imports torch.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Optional, Tuple


def build_learned_fn(
    n_layers: int,
    n_heads: int,
    models_dir: Optional[Path],
) -> Tuple[object, Callable]:
    """
    Construct the learned predictor once and return (instance, callable).

    The returned callable matches simulator._head_attention_weights's
    signature: (sorted_token_ids, layer, head, initial_preserved,
    recent_window) -> dict[int, float] summing to 1.0.
    """
    if sys.version_info < (3, 10):
        raise RuntimeError(
            f"Learned predictor requires Python 3.10+; current is "
            f"{sys.version.split()[0]}. Use a venv built with "
            "`python3.11 -m venv .venv`."
        )
    if models_dir is None:
        raise ValueError(
            "predictor_models_dir must be set when predictor='learned'."
        )

    from token_importance.predictor import TokenImportancePredictor

    predictor = TokenImportancePredictor(
        n_layers=n_layers,
        n_heads=n_heads,
        models_dir=Path(models_dir),
    )
    return predictor, predictor

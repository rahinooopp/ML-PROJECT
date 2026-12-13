"""Module 2 configuration.

One frozen dataclass holds every tunable value, so training, serving and the
tests read the same numbers. Section numbers refer to the Module 2 Reference.

Values marked (Phase N) are starting points that a later phase will decide.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# backend/modules/module2_text/config.py  ->  MODULE_DIR.parents[2] is the repo root
MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parents[2]


# LoRA target sets for XLM-R/RoBERTa (module paths: roberta.encoder.layer.N...). Adapter size = 4 bytes x
# (LoRA weights + 592,130 head weights) for the base model:
#   q,v r=16 (default) 4.7 MB | LORA_ATTENTION r=32  11.8 MB | LORA_ALL_LINEAR r=16  13.0 MB
#   LORA_ALL_LINEAR r=32 would be 23.6 MB and break the 20 MB limit (REQ-8).
LORA_ATTENTION = r".*encoder\.layer\.\d+\.attention\.(self\.(query|key|value)|output\.dense)"
LORA_ALL_LINEAR = (r".*encoder\.layer\.\d+\.(attention\.self\.(query|key|value)|attention\.output\.dense"
                   r"|intermediate\.dense|output\.dense)")


@dataclass(frozen=True)
class Module2Config:
    # ---- contract (section 2) ------------------------------------------------
    module_name: str = "module_2_text"
    top_k_details: int = 10          # size of xai_data.details
    explain_min_p: float = 0.30      # run Captum only at or above this P(scam)
    prob_decimals: int = 6

    # ---- cleaning (section 3) --------------------------------------------------
    max_chars: int = 50_000          # hard cut before any processing
    url_token: str = "[URL]"

    # ---- model (section 4) -----------------------------------------------------
    base_model: str = "xlm-roberta-base"
    max_length: int = 256            # (Phase 2) smallest of 128/256/384/512 with <=5% truncated
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple = ("query", "value")
    lora_target_regex: str | None = None     # if set, used instead of lora_target_modules (see LORA_* above)
    num_labels: int = 2

    # ---- training (section 4) --------------------------------------------------
    seed: int = 42
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_epochs: int = 3
    early_stop_patience: int = 2     # in evaluations
    batch_size: int = 16
    grad_accum_steps: int = 2        # effective batch 32
    eval_every_steps: int = 200
    ema_decay: float = 0.0           # >0: evaluate and save a moving average of the trainable weights (0.995 ~ last 200 steps)
    min_arabic_share_train: float = 0.25   # oversample Arabic below this

    # ---- explainability (section 6) --------------------------------------------
    ig_n_steps: int = 20

    # ---- paths (section 9) -----------------------------------------------------
    weights_dir: Path = MODULE_DIR / "weights"
    # Base model cache lives outside git; list it in .gitignore.
    model_cache_dir: Path = REPO_ROOT / ".model_cache"


CFG = Module2Config()

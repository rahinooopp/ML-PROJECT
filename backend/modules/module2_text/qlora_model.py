"""XLM-RoBERTa-base with a LoRA adapter (Reference section 4).

`build_training_model(quantize_4bit=...)` is the single switch between the two training methods:
  * quantize_4bit=True   QLoRA: 4-bit NF4 base, double quantization, fp16 compute (a T4 has no bf16)
  * quantize_4bit=False  LoRA on a 16-bit-class base (fp32 weights, fp16 autocast during training)
Both train the same ~1.18M parameters: LoRA on attention query and value (589,824) plus the
classification head (592,130). Ablation A4 compares them.

`bitsandbytes` is imported only inside the 4-bit branch, so the Windows laptop never needs it.
`load_inference_model` always loads the base in full precision, applies the adapter and merges it
(`merge_and_unload`), which is the serving configuration the final numbers must come from (E8).
"""
from __future__ import annotations

from pathlib import Path

from .config import CFG, Module2Config

EXPECTED_TRAINABLE = 589_824 + 592_130       # section 4: LoRA matrices + classifier head


def build_training_model(cfg: Module2Config = CFG, quantize_4bit: bool = True, device: str = "cuda"):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification

    kwargs: dict = {"num_labels": cfg.num_labels}
    if quantize_4bit:
        import bitsandbytes  # noqa: F401  (imported here only, never at module level)
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=["classifier"])   # a quantized head cannot be copied by PEFT's modules_to_save (bitsandbytes assertion)
        kwargs["device_map"] = {"": 0}
    model = AutoModelForSequenceClassification.from_pretrained(cfg.base_model, **kwargs)
    if quantize_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias="none",
                      task_type=TaskType.SEQ_CLS, target_modules=cfg.lora_target_regex or list(cfg.lora_target_modules),
                      modules_to_save=["classifier"])
    model = get_peft_model(model, lora)
    if not quantize_4bit:
        model.to(device)
    return model


def count_parameters(model) -> dict[str, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"trainable": trainable, "total": sum(p.numel() for p in model.parameters())}


def check_parameter_count(model, expected: int | None = EXPECTED_TRAINABLE, tolerance: float = 0.02) -> dict[str, int]:
    """Smoke test: trainable parameters should match the doc's 589,824 + 592,130 for the default config.
    Pass expected=None for experiments with other ranks, targets or backbones (the counts are just returned)."""
    counts = count_parameters(model)
    if expected is not None and abs(counts["trainable"] - expected) > tolerance * expected:
        raise AssertionError(f"trainable parameters {counts['trainable']:,}, expected about {expected:,}")
    return counts


def adapter_size_mb(adapter_dir: str | Path) -> float:
    """S2: the adapter folder must stay at or below 20 MB."""
    return sum(f.stat().st_size for f in Path(adapter_dir).rglob("*") if f.is_file()) / 1e6


def load_inference_model(adapter_dir: str | Path, cfg: Module2Config = CFG, device: str = "cpu"):
    """Serving configuration: full-precision base + adapter, merged, eval mode."""
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification

    base = AutoModelForSequenceClassification.from_pretrained(cfg.base_model, num_labels=cfg.num_labels)
    model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    return model.eval().to(device)

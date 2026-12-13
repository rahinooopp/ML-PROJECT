"""LoRA target regexes, adapter-size arithmetic and compare_runs (no torch needed)."""
import json
import re
import tempfile
from pathlib import Path

from backend.modules.module2_text import config as cfgmod
from backend.modules.module2_text.training import train


def _xlmr_module_names(layers=12):
    names = ["roberta.embeddings.word_embeddings", "classifier.dense", "classifier.out_proj"]
    for i in range(layers):
        p = f"roberta.encoder.layer.{i}"
        names += [f"{p}.attention.self.query", f"{p}.attention.self.key", f"{p}.attention.self.value",
                  f"{p}.attention.self.dropout", f"{p}.attention.output.dense", f"{p}.attention.output.LayerNorm",
                  f"{p}.intermediate.dense", f"{p}.output.dense", f"{p}.output.LayerNorm"]
    return names


def test_regexes_select_exactly_the_intended_linear_layers_and_never_the_head():
    names = _xlmr_module_names()
    for prefix in ("", "base_model.model."):                          # PEFT may match with or without a prefix
        att = [n for n in names if re.fullmatch(cfgmod.LORA_ATTENTION, prefix + n)]
        allin = [n for n in names if re.fullmatch(cfgmod.LORA_ALL_LINEAR, prefix + n)]
        assert len(att) == 12 * 4 and len(allin) == 12 * 6
        assert not any(n.startswith("classifier") or "embeddings" in n or "LayerNorm" in n or "dropout" in n for n in allin)
        assert set(att) <= set(allin)


def test_adapter_size_arithmetic_matches_the_numbers_quoted_to_the_team():
    head = 592_130
    mb = lambda lora: 4 * (lora + head) / 1e6
    per_layer_attention = 4 * 1536            # q, k, v, output: (768 + 768) * r each
    per_layer_all = per_layer_attention + 2 * 3840
    assert 12 * 2 * 1536 * 16 == 589_824 and round(mb(589_824), 1) == 4.7              # the default
    assert round(mb(12 * per_layer_attention * 32), 1) == 11.8                          # r=32 attention
    assert round(mb(12 * per_layer_all * 16), 1) == 13.0                                # r=16 all linear
    assert mb(12 * per_layer_all * 32) > 20                                             # r=32 all linear breaks REQ-8


def test_default_config_is_unchanged_and_regex_is_optional():
    assert cfgmod.CFG.lora_target_regex is None and cfgmod.CFG.lora_target_modules == ("query", "value")
    import dataclasses
    assert dataclasses.replace(cfgmod.CFG, lora_r=32, lora_target_regex=cfgmod.LORA_ATTENTION).lora_r == 32


def test_compare_runs_picks_best_evaluation_per_run_and_sorts():
    with tempfile.TemporaryDirectory() as d:
        for name, scores, r in (("run_a", [0.90, 0.93, 0.92], "16"), ("run_b", [0.95], "32")):
            (Path(d) / name).mkdir()
            hist = [{"step": 200 * (i + 1), "score": s, "f1_latin": s + 0.01, "f1_ar": s - 0.02,
                     "val_roc_auc": 0.99, "val_loss": 0.1, "gap": 0.01} for i, s in enumerate(scores)]
            rec = {"run_name": name, "quantize_4bit": False, "max_length": 256, "truncation": "head",
                   "config": {"lora_r": r, "learning_rate": "0.0002", "base_model": "xlm-roberta-base",
                             "lora_target_regex": "None"}, "history": hist}
            (Path(d) / name / "run_record.json").write_text(json.dumps(rec))
        table = train.compare_runs(d)
    assert table["run"].tolist() == ["run_b", "run_a"]
    assert table.loc[1, "best_step"] == 400 and table.loc[1, "score"] == 0.93
    assert train.compare_runs("/nonexistent").empty

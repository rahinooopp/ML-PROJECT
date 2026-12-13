# Module 2: Text Scam Detector (hand-off)

One public function: `predict_text(email_body, explain=True)`. It takes ONE string (an email body, English, Arabic or mixed;
HTML, URLs and zero-width characters are cleaned inside) and returns ONE plain dict. It never raises.
Model: XLM-RoBERTa-base + a LoRA adapter (about 4.7 MB, in `weights/`), merged at load time. Everything runs locally.

## Set up (3 steps)
1. `pip install -r requirements-module2.txt` (on a Windows CPU laptop install torch from the CPU index first, see the file).
2. Keep this whole folder: `backend/modules/module2_text/` including `weights/`.
3. FIRST RUN ONLY needs internet: it downloads the base model `xlm-roberta-base` (about 1.1 GB) into the Hugging Face cache.
   After that set the environment variable `HF_HUB_OFFLINE=1` and nothing leaves the machine.

For the demo set the environment variable `MODULE2_REQUIRE_MODEL=1`: if the `weights/` folder was not copied, start-up then fails
with a clear error instead of silently answering with the development stub.

Quick check from the repo root: `python -m backend.modules.module2_text "Your account has been suspended. Verify now"`

## Using it in FastAPI (main.py)
```python
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from backend.modules.module2_text import predict_text, load_engine

@asynccontextmanager
async def lifespan(app):
    load_engine()                      # loads the model once (about 10-30 s); do this at start-up, not on the first request
    yield

app = FastAPI(lifespan=lifespan)

async def text_module(body: str) -> dict:
    # predict_text blocks the CPU, so run it in a thread; several calls at once are safe
    return await asyncio.get_running_loop().run_in_executor(None, predict_text, body)
```

## What comes back
```json
{"module_name": "module_2_text", "probability": 0.998, "status": "success",
 "xai_data": {"type": "token_attribution", "details": {}, "words": []},
 "meta": {"lang": "latin", "n_tokens": 143, "truncated": false, "latency_ms": 412, "engine": "qlora", "explained": false}}
```
| status | probability | Module 5 should |
|---|---|---|
| `success` | float 0..1 (P(scam)) | use it as P_text, Has_Text_Flag = 1 |
| `no_input` (empty, only URLs, only HTML, None) | `null` | P_text = 0, Has_Text_Flag = 0 |
| `error` (wrong type, model not loadable, any exception) | `null` | treat as missing; the dict has a `message` |

`meta.lang` is `latin`, `ar`, `mixed` or `other`; `meta.truncated` is true when the email was longer than 256 tokens
(only the first 256 are read; the rest does not influence the score).

## IMPORTANT: there are no word highlights in this release
Explainability (Captum) was not built. `xai_data.details` and `xai_data.words` are always empty and `meta.explained` is `false`.
The UI must handle that: if `meta.explained` is false, show the probability and the module card without red highlights.
The field names are unchanged, so highlights can be added later without touching the UI contract.

## Speed
The first call after start-up is slow if `load_engine()` was not called. On one slow CPU thread (Colab) one email at 256 tokens took
about 0.7 s; a GPU is much faster. Measure on the demo laptop. Longer emails are cut at 256 tokens, so speed does not grow with length.

## Files
| File | Role |
|---|---|
| `inference.py` | `predict_text`, `load_engine`, the engines (real model, and a stub used only when `weights/manifest.json` is missing) |
| `preprocess.py` | text cleaning and language detection (pure Python) |
| `tokenizer.py`, `qlora_model.py` | tokenizer wrapper and model loading (merges the adapter) |
| `weights/` | `adapter_model.safetensors`, `adapter_config.json`, `manifest.json` (hash, config, max_length) |
| `training/` | data, training and evaluation code (not needed at runtime) |

## Known limits (be honest in the demo)
* Trained on public datasets: English mostly older, Enron-era mail; Arabic data is small and mostly translated or synthetic.
  Modern, fluent phishing was not measured. Treat the score as a signal for the fusion step, not as a verdict.
* About half of the remaining English mistakes on validation looked like label problems in the source data (spam labelled as phishing and the reverse).
* `weights/manifest.json` names the training run that produced the adapter (`xlmr_qlora_...` = QLoRA with a 4-bit base, `xlmr_lora16_...` = LoRA on a 16-bit base). Either way the adapter is merged into a full-precision base at load time.
* `meta.engine` is `qlora` for the real model (the name fixed by the contract); `stub` means no weights were found.

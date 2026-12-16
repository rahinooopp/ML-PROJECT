import io
import threading
from contextlib import asynccontextmanager
from typing import Any, Optional
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from config import settings
from modules.module1_network.inference import get_engine as get_network_engine, predict_network
from modules.module2_text.inference import load_engine as load_text_engine, predict_text
from modules.module3_url.inference import predict_url
from modules.module5_master_brain import analyze_multimodal


def _warmup_engines() -> None:
    try:
        get_network_engine()
    except Exception:
        pass
    try:
        load_text_engine()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_warmup_engines, daemon=True).start()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class UnifiedAnalysisRequest(BaseModel):
    url: Optional[str] = None
    text: Optional[str] = None
    network_flow: Optional[dict[str, Any]] = None
    explain: bool = True


@app.get("/", include_in_schema=False)
def root_redirect():
    return RedirectResponse(url="/docs")


@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "platform": settings.app_name,
        "version": settings.app_version,
        "modules": {
            "module_1_network": "ready",
            "module_2_text": "ready",
            "module_3_url": "ready",
            "module_5_master_brain": "ready",
        },
    }


@app.post("/api/analyze")
def analyze_threat(payload: UnifiedAnalysisRequest):
    results = []

    if payload.network_flow is not None:
        results.append(predict_network(payload.network_flow))

    if payload.text is not None and payload.text.strip():
        results.append(predict_text(payload.text, explain=payload.explain))

    if payload.url is not None and payload.url.strip():
        results.append(predict_url(payload.url))

    if not results:
        raise HTTPException(
            status_code=400,
            detail="Please provide at least one input: url, text, or network_flow.",
        )

    return analyze_multimodal(results)


@app.post("/api/analyze/full-with-csv")
async def analyze_with_network_csv(
    url: Optional[str] = Form(None),
    text: Optional[str] = Form(None),
    explain: bool = Form(True),
    network_csv: Optional[UploadFile] = File(None),
):
    results = []

    if network_csv is not None:
        content = await network_csv.read()
        if content:
            text_stream = io.StringIO(content.decode("utf-8", errors="ignore"))
            first_line = pd.read_csv(text_stream, nrows=1, header=None)
            text_stream.seek(0)
            from modules.module1_network.model import RAW_COLUMNS

            if str(first_line.iloc[0, 0]).strip() == "duration":
                df = pd.read_csv(text_stream)
            else:
                num_cols = first_line.shape[1]
                if num_cols == len(RAW_COLUMNS) + 1:
                    df = pd.read_csv(text_stream, names=RAW_COLUMNS + ["label"])
                else:
                    df = pd.read_csv(text_stream, names=RAW_COLUMNS[:num_cols])
            results.append(predict_network(df))

    if text is not None and text.strip():
        results.append(predict_text(text, explain=explain))

    if url is not None and url.strip():
        results.append(predict_url(url))

    if not results:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one input (url, text, or network_csv).",
        )

    return analyze_multimodal(results)
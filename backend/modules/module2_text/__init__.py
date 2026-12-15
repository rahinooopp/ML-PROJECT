"""Module 2: Text Scam Detector. Public entry points: predict_text and load_engine."""
from .inference import load_engine, predict_text

__all__ = ["predict_text", "load_engine"]

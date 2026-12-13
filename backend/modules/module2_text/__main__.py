"""Smoke test: python -m backend.modules.module2_text "some email text" """
import json
import sys

from .inference import predict_text

body = " ".join(sys.argv[1:]) or "Your account has been suspended. Verify now: http://evil.example/login"
print(json.dumps(predict_text(body), ensure_ascii=False, indent=2))

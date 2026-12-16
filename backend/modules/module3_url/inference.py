import json
import time
from urllib.parse import urlparse
import joblib
import pandas as pd

try:
    from .config import MODEL_PATH, CLASSES_PATH, TRUSTED_ROOT_DOMAINS
    from .feature_extractor import extract_url_features, extract_features_batch, strip_protocol
except ImportError:
    from config import MODEL_PATH, CLASSES_PATH, TRUSTED_ROOT_DOMAINS
    from feature_extractor import extract_url_features, extract_features_batch, strip_protocol


class URLThreatPredictor:
    def __init__(self, model_path=MODEL_PATH, classes_path=CLASSES_PATH):
        if not model_path.exists() or not classes_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {model_path}. Run train.py first."
            )
        self.model = joblib.load(model_path)
        with open(classes_path, "r", encoding="utf-8") as f:
            self.classes = json.load(f)

    def _is_trusted_domain(self, url: str) -> bool:
        clean = strip_protocol(url)
        try:
            hostname = urlparse(f"http://{clean}").netloc.split(":")[0]
        except ValueError:
            return False
        for trusted in TRUSTED_ROOT_DOMAINS:
            if hostname == trusted or hostname.endswith(f".{trusted}"):
                return True
        return False

    def _classify_risk_level(self, is_malicious: bool, threat_score: float) -> str:
        if not is_malicious and threat_score < 0.30:
            return "Safe"
        if threat_score < 0.55:
            return "Low"
        if threat_score < 0.75:
            return "Medium"
        if threat_score < 0.90:
            return "High"
        return "Critical"

    def _extract_indicators(self, features: dict) -> tuple[list, dict]:
        indicators = []
        details = {}
        if features.get("has_ip") == 1:
            indicators.append("Uses raw IP address instead of domain name")
            details["raw_ip_address"] = 0.95
        if features.get("has_brand_impersonation") == 1:
            indicators.append("Possible brand impersonation in unofficial domain")
            details["brand_impersonation"] = 0.92
        if features.get("is_shortened") == 1:
            indicators.append("Uses URL shortening service to mask destination")
            details["url_shortener"] = 0.75
        if features.get("has_dangerous_ext") == 1:
            indicators.append("Points to executable or archive file extension")
            details["dangerous_extension"] = 0.96
        if features.get("has_suspicious_tld") == 1:
            indicators.append("Uses high-risk Top-Level Domain (TLD)")
            details["suspicious_tld"] = 0.70
        if features.get("has_malformed_url") == 1:
            indicators.append("Contains malformed or non-standard URL syntax")
            details["malformed_syntax"] = 0.85
        if features.get("suspicious_word_count", 0) > 0:
            count = features["suspicious_word_count"]
            indicators.append(f"Contains {count} suspicious keyword(s)")
            details["suspicious_keywords"] = round(min(1.0, 0.45 + 0.15 * count), 4)
        if features.get("url_length", 0) > 75:
            indicators.append("Abnormally long URL structure")
            details["excessive_url_length"] = 0.65
        if features.get("hostname_entropy", 0) > 3.8:
            indicators.append("High domain randomness (potential DGA)")
            details["high_domain_entropy"] = 0.80
        return indicators, details

    def _format_prediction(self, url: str, features: dict, probs, start_time: float) -> dict:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        if self._is_trusted_domain(url):
            prob_dict = {cls_name: 0.0 for cls_name in self.classes}
            if "benign" in prob_dict:
                prob_dict["benign"] = 1.0
            return {
                "module_name": "module_3_url",
                "probability": 0.0,
                "status": "success",
                "xai_data": {
                    "type": "url_lexical_indicators",
                    "details": {"verified_trusted_domain": 1.0},
                    "indicators": ["Verified trusted root domain"],
                },
                "meta": {
                    "url": str(url).strip(),
                    "predicted_class": "benign",
                    "is_malicious": False,
                    "confidence": 1.0,
                    "risk_level": "Safe",
                    "probabilities": prob_dict,
                    "latency_ms": latency_ms,
                },
            }

        prob_dict = {
            cls_name: round(float(prob), 4)
            for cls_name, prob in zip(self.classes, probs)
        }
        pred_idx = int(probs.argmax())
        predicted_class = self.classes[pred_idx]
        confidence = round(float(probs[pred_idx]), 4)

        benign_prob = prob_dict.get("benign", 0.0)
        threat_score = round(max(0.0, min(1.0, 1.0 - benign_prob)), 4)
        is_malicious = predicted_class != "benign"
        risk_level = self._classify_risk_level(is_malicious, threat_score)
        indicators, details = self._extract_indicators(features)

        return {
            "module_name": "module_3_url",
            "probability": threat_score,
            "status": "success",
            "xai_data": {
                "type": "url_lexical_indicators",
                "details": details,
                "indicators": indicators,
            },
            "meta": {
                "url": str(url).strip(),
                "predicted_class": predicted_class,
                "is_malicious": is_malicious,
                "confidence": confidence,
                "risk_level": risk_level,
                "probabilities": prob_dict,
                "latency_ms": latency_ms,
            },
        }

    def predict(self, url: str) -> dict:
        start_time = time.perf_counter()
        if url is None or not str(url).strip():
            return {
                "module_name": "module_3_url",
                "probability": None,
                "status": "no_input",
                "xai_data": {"type": "url_lexical_indicators", "details": {}, "indicators": []},
                "meta": {},
            }
        try:
            features = extract_url_features(url)
            features_df = pd.DataFrame([features])
            if hasattr(self.model, "feature_name_"):
                features_df = features_df[self.model.feature_name_]
            probs = self.model.predict_proba(features_df)[0]
            return self._format_prediction(url, features, probs, start_time)
        except Exception as exc:
            return {
                "module_name": "module_3_url",
                "probability": None,
                "status": "error",
                "xai_data": {"type": "url_lexical_indicators", "details": {}, "indicators": []},
                "meta": {"error_message": f"{type(exc).__name__}: {exc}"},
            }


_predictor_instance = None


def predict_url(url: str) -> dict:
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = URLThreatPredictor()
    return _predictor_instance.predict(url)
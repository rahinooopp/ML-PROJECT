import json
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

    def _extract_indicators(self, features: dict) -> list:
        indicators = []
        if features.get("has_ip") == 1:
            indicators.append("Uses raw IP address instead of domain name")
        if features.get("has_brand_impersonation") == 1:
            indicators.append("Possible brand impersonation in unofficial domain")
        if features.get("is_shortened") == 1:
            indicators.append("Uses URL shortening service to mask destination")
        if features.get("has_dangerous_ext") == 1:
            indicators.append("Points to executable or archive file extension")
        if features.get("has_suspicious_tld") == 1:
            indicators.append("Uses high-risk Top-Level Domain (TLD)")
        if features.get("has_malformed_url") == 1:
            indicators.append("Contains malformed or non-standard URL syntax")
        if features.get("suspicious_word_count", 0) > 0:
            indicators.append(f"Contains {features['suspicious_word_count']} suspicious keyword(s)")
        if features.get("url_length", 0) > 75:
            indicators.append("Abnormally long URL structure")
        if features.get("hostname_entropy", 0) > 3.8:
            indicators.append("High domain randomness (potential DGA)")
        return indicators

    def _format_prediction(self, url: str, features: dict, probs) -> dict:
        if self._is_trusted_domain(url):
            prob_dict = {cls_name: 0.0 for cls_name in self.classes}
            if "benign" in prob_dict:
                prob_dict["benign"] = 1.0
            return {
                "module": "module3_url",
                "url": str(url).strip(),
                "predicted_class": "benign",
                "is_malicious": False,
                "confidence": 1.0,
                "threat_score": 0.0,
                "risk_level": "Safe",
                "probabilities": prob_dict,
                "indicators": ["Verified trusted root domain"],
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

        return {
            "module": "module3_url",
            "url": str(url).strip(),
            "predicted_class": predicted_class,
            "is_malicious": is_malicious,
            "confidence": confidence,
            "threat_score": threat_score,
            "risk_level": risk_level,
            "probabilities": prob_dict,
            "indicators": self._extract_indicators(features),
        }

    def predict(self, url: str) -> dict:
        features = extract_url_features(url)
        features_df = pd.DataFrame([features])
        if hasattr(self.model, "feature_name_"):
            features_df = features_df[self.model.feature_name_]
        probs = self.model.predict_proba(features_df)[0]
        return self._format_prediction(url, features, probs)

    def predict_batch(self, urls: list) -> list:
        if not urls:
            return []
        features_df = extract_features_batch(urls)
        if hasattr(self.model, "feature_name_"):
            features_df = features_df[self.model.feature_name_]
        all_probs = self.model.predict_proba(features_df)
        features_records = features_df.to_dict(orient="records")
        return [
            self._format_prediction(url, feat, probs)
            for url, feat, probs in zip(urls, features_records, all_probs)
        ]


_predictor_instance = None


def predict_url(url: str) -> dict:
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = URLThreatPredictor()
    return _predictor_instance.predict(url)


if __name__ == "__main__":
    test_urls = [
        "https://www.google.com/search?q=machine+learning",
        "br-icloud.com.br",
        "http://www.garage-pirenne.be/index.php?option=com_content&view=article",
        "http://192.168.1.50/update/paypal/login.exe",
    ]

    predictor = URLThreatPredictor()
    results = predictor.predict_batch(test_urls)
    print(json.dumps(results, indent=2))
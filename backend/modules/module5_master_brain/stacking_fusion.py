import json
import math
import time
from pathlib import Path
import joblib
import numpy as np

try:
    from .conformal import ConformalPredictor
except ImportError:
    from conformal import ConformalPredictor

META_MODEL_PATH = Path(__file__).resolve().parent / "weights" / "stacking_meta_model.joblib"

MODULE_PRIOR_WEIGHTS = {
    "module_1_network": 0.34,
    "module_2_text": 0.33,
    "module_3_url": 0.33,
}


def _logit(p: float) -> float:
    clipped = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(clipped / (1.0 - clipped))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


class StackingFusionEngine:
    def __init__(self, alpha: float = 0.05, meta_model_path: Path = META_MODEL_PATH):
        self.conformal = ConformalPredictor(alpha=alpha)
        self.meta_model_path = Path(meta_model_path)
        self.meta_model = None
        if self.meta_model_path.exists():
            self.meta_model = joblib.load(self.meta_model_path)

    def _classify_risk_level(self, threat_score: float) -> str:
        if threat_score < 0.30:
            return "Safe"
        if threat_score < 0.55:
            return "Low"
        if threat_score < 0.75:
            return "Medium"
        if threat_score < 0.90:
            return "High"
        return "Critical"

    def _fuse_probabilities(self, active_outputs: dict[str, dict]) -> tuple[float, str, dict]:
        if not active_outputs:
            return 0.0, "no_active_modules", {}

        if (
            self.meta_model is not None
            and len(active_outputs) == 3
            and all(k in active_outputs for k in MODULE_PRIOR_WEIGHTS)
        ):
            p1 = float(active_outputs["module_1_network"]["probability"])
            p2 = float(active_outputs["module_2_text"]["probability"])
            p3 = float(active_outputs["module_3_url"]["probability"])
            features = np.array([[p1, p2, p3, max(p1, p2, p3), p1 * p2, p2 * p3]], dtype=float)
            fused_p = float(self.meta_model.predict_proba(features)[0, 1])
            weights_used = {"module_1_network": 0.34, "module_2_text": 0.33, "module_3_url": 0.33}
            return round(fused_p, 4), "trained_stacking_meta_learner", weights_used

        raw_weights = {
            mod_name: MODULE_PRIOR_WEIGHTS.get(mod_name, 0.33)
            for mod_name in active_outputs
        }
        weight_sum = sum(raw_weights.values())
        norm_weights = {k: round(v / weight_sum, 4) for k, v in raw_weights.items()}

        weighted_logit = sum(
            norm_weights[mod_name] * _logit(float(out["probability"]))
            for mod_name, out in active_outputs.items()
        )

        high_threat_count = sum(
            1 for out in active_outputs.values() if float(out["probability"]) >= 0.65
        )
        synergy_boost = 0.45 * (high_threat_count - 1) if high_threat_count >= 2 else 0.0

        fused_p = _sigmoid(weighted_logit + synergy_boost)
        return round(fused_p, 4), "log_odds_dynamic_stacking", norm_weights

    def _aggregate_xai(self, active_outputs: dict[str, dict]) -> list[dict]:
        unified_evidence = []
        for mod_name, out in active_outputs.items():
            xai = out.get("xai_data", {})
            details = xai.get("details", {})
            for feature_name, score in details.items():
                unified_evidence.append({
                    "source_module": mod_name,
                    "factor": str(feature_name),
                    "impact_score": round(float(score), 4),
                })
            for indicator in xai.get("indicators", []):
                if not details:
                    unified_evidence.append({
                        "source_module": mod_name,
                        "factor": str(indicator),
                        "impact_score": round(float(out.get("probability") or 0.5), 4),
                    })

        unified_evidence.sort(key=lambda item: item["impact_score"], reverse=True)
        return unified_evidence[:10]

    def fuse(self, module_results: list[dict]) -> dict:
        start_time = time.perf_counter()

        active_outputs = {}
        module_statuses = {}

        for res in module_results:
            mod_name = res.get("module_name", "unknown_module")
            status = res.get("status", "error")
            prob = res.get("probability")
            err_msg = res.get("message") or res.get("meta", {}).get("error_message")
            module_statuses[mod_name] = {
                "status": status,
                "probability": prob,
                "message": err_msg,
                "meta": res.get("meta", {}),
                "xai_data": res.get("xai_data", {}),
            }
            if status == "success" and prob is not None:
                active_outputs[mod_name] = res

        if not active_outputs:
            return {
                "status": "no_input",
                "final_verdict": "No Valid Input Provided",
                "is_malicious": False,
                "fused_threat_probability": 0.0,
                "risk_level": "Safe",
                "active_modules": [],
                "conformal_prediction": None,
                "unified_xai_evidence": [],
                "module_breakdown": module_statuses,
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
            }

        fused_prob, fusion_strategy, weights_used = self._fuse_probabilities(active_outputs)
        is_malicious = fused_prob >= 0.50
        risk_level = self._classify_risk_level(fused_prob)
        conformal_result = self.conformal.predict_set(fused_prob)
        unified_xai = self._aggregate_xai(active_outputs)

        if conformal_result["needs_human_review"]:
            final_verdict = "Suspicious - Analyst Review Required"
        elif is_malicious:
            final_verdict = "Malicious Threat Detected"
        else:
            final_verdict = "Safe / Benign"

        return {
            "status": "success",
            "final_verdict": final_verdict,
            "is_malicious": is_malicious,
            "fused_threat_probability": fused_prob,
            "risk_level": risk_level,
            "active_modules": list(active_outputs.keys()),
            "fusion_metadata": {
                "strategy": fusion_strategy,
                "applied_weights": weights_used,
            },
            "conformal_prediction": conformal_result,
            "unified_xai_evidence": unified_xai,
            "module_breakdown": module_statuses,
            "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
        }


_fusion_instance = None


def analyze_multimodal(module_results: list[dict]) -> dict:
    global _fusion_instance
    if _fusion_instance is None:
        _fusion_instance = StackingFusionEngine()
    return _fusion_instance.fuse(module_results)
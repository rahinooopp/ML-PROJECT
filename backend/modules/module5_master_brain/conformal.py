import json
import math
from pathlib import Path
import numpy as np

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parent / "weights" / "conformal_calibration.json"


class ConformalPredictor:
    def __init__(self, alpha: float = 0.05, calibration_path: Path = DEFAULT_CALIBRATION_PATH):
        self.alpha = float(alpha)
        self.calibration_path = Path(calibration_path)
        self.q_hat = 0.62
        self.is_calibrated = False
        self._load_calibration()

    def _load_calibration(self) -> None:
        if self.calibration_path.exists():
            data = json.loads(self.calibration_path.read_text(encoding="utf-8"))
            self.q_hat = float(data.get("q_hat", self.q_hat))
            self.alpha = float(data.get("alpha", self.alpha))
            self.is_calibrated = True

    def calibrate(self, probabilities: list[float], true_labels: list[int], save: bool = True) -> float:
        probs = np.asarray(probabilities, dtype=float)
        labels = np.asarray(true_labels, dtype=int)
        n = len(probs)
        if n == 0:
            raise ValueError("Calibration dataset cannot be empty.")

        non_conformity_scores = np.where(labels == 1, 1.0 - probs, probs)
        level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat = float(np.quantile(non_conformity_scores, level, method="higher"))
        self.is_calibrated = True

        if save:
            self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "alpha": self.alpha,
                "coverage_target": round(1.0 - self.alpha, 4),
                "q_hat": round(self.q_hat, 6),
                "n_calibration_samples": int(n),
            }
            self.calibration_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        return self.q_hat

    def predict_set(self, threat_probability: float) -> dict:
        p = max(0.0, min(1.0, float(threat_probability)))
        score_malicious = 1.0 - p
        score_safe = p

        prediction_set = []
        if score_safe <= self.q_hat:
            prediction_set.append("Safe")
        if score_malicious <= self.q_hat:
            prediction_set.append("Malicious")

        if not prediction_set:
            prediction_set.append("Malicious" if p >= 0.5 else "Safe")

        is_ambiguous = len(prediction_set) > 1
        if is_ambiguous:
            certainty_status = "Ambiguous - Needs Human Review"
        elif prediction_set[0] == "Malicious":
            certainty_status = "Confirmed Threat"
        else:
            certainty_status = "Confirmed Safe"

        confidence_margin = round(abs(p - 0.5) * 2.0, 4)

        return {
            "prediction_set": prediction_set,
            "set_size": len(prediction_set),
            "coverage_guarantee": round(1.0 - self.alpha, 4),
            "alpha": self.alpha,
            "non_conformity_scores": {
                "Safe": round(score_safe, 4),
                "Malicious": round(score_malicious, 4),
            },
            "q_hat_threshold": round(self.q_hat, 4),
            "is_ambiguous": is_ambiguous,
            "needs_human_review": is_ambiguous,
            "certainty_status": certainty_status,
            "confidence_margin": confidence_margin,
        }
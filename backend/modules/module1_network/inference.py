import os
import time
import json
import numpy as np
import pandas as pd

try:
    from .model import NetworkThreatModel, RAW_COLUMNS, BASE_DIR
except ImportError:
    from model import NetworkThreatModel, RAW_COLUMNS, BASE_DIR
_engine = None


def get_engine() -> NetworkThreatModel:
    global _engine
    if _engine is None:
        _engine = NetworkThreatModel()
    return _engine


def _load_input_as_dataframe(input_data) -> pd.DataFrame:
    if isinstance(input_data, pd.DataFrame):
        return input_data.copy()
    if isinstance(input_data, dict):
        return pd.DataFrame([input_data])
    if isinstance(input_data, str):
        first_line = pd.read_csv(input_data, nrows=1, header=None)
        if first_line.iloc[0, 0] == 'duration':
            return pd.read_csv(input_data)
        num_cols = first_line.shape[1]
        if num_cols == len(RAW_COLUMNS) + 1:
            return pd.read_csv(input_data, names=RAW_COLUMNS + ['label'])
        return pd.read_csv(input_data, names=RAW_COLUMNS[:num_cols])
    raise ValueError("Unsupported input format for network analysis.")


def _compute_xai_features(engine: NetworkThreatModel, processed_df: pd.DataFrame, target_row_idx: int) -> dict:
    if not hasattr(engine.model, 'feature_importances_'):
        return {}

    importances = engine.model.feature_importances_
    row_values = processed_df.iloc[target_row_idx].values.astype(float)
    z_scores = np.abs((row_values - engine.scaler.mean_) / (engine.scaler.scale_ + 1e-9))
    weighted_scores = importances * (1.0 + np.minimum(z_scores, 5.0))

    total = np.sum(weighted_scores)
    if total > 0:
        weighted_scores = weighted_scores / total

    top_indices = np.argsort(weighted_scores)[::-1][:5]
    xai_details = {
        engine.feature_columns[i]: round(float(weighted_scores[i]), 4)
        for i in top_indices
    }
    return xai_details


def predict_network(input_data) -> dict:
    start_time = time.time()
    try:
        df = _load_input_as_dataframe(input_data)
        if df.empty:
            return {
                "module_name": "module_1_network",
                "probability": 0.0,
                "status": "no_input",
                "xai_data": {"type": "feature_importance", "details": {}},
                "meta": {}
            }

        engine = get_engine()
        processed_df, preds_labels, probs = engine.predict_dataframe(df)

        classes = list(engine.target_encoder.classes_)
        normal_idx = classes.index('Normal')
        threat_probs = 1.0 - probs[:, normal_idx]

        max_idx = int(np.argmax(threat_probs))
        overall_threat_prob = float(threat_probs[max_idx])
        top_category = str(preds_labels[max_idx])

        unique, counts = np.unique(preds_labels, return_counts=True)
        breakdown = {str(k): int(v) for k, v in zip(unique, counts)}
        malicious_count = int(sum(v for k, v in breakdown.items() if k != 'Normal'))

        xai_details = _compute_xai_features(engine, processed_df, max_idx)
        latency_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "module_name": "module_1_network",
            "probability": round(overall_threat_prob, 4),
            "status": "success",
            "xai_data": {
                "type": "feature_importance",
                "details": xai_details
            },
            "meta": {
                "predicted_category": top_category,
                "total_flows_analyzed": int(len(df)),
                "malicious_flows_count": malicious_count,
                "category_breakdown": breakdown,
                "latency_ms": latency_ms
            }
        }

    except Exception as e:
        return {
            "module_name": "module_1_network",
            "probability": 0.0,
            "status": "error",
            "xai_data": {"type": "feature_importance", "details": {}},
            "meta": {"error_message": str(e)}
        }


if __name__ == "__main__":
    sample_file = os.path.join(BASE_DIR, 'data', 'kddcup.data_10_percent_corrected')
    raw_sample = pd.read_csv(sample_file, names=RAW_COLUMNS + ['label'], nrows=5000)
    test_batch = pd.concat([
        raw_sample[raw_sample['label'] == 'normal.'].head(3),
        raw_sample[raw_sample['label'] == 'neptune.'].head(2)
    ], ignore_index=True)

    result = predict_network(test_batch)
    print(json.dumps(result, indent=2))
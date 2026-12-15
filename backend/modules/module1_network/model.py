import os
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, 'weights')

RAW_COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate'
]


class NetworkThreatModel:
    def __init__(self):
        self.model = joblib.load(os.path.join(WEIGHTS_DIR, 'best_network_model.joblib'))
        self.encoders = joblib.load(os.path.join(WEIGHTS_DIR, 'encoders.joblib'))
        self.feature_columns = joblib.load(os.path.join(WEIGHTS_DIR, 'feature_columns.joblib'))
        self.target_encoder = joblib.load(os.path.join(WEIGHTS_DIR, 'target_encoder.joblib'))
        self.scaler = joblib.load(os.path.join(WEIGHTS_DIR, 'scaler.joblib'))

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()

        for col in ['label', 'attack_category']:
            if col in data.columns:
                data.drop(columns=[col], inplace=True)

        for col, encoder in self.encoders.items():
            if col in data.columns:
                known_classes = set(encoder.classes_)
                data[col] = data[col].astype(str).apply(
                    lambda val: encoder.transform([val])[0] if val in known_classes else 0
                )

        for col in self.feature_columns:
            if col not in data.columns:
                data[col] = 0

        data = data[self.feature_columns]
        data = data.apply(pd.to_numeric, errors='coerce').fillna(0)
        return data

    def predict_dataframe(self, df: pd.DataFrame):
        processed = self.preprocess(df)
        if type(self.model).__name__ != 'RandomForestClassifier':
            input_data = self.scaler.transform(processed)
        else:
            input_data = processed

        preds_encoded = self.model.predict(input_data)
        probs = self.model.predict_proba(input_data)
        preds_labels = self.target_encoder.inverse_transform(preds_encoded)
        return processed, preds_labels, probs
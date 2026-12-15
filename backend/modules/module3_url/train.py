import json
import time
import joblib
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    from .config import DATA_PATH, WEIGHTS_DIR, MODEL_PATH, CLASSES_PATH
    from .feature_extractor import extract_features_batch
except ImportError:
    from config import DATA_PATH, WEIGHTS_DIR, MODEL_PATH, CLASSES_PATH
    from feature_extractor import extract_features_batch


def load_and_clean_data(filepath):
    df = pd.read_csv(filepath)
    initial_rows = len(df)

    df = df.dropna(subset=["url", "type"]).copy()
    df["url"] = df["url"].astype(str).str.strip()
    df["type"] = df["type"].astype(str).str.strip().str.lower()

    df = df[df["url"] != ""]
    df = df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)

    print(f"Dataset Loaded: {initial_rows:,} rows -> Cleaned: {len(df):,} unique URLs")
    return df


def train_pipeline():
    start_time = time.time()
    df = load_and_clean_data(DATA_PATH)

    print("Extracting features...")
    X = extract_features_batch(df["url"].tolist())

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["type"])
    classes_list = [str(c) for c in label_encoder.classes_]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.10, random_state=42, stratify=y_train_full
    )

    print("Training LightGBM Classifier...")
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(classes_list),
        n_estimators=800,
        learning_rate=0.08,
        num_leaves=63,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    y_pred = model.predict(X_test)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"\nTest Macro F1-Score: {macro_f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=classes_list, digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(classes_list, f, indent=2)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Classes saved to: {CLASSES_PATH}")
    print(f"Total Pipeline Time: {time.time() - start_time:.2f} seconds.")


if __name__ == "__main__":
    train_pipeline()
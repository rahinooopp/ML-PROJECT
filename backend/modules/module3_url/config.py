from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "malicious_phish.csv"
WEIGHTS_DIR = BASE_DIR / "weights"
MODEL_PATH = WEIGHTS_DIR / "url_lgbm_model.joblib"
CLASSES_PATH = WEIGHTS_DIR / "classes.json"

SUSPICIOUS_KEYWORDS = [
    "login", "signin", "verify", "update", "secure", "account",
    "banking", "confirm", "wallet", "paypal", "icloud", "ebay",
    "admin", "wp-admin", "cmd", "exe", "free", "bonus", "reset",
    "password", "credential", "webscr", "dispatch"
]

BRAND_KEYWORDS = {
    "google", "paypal", "icloud", "apple", "microsoft", "amazon",
    "facebook", "instagram", "netflix", "ebay", "chase", "wellsfargo",
    "binance", "coinbase", "linkedin", "dropbox", "adobe"
}

TRUSTED_ROOT_DOMAINS = {
    "google.com", "youtube.com", "github.com", "microsoft.com",
    "apple.com", "icloud.com", "amazon.com", "wikipedia.org",
    "linkedin.com", "stackoverflow.com", "reddit.com", "openai.com"
}

SHORTENING_SERVICES = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly",
    "is.gd", "buff.ly", "adf.ly", "cutt.ly", "rb.gy", "shorturl.at"
}

SUSPICIOUS_TLDS = {
    "xyz", "top", "club", "work", "gq", "tk", "ml", "cf", "ga",
    "zip", "mov", "ru", "cn", "pw", "cc", "info"
}

DANGEROUS_EXTENSIONS = (".exe", ".zip", ".rar", ".apk", ".scr", ".bat", ".js", ".vbs", ".msi")
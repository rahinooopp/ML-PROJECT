import math
import re
from collections import Counter
from urllib.parse import urlparse
import pandas as pd

try:
    from .config import (
        SUSPICIOUS_KEYWORDS,
        BRAND_KEYWORDS,
        SHORTENING_SERVICES,
        SUSPICIOUS_TLDS,
        DANGEROUS_EXTENSIONS,
    )
except ImportError:
    from config import (
        SUSPICIOUS_KEYWORDS,
        BRAND_KEYWORDS,
        SHORTENING_SERVICES,
        SUSPICIOUS_TLDS,
        DANGEROUS_EXTENSIONS,
    )

IPV4_PATTERN = re.compile(
    r"^(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?:[:/]|$)"
)


def calculate_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def strip_protocol(url: str) -> str:
    cleaned = str(url).strip().lower()
    if cleaned.startswith("https://"):
        cleaned = cleaned[8:]
    elif cleaned.startswith("http://"):
        cleaned = cleaned[7:]
    if cleaned.startswith("www."):
        cleaned = cleaned[4:]
    return cleaned


def extract_url_features(raw_url: str) -> dict:
    clean_url = strip_protocol(raw_url)
    normalized_url = f"http://{clean_url}"

    has_malformed_url = 0
    try:
        parsed = urlparse(normalized_url)
        hostname = parsed.netloc
        path = parsed.path
        query = parsed.query
    except ValueError:
        has_malformed_url = 1
        parts = clean_url.split("/", 1)
        hostname = parts[0]
        rest = parts[1] if len(parts) > 1 else ""
        path_query = rest.split("?", 1)
        path = "/" + path_query[0] if path_query[0] else ""
        query = path_query[1] if len(path_query) > 1 else ""

    url_len = len(clean_url)
    host_len = len(hostname)
    path_len = len(path)
    query_len = len(query)

    count_dots = clean_url.count(".")
    count_hyphens = clean_url.count("-")
    count_at = clean_url.count("@")
    count_question = clean_url.count("?")
    count_ampersand = clean_url.count("&")
    count_equals = clean_url.count("=")
    count_slash = clean_url.count("/")
    count_double_slash = clean_url.count("//")
    count_percent = clean_url.count("%")
    count_underscore = clean_url.count("_")

    count_digits = sum(c.isdigit() for c in clean_url)
    count_letters = sum(c.isalpha() for c in clean_url)
    digit_ratio = count_digits / url_len if url_len > 0 else 0.0
    special_char_ratio = (url_len - count_digits - count_letters) / url_len if url_len > 0 else 0.0

    host_parts = [p for p in hostname.split(".") if p]
    subdomain_count = max(0, len(host_parts) - 2)
    tld = host_parts[-1] if host_parts else ""
    root_name = host_parts[-2] if len(host_parts) >= 2 else ""

    has_brand_impersonation = 0
    for brand in BRAND_KEYWORDS:
        if brand in hostname and root_name != brand:
            has_brand_impersonation = 1
            break

    has_ip = 1 if IPV4_PATTERN.match(clean_url) else 0
    is_shortened = 1 if hostname in SHORTENING_SERVICES else 0
    has_suspicious_tld = 1 if tld in SUSPICIOUS_TLDS else 0
    has_dangerous_ext = 1 if any(path.endswith(ext) for ext in DANGEROUS_EXTENSIONS) else 0

    suspicious_word_count = sum(1 for word in SUSPICIOUS_KEYWORDS if word in clean_url)
    hostname_entropy = calculate_entropy(hostname)

    return {
        "url_length": url_len,
        "hostname_length": host_len,
        "path_length": path_len,
        "query_length": query_len,
        "count_dots": count_dots,
        "count_hyphens": count_hyphens,
        "count_at": count_at,
        "count_question": count_question,
        "count_ampersand": count_ampersand,
        "count_equals": count_equals,
        "count_slash": count_slash,
        "count_double_slash": count_double_slash,
        "count_percent": count_percent,
        "count_underscore": count_underscore,
        "count_digits": count_digits,
        "count_letters": count_letters,
        "digit_ratio": round(digit_ratio, 4),
        "special_char_ratio": round(special_char_ratio, 4),
        "subdomain_count": subdomain_count,
        "has_ip": has_ip,
        "is_shortened": is_shortened,
        "has_suspicious_tld": has_suspicious_tld,
        "has_dangerous_ext": has_dangerous_ext,
        "has_malformed_url": has_malformed_url,
        "has_brand_impersonation": has_brand_impersonation,
        "suspicious_word_count": suspicious_word_count,
        "hostname_entropy": round(hostname_entropy, 4),
    }


def extract_features_batch(urls: list) -> pd.DataFrame:
    features_list = [extract_url_features(u) for u in urls]
    return pd.DataFrame(features_list)
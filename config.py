"""
HeartGuard AI - Application configuration
==========================================
Central place for every setting the app needs. Values that matter for
security are read from environment variables, with a development fallback
so the project still runs straight after cloning.
"""

import os
from datetime import timedelta

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    # ── Security ──────────────────────────────────────────────────
    # In production set a real value:   set HEARTGUARD_SECRET_KEY=...
    # The fallback keeps development working but is NOT secret.
    SECRET_KEY = os.environ.get(
        "HEARTGUARD_SECRET_KEY",
        "dev-only-insecure-key-change-me-in-production"
    )

    # Session cookie hardening
    SESSION_COOKIE_HTTPONLY = True        # JavaScript cannot read the cookie
    SESSION_COOKIE_SAMESITE = "Lax"       # blocks most cross-site request forgery
    SESSION_COOKIE_SECURE = os.environ.get("HEARTGUARD_HTTPS", "0") == "1"
    PERMANENT_SESSION_LIFETIME = timedelta(hours=8)

    # ── Paths ─────────────────────────────────────────────────────
    BASE_DIR = BASE_DIR
    DB_PATH = os.path.join(BASE_DIR, "heartguard.db")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    DATA_PATH = os.path.join(BASE_DIR, "heart.csv")
    STATIC_IMG_DIR = os.path.join(BASE_DIR, "static", "img")

    # ── Application behaviour ─────────────────────────────────────
    # Risk bands used by the coloured badge on the result page
    RISK_LOW_MAX = 0.40           # below this  -> Low
    RISK_MODERATE_MAX = 0.70      # below this  -> Moderate, above -> High

    # Rows shown per page in the audit log
    AUDIT_PAGE_SIZE = 25

    # Uploads (dataset replacement on the admin page)
    MAX_CONTENT_LENGTH = 32 * 1024 * 1024      # 32 MB ceiling on any upload


class DevConfig(Config):
    DEBUG = True


class ProdConfig(Config):
    DEBUG = False


def get_config():
    """Pick a config class from the HEARTGUARD_ENV environment variable."""
    if os.environ.get("HEARTGUARD_ENV", "development").lower().startswith("prod"):
        return ProdConfig
    return DevConfig

# ============================================================
# Project : SafeRide AI – Intelligent Road Safety Monitoring
# File    : SafeRide_Config.py
# Purpose : Centralized configuration loader with strict validation
# ============================================================

import configparser
from pathlib import Path
from typing import Any, Dict


# ============================================================
# Phase_00_Bootstrap
# Stage_00_Environment_Setup
# Step : Custom exception hierarchy
# ============================================================

class ConfigError(Exception):
    """Base configuration error"""


class ValidationError(ConfigError):
    """Invalid or missing configuration value"""


# ============================================================
# Phase_00_Bootstrap
# Stage_00_Environment_Setup
# Step : Helper utilities for invariant enforcement
# ============================================================

def _require(condition: bool, message: str):
    if not condition:
        raise ValidationError(message)


def _as_bool(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes", "on"}


def _validate_path(path: str, must_exist: bool = False) -> str:
    p = Path(path)
    if must_exist:
        _require(p.exists(), f"Path does not exist: {path}")
    return str(p)


# ============================================================
# Phase_03_Intelligence
# Stage_10_Accident_Detection_Engine
# Step : Detection class taxonomy (single source of truth)
# ============================================================

CLASSES_CFG = {
    0: "helmet",
    1: "no_helmet",
    2: "accident",
}


# ============================================================
# Phase_00_Bootstrap
# Stage_00_Environment_Setup
# Step : Strict INI loader (core-safe only)
# ============================================================

class SafeRideConfig:
    """
    Strict INI loader.
    - Validates ONLY core invariants
    - Runtime artifacts (models, blobs, GPU) are NOT enforced here
    """

    def __init__(self, ini_path: str):
        self.ini_path = Path(ini_path)
        _require(self.ini_path.exists(), f"INI file not found: {ini_path}")

        self.parser = configparser.ConfigParser(
            interpolation=configparser.ExtendedInterpolation()
        )
        self.parser.read(self.ini_path)

        self._load_sections()
        self._validate_core()

    # --------------------------------------------------------
    # Phase_00_Bootstrap
    # Stage_00_Environment_Setup
    # Step : Load all Env.ini sections
    # --------------------------------------------------------

    def _load_sections(self):
        self.project   = self.parser["PROJECT"]
        self.paths     = self.parser["PATHS"]
        self.dataset   = self.parser["DATASET"]
        self.model     = self.parser["MODEL"]
        self.model_fin = self.parser["MODEL_FINAL"]
        self.infer     = self.parser["INFERENCE"]
        self.mysql     = self.parser["MYSQL"]
        self.azure     = self.parser["AZURE"]
        self.telegram  = self.parser["TELEGRAM"]
        self.email     = self.parser["EMAIL"]
        self.video     = self.parser["VIDEO"]
        self.rag       = self.parser["RAG"]
        self.streamlit = self.parser["STREAMLIT"]
        self.logging   = self.parser["LOGGING"]
        self.ai        = self.parser["AI"]

    # --------------------------------------------------------
    # Phase_00_Bootstrap
    # Stage_00_Environment_Setup
    # Step : Core invariant validation (pipeline-safe)
    # --------------------------------------------------------

    def _validate_core(self):
        # ---------------- Project ----------------
        _require(self.project.get("PROJECT_NAME"), "PROJECT_NAME missing")
        _require(
            self.project.get("ENVIRONMENT") in {"development", "staging", "production"},
            "ENVIRONMENT must be development | staging | production"
        )

        # ---------------- Paths ------------------
        _validate_path(self.paths["RAW_IMAGE"], must_exist=True)
        _validate_path(self.paths["YOLO_ROOT"], must_exist=True)

        # ---------------- Dataset ----------------
        dataset_root = Path(self.dataset["PROJECT_DATASET"])
        _require(dataset_root.exists(), "PROJECT_DATASET does not exist")

        train = float(self.dataset["TRAIN_SPLIT"])
        val   = float(self.dataset["VAL_SPLIT"])
        _require(
            abs((train + val) - 1.0) < 1e-6,
            "TRAIN_SPLIT + VAL_SPLIT must equal 1.0"
        )

        # ---------------- Model ------------------
        # Phase_02_Training | Stage_06_YOLO_Dry_Run
        # NOTE: Silent here — messaging handled explicitly in Stage_06
        _require(int(self.model["IMG_SIZE"]) > 0, "IMG_SIZE must be > 0")

        # ---------------- Inference --------------
        conf = float(self.infer["CONF_THRESHOLD"])
        iou  = float(self.infer["IOU_THRESHOLD"])
        _require(0 < conf <= 1, "CONF_THRESHOLD must be (0,1]")
        _require(0 < iou <= 1, "IOU_THRESHOLD must be (0,1]")

        # ---------------- Logging ----------------
        Path(self.logging["LOG_DIR"]).mkdir(parents=True, exist_ok=True)


# ============================================================
# Phase_04_Response_and_Ops
# Stage_19_Unified_Inference_Core
# Step : Centralized config export layer
# ============================================================

_BASE_DIR = Path(__file__).resolve().parent
_INI_PATH = _BASE_DIR / "SafeRide_01.env.ini"

_cfg = SafeRideConfig(str(_INI_PATH))


# ============================================================
# Phase_00_Bootstrap
# Stage_00_Environment_Setup
# Step : System identity & environment
# ============================================================

SYSTEM_CFG: Dict[str, Any] = {
    "PROJECT_NAME": _cfg.project["PROJECT_NAME"],
    "ENVIRONMENT": _cfg.project["ENVIRONMENT"],
    "TEMP_DIR": "temp_artifacts",
    "OUTPUT_DIR": _cfg.dataset["PROJECT_DATASET"],
    "YOLO_MODEL_PATH": _cfg.model_fin.get("FINAL_MODEL_PATH", ""),
    "CONFIDENCE_THRESHOLD": float(_cfg.infer["CONF_THRESHOLD"]),
}


# ============================================================
# Phase_03_Intelligence
# Stage_11_MySQL_Inference_Logging
# ============================================================

MYSQL_CFG = {
    "HOST": _cfg.mysql["HOST"],
    "PORT": int(_cfg.mysql.get("PORT", 3306)),
    "USER": _cfg.mysql["USER"],
    "PASSWORD": _cfg.mysql.get("PASSWORD"),
    "DATABASE": _cfg.mysql["DATABASE"],
}


# ============================================================
# Phase_04_Response_and_Ops
# Stage_13_Azure_Blob_Upload
# ============================================================

AZURE_CFG = {
    "BLOB_ACCOUNT_NAME": _cfg.azure.get("BLOB_ACCOUNT_NAME"),
    "BLOB_CONTAINER_NAME": _cfg.azure.get("BLOB_CONTAINER_NAME"),
    "BLOB_ACCOUNT_KEY": _cfg.azure.get("BLOB_ACCOUNT_KEY"),
    "BLOB_CONN_STR": _cfg.azure.get("BLOB_CONN_STR"),
    "BLOB_SAS_URL": _cfg.azure.get("BLOB_SAS_URL"),
    "ENABLED": _as_bool(_cfg.azure.get("ENABLE_BLOB_UPLOAD", False)),
}


# ============================================================
# Phase_04_Response_and_Ops
# Stage_14_Telegram_Alerts
# ============================================================

TELEGRAM_CFG = {
    "TELEGRAM_TOKEN": _cfg.telegram.get("TELEGRAM_TOKEN"),
    "CHAT_ID": _cfg.telegram.get("CHAT_ID")
               or _cfg.telegram.get("TELEGRAM_USER_ID"),
    "ENABLED": _as_bool(_cfg.telegram.get("ENABLE_TELEGRAM", False)),
}


# ============================================================
# Phase_04_Response_and_Ops
# Stage_16_Email_Reports
# ============================================================

EMAIL_CFG = {
    "SMTP_SERVER": _cfg.email.get("SMTP_SERVER"),
    "SMTP_PORT": int(_cfg.email.get("SMTP_PORT", 587)),
    "EMAIL_USER": _cfg.email.get("EMAIL_USER"),
    "EMAIL_PASS": _cfg.email.get("EMAIL_PASS"),
    "EMAIL_TO": _cfg.email.get("EMAIL_TO"),
    "ENABLED": _as_bool(_cfg.email.get("ENABLE_EMAIL", False)),
}


# ============================================================
# Phase_04_Response_and_Ops
# Stage_17_RAG_Chatbot
# ============================================================

RAG_CFG = {
    "ENABLE_RAG": _as_bool(_cfg.rag.get("ENABLE_RAG", False)),
    "TOP_K": int(_cfg.rag.get("TOP_K", 5)),
}


# ============================================================
# Phase_04_Response_and_Ops
# Stage_19_Unified_Inference_Core (LLM Control Plane)
# ============================================================

AI_CFG = {
    "OPENAI_API_KEY": _cfg.ai.get("OPENAI_API_KEY"),
    "ENABLE_AI": _as_bool(_cfg.ai.get("ENABLE_AI", False)),
}


# ============================================================
# Phase_00_Bootstrap
# Stage_00_Environment_Setup
# Step : Safe standalone entry test
# ============================================================

if __name__ == "__main__":
    print("✅ SafeRide_Config loaded successfully")
    print("SYSTEM_CFG   →", SYSTEM_CFG)
    print("MYSQL_CFG    →", MYSQL_CFG)
    print("AZURE_CFG    →", AZURE_CFG)
    print("TELEGRAM_CFG →", TELEGRAM_CFG)
    print("EMAIL_CFG    →", EMAIL_CFG)
    print("RAG_CFG      →", RAG_CFG)
    print("AI_CFG       →", AI_CFG)

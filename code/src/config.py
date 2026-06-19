import os
from pathlib import Path

# Base Paths (resolve absolute paths relative to repo root)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
CLAIMS_CSV = DATASET_DIR / "claims.csv"
SAMPLE_CLAIMS_CSV = DATASET_DIR / "sample_claims.csv"
USER_HISTORY_CSV = DATASET_DIR / "user_history.csv"
EVIDENCE_REQUIREMENTS_CSV = DATASET_DIR / "evidence_requirements.csv"
IMAGES_SAMPLE_DIR = DATASET_DIR / "images" / "sample"
IMAGES_TEST_DIR = DATASET_DIR / "images" / "test"

# Cache Location
CACHE_DIR = REPO_ROOT / "code" / ".cache"

# VLM Models
PRIMARY_MODEL = "claude-3-5-sonnet-20241022"  # standard Sonnet 3.5 model
HAIPU_MODEL = "claude-3-5-haiku-20241022"     # standard Haiku 3.5 model for strategy comparison

# VLM Retry / Timeout configuration
MAX_RETRIES = 5
INITIAL_DELAY = 2.0
BACKOFF_FACTOR = 2.0

# Concurrency
MAX_WORKERS = 4  # Safe concurrency under rate limits

# Image Pre-processing
MAX_IMAGE_EDGE = 1568
JPEG_QUALITY = 85

# Allowed Enums (as defined in problem_statement.md)
ALLOWED_CLAIM_STATUS = {"supported", "contradicted", "not_enough_information"}

ALLOWED_ISSUE_TYPE = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part",
    "missing_part", "torn_packaging", "crushed_packaging", "water_damage",
    "stain", "none", "unknown"
}

ALLOWED_CAR_PART = {
    "front_bumper", "rear_bumper", "door", "hood", "windshield",
    "side_mirror", "headlight", "taillight", "fender", "quarter_panel",
    "body", "unknown"
}

ALLOWED_LAPTOP_PART = {
    "screen", "keyboard", "trackpad", "hinge", "lid", "corner",
    "port", "base", "body", "unknown"
}

ALLOWED_PACKAGE_PART = {
    "box", "package_corner", "package_side", "seal", "label",
    "contents", "item", "unknown"
}

ALLOWED_RISK_FLAGS = {
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required"
}

ALLOWED_SEVERITY = {"none", "low", "medium", "high", "unknown"}

# Helper to get allowed parts by object type
def get_allowed_parts(claim_object: str) -> set:
    if claim_object == "car":
        return ALLOWED_CAR_PART
    elif claim_object == "laptop":
        return ALLOWED_LAPTOP_PART
    elif claim_object == "package":
        return ALLOWED_PACKAGE_PART
    else:
        return {"unknown"}

import json
import logging
from typing import Dict, Any, List, Set, Tuple
from .config import (
    ALLOWED_CLAIM_STATUS,
    ALLOWED_ISSUE_TYPE,
    ALLOWED_SEVERITY,
    ALLOWED_RISK_FLAGS,
    get_allowed_parts
)

logger = logging.getLogger(__name__)

# Synonym/Common near-miss mappings for fields
SYNONYMS = {
    "claim_status": {
        "approve": "supported",
        "approved": "supported",
        "accept": "supported",
        "accepted": "supported",
        "support": "supported",
        "reject": "contradicted",
        "rejected": "contradicted",
        "deny": "contradicted",
        "denied": "contradicted",
        "contradict": "contradicted",
        "not enough info": "not_enough_information",
        "not enough information": "not_enough_information",
        "insufficient": "not_enough_information",
        "unknown": "not_enough_information",
        "lacks_info": "not_enough_information"
    },
    "issue_type": {
        "dents": "dent",
        "dented": "dent",
        "scratches": "scratch",
        "scratched": "scratch",
        "scrape": "scratch",
        "scraped": "scratch",
        "scraping": "scratch",
        "cracks": "crack",
        "cracked": "crack",
        "shatter": "glass_shatter",
        "shattered": "glass_shatter",
        "shattered_glass": "glass_shatter",
        "glass_break": "glass_shatter",
        "broken": "broken_part",
        "broke": "broken_part",
        "missing": "missing_part",
        "torn": "torn_packaging",
        "torn_package": "torn_packaging",
        "crushed": "crushed_packaging",
        "crushed_package": "crushed_packaging",
        "dented_box": "crushed_packaging",
        "water": "water_damage",
        "wet": "water_damage",
        "stains": "stain",
        "stained": "stain",
        "dirty": "stain",
        "dirt": "stain",
        "no_issue": "none",
        "no_damage": "none"
    },
    "severity": {
        "mild": "low",
        "slight": "low",
        "moderate": "medium",
        "severe": "high",
        "critical": "high",
        "n/a": "none",
        "not_applicable": "none",
        "unknown_severity": "unknown"
    },
    "risk_flags": {
        "blur": "blurry_image",
        "blurry": "blurry_image",
        "obstructed": "cropped_or_obstructed",
        "cropped": "cropped_or_obstructed",
        "glare": "low_light_or_glare",
        "low_light": "low_light_or_glare",
        "bad_angle": "wrong_angle",
        "incorrect_angle": "wrong_angle",
        "wrong_object_type": "wrong_object",
        "damage_hidden": "damage_not_visible",
        "not_visible": "damage_not_visible",
        "mismatch": "claim_mismatch",
        "manipulated": "possible_manipulation",
        "photoshop": "possible_manipulation",
        "stock": "non_original_image",
        "stock_photo": "non_original_image",
        "watermark": "non_original_image",
        "prompt_injection": "text_instruction_present",
        "history_risk": "user_history_risk",
        "manual_review": "manual_review_required"
    },
    # Part mappings
    "car": {
        "wind_shield": "windshield",
        "front_glass": "windshield",
        "glass": "windshield",
        "side_mirror_left": "side_mirror",
        "side_mirror_right": "side_mirror",
        "mirror": "side_mirror",
        "head_light": "headlight",
        "tail_light": "taillight",
        "front bumper": "front_bumper",
        "rear bumper": "rear_bumper",
        "quarter panel": "quarter_panel",
        "body_panel": "body",
        "exterior": "body"
    },
    "laptop": {
        "display": "screen",
        "lcd": "screen",
        "keys": "keyboard",
        "mouse": "trackpad",
        "mousepad": "trackpad",
        "hinges": "hinge",
        "corners": "corner",
        "ports": "port",
        "usb": "port",
        "underside": "base",
        "chassis": "body"
    },
    "package": {
        "corners": "package_corner",
        "side": "package_side",
        "tape": "seal",
        "package_seal": "seal",
        "address_label": "label",
        "shipping_label": "label",
        "inner_contents": "contents",
        "product": "item"
    }
}

def clean_string(s: str) -> str:
    """Standardizes spaces, casing, and separators."""
    if not s:
        return ""
    # Lowercase, strip, replace hyphens and spaces with underscores
    cleaned = s.strip().lower().replace("-", "_").replace(" ", "_")
    return cleaned

def repair_enum(val: Any, allowed: Set[str], field_name: str, fallback: str, repairs: List[str], object_type: str = "") -> str:
    """Standardizes, resolves synonyms, and coerces to allowed enums."""
    if val is None:
        repairs.append(f"{field_name}: None -> fallback '{fallback}'")
        return fallback
        
    s_val = str(val).strip()
    cleaned = clean_string(s_val)
    
    # Direct match
    if cleaned in allowed:
        if cleaned != s_val:
            repairs.append(f"{field_name}: '{s_val}' -> cleaned '{cleaned}'")
        return cleaned
        
    # Check general synonyms
    if field_name in SYNONYMS and cleaned in SYNONYMS[field_name]:
        mapped = SYNONYMS[field_name][cleaned]
        repairs.append(f"{field_name}: '{s_val}' -> synonym mapped '{mapped}'")
        return mapped
        
    # Check object-specific part synonyms
    if field_name == "object_part" and object_type in SYNONYMS and cleaned in SYNONYMS[object_type]:
        mapped = SYNONYMS[object_type][cleaned]
        repairs.append(f"{field_name}: '{s_val}' -> synonym mapped '{mapped}' for {object_type}")
        return mapped
        
    # Substring matching
    for item in allowed:
        if cleaned in item or item in cleaned:
            repairs.append(f"{field_name}: '{s_val}' -> substring match '{item}'")
            return item
            
    # Default fallback
    repairs.append(f"{field_name}: '{s_val}' -> fallback '{fallback}'")
    return fallback

def parse_model_response(raw_response: str, claim_object: str, valid_image_ids: List[str]) -> Tuple[Dict[str, Any], List[str]]:
    """
    Parses and repairs the VLM response to conform to the output schema.
    
    Args:
        raw_response: The raw string response from the VLM (expected to contain JSON)
        claim_object: 'car', 'laptop', or 'package'
        valid_image_ids: List of valid image IDs (stem of filename) in this case
        
    Returns:
        (parsed_and_repaired_dict, repairs_log)
    """
    repairs = []
    
    # 1. Extract JSON block from response
    raw_response = raw_response.strip()
    json_start = raw_response.find("{")
    json_end = raw_response.rfind("}")
    
    parsed_json = {}
    if json_start != -1 and json_end != -1:
        json_str = raw_response[json_start:json_end+1]
        try:
            parsed_json = json.loads(json_str)
        except Exception as e:
            repairs.append(f"JSON_parse_error: {str(e)}. Attempting backup clean.")
            # Simple manual parse fallback or keep empty to trigger default fallbacks
    else:
        repairs.append("JSON_parse_error: No JSON block found in response.")

    # Helper function to get value safely
    def get_val(key: str, default: Any) -> Any:
        return parsed_json.get(key, default)

    # 2. Parse boolean: evidence_standard_met
    ev_met_raw = get_val("evidence_standard_met", None)
    if isinstance(ev_met_raw, bool):
        evidence_standard_met = ev_met_raw
    else:
        cleaned_ev = clean_string(str(ev_met_raw))
        if cleaned_ev in ("true", "1", "yes"):
            evidence_standard_met = True
        elif cleaned_ev in ("false", "0", "no"):
            evidence_standard_met = False
        else:
            evidence_standard_met = False  # conservative default
            repairs.append(f"evidence_standard_met: '{ev_met_raw}' -> default False")

    # 3. Parse reason: evidence_standard_met_reason
    evidence_standard_met_reason = str(get_val("evidence_standard_met_reason", "No reason provided by VLM.")).strip()

    # 4. Parse enums
    allowed_parts = get_allowed_parts(claim_object)
    
    issue_type = repair_enum(
        get_val("issue_type", "unknown"),
        ALLOWED_ISSUE_TYPE,
        "issue_type",
        "unknown",
        repairs
    )
    
    object_part = repair_enum(
        get_val("object_part", "unknown"),
        allowed_parts,
        "object_part",
        "unknown",
        repairs,
        object_type=claim_object
    )
    
    claim_status = repair_enum(
        get_val("claim_status", "not_enough_information"),
        ALLOWED_CLAIM_STATUS,
        "claim_status",
        "not_enough_information",
        repairs
    )
    
    claim_status_justification = str(get_val("claim_status_justification", "No justification provided by VLM.")).strip()
    
    severity = repair_enum(
        get_val("severity", "unknown"),
        ALLOWED_SEVERITY,
        "severity",
        "unknown",
        repairs
    )

    # 5. Parse boolean: valid_image
    val_img_raw = get_val("valid_image", None)
    if isinstance(val_img_raw, bool):
        valid_image = val_img_raw
    else:
        cleaned_val_img = clean_string(str(val_img_raw))
        if cleaned_val_img in ("true", "1", "yes"):
            valid_image = True
        elif cleaned_val_img in ("false", "0", "no"):
            valid_image = False
        else:
            valid_image = True  # assume valid unless VLM says otherwise
            repairs.append(f"valid_image: '{val_img_raw}' -> default True")

    # 6. Parse list of risk_flags
    raw_risk_flags = get_val("risk_flags", [])
    if isinstance(raw_risk_flags, str):
        # Semicolon split
        raw_risk_flags = [x.strip() for x in raw_risk_flags.split(";") if x.strip()]
    elif not isinstance(raw_risk_flags, list):
        raw_risk_flags = []
        
    risk_flags = []
    for rf in raw_risk_flags:
        rf_repaired = repair_enum(rf, ALLOWED_RISK_FLAGS, "risk_flags", "", repairs)
        if rf_repaired and rf_repaired != "none":
            risk_flags.append(rf_repaired)
            
    if not risk_flags:
        risk_flags = ["none"]

    # 7. Parse supporting_image_ids
    raw_support_ids = get_val("supporting_image_ids", [])
    if isinstance(raw_support_ids, str):
        raw_support_ids = [x.strip() for x in raw_support_ids.split(";") if x.strip()]
    elif not isinstance(raw_support_ids, list):
        raw_support_ids = []
        
    supporting_image_ids = []
    for sid in raw_support_ids:
        # Standardize matching to image filename stems
        sid_clean = str(sid).strip().split(".")[0]  # remove extension if present
        if sid_clean in valid_image_ids:
            supporting_image_ids.append(sid_clean)
        elif sid_clean.lower() != "none" and sid_clean != "":
            repairs.append(f"supporting_image_ids: Ignored invalid image ID '{sid_clean}'")
            
    if not supporting_image_ids:
        supporting_image_ids = ["none"]

    # Force manual_review_required if parsing was completely corrupted or has a critical repair
    if "JSON_parse_error" in [r.split(":")[0] for r in repairs]:
        if "manual_review_required" not in risk_flags:
            if risk_flags == ["none"]:
                risk_flags = ["manual_review_required"]
            else:
                risk_flags.append("manual_review_required")
        repairs.append("Forced manual_review_required due to JSON parsing failure")

    # Package output
    repaired_data = {
        "evidence_standard_met": evidence_standard_met,
        "evidence_standard_met_reason": evidence_standard_met_reason,
        "risk_flags": risk_flags,
        "issue_type": issue_type,
        "object_part": object_part,
        "claim_status": claim_status,
        "claim_status_justification": claim_status_justification,
        "supporting_image_ids": supporting_image_ids,
        "valid_image": valid_image,
        "severity": severity
    }
    
    return repaired_data, repairs

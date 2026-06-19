import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional

@dataclass
class ClaimRow:
    user_id: str
    image_paths: List[str]  # list of path strings
    user_claim: str
    claim_object: str
    
    # Labeled ground truth fields (only present in sample_claims.csv)
    evidence_standard_met: Optional[bool] = None
    evidence_standard_met_reason: Optional[str] = None
    risk_flags: List[str] = field(default_factory=list)
    issue_type: Optional[str] = None
    object_part: Optional[str] = None
    claim_status: Optional[str] = None
    claim_status_justification: Optional[str] = None
    supporting_image_ids: List[str] = field(default_factory=list)
    valid_image: Optional[bool] = None
    severity: Optional[str] = None

@dataclass
class UserHistory:
    user_id: str
    past_claim_count: int
    accept_claim: int
    manual_review_claim: int
    rejected_claim: int
    last_90_days_claim_count: int
    history_flags: List[str]
    history_summary: str

@dataclass
class EvidenceRequirement:
    requirement_id: str
    claim_object: str
    applies_to: str
    minimum_image_evidence: str

def parse_bool(val: str) -> Optional[bool]:
    if not val:
        return None
    val_lower = val.strip().lower()
    if val_lower in ("true", "1", "yes"):
        return True
    if val_lower in ("false", "0", "no"):
        return False
    return None

def parse_list(val: str) -> List[str]:
    if not val or val.strip().lower() == "none":
        return []
    return [item.strip() for item in val.split(";") if item.strip()]

def load_claims(csv_path: Path) -> List[ClaimRow]:
    claims = []
    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_paths = parse_list(row.get("image_paths", ""))
            
            # Read labeled fields if they exist
            evidence_met = parse_bool(row.get("evidence_standard_met", ""))
            valid_img = parse_bool(row.get("valid_image", ""))
            
            risk_flags = parse_list(row.get("risk_flags", ""))
            supporting_ids = parse_list(row.get("supporting_image_ids", ""))
            
            claims.append(ClaimRow(
                user_id=row["user_id"],
                image_paths=img_paths,
                user_claim=row["user_claim"],
                claim_object=row["claim_object"],
                evidence_standard_met=evidence_met,
                evidence_standard_met_reason=row.get("evidence_standard_met_reason"),
                risk_flags=risk_flags,
                issue_type=row.get("issue_type"),
                object_part=row.get("object_part"),
                claim_status=row.get("claim_status"),
                claim_status_justification=row.get("claim_status_justification"),
                supporting_image_ids=supporting_ids,
                valid_image=valid_img,
                severity=row.get("severity")
            ))
    return claims

def load_user_history(csv_path: Path) -> Dict[str, UserHistory]:
    histories = {}
    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            user_id = row["user_id"]
            histories[user_id] = UserHistory(
                user_id=user_id,
                past_claim_count=int(row["past_claim_count"]),
                accept_claim=int(row["accept_claim"]),
                manual_review_claim=int(row["manual_review_claim"]),
                rejected_claim=int(row["rejected_claim"]),
                last_90_days_claim_count=int(row["last_90_days_claim_count"]),
                history_flags=parse_list(row["history_flags"]),
                history_summary=row["history_summary"]
            )
    return histories

def load_evidence_requirements(csv_path: Path) -> List[EvidenceRequirement]:
    requirements = []
    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            requirements.append(EvidenceRequirement(
                requirement_id=row["requirement_id"],
                claim_object=row["claim_object"],
                applies_to=row["applies_to"],
                minimum_image_evidence=row["minimum_image_evidence"]
            ))
    return requirements

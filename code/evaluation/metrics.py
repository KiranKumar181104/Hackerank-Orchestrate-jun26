from typing import List, Dict, Any, Set

def parse_set(val: Any) -> Set[str]:
    """Helper to convert various representations of list/set fields to Python sets."""
    if val is None:
        return {"none"}
    if isinstance(val, set):
        return val
    if isinstance(val, list):
        items = [str(x).strip().lower() for x in val if str(x).strip()]
        return set(items) if items else {"none"}
        
    s_val = str(val).strip().lower()
    if not s_val or s_val == "none":
        return {"none"}
        
    # Split by semicolon
    parts = [x.strip() for x in s_val.split(";") if x.strip()]
    return set(parts) if parts else {"none"}

def parse_bool_str(val: Any) -> bool:
    """Helper to convert boolean string or boolean to a standard bool."""
    if isinstance(val, bool):
        return val
    s_val = str(val).strip().lower()
    return s_val in ("true", "1", "yes")

def compute_jaccard(pred: Set[str], label: Set[str]) -> float:
    """Computes Jaccard similarity between two sets."""
    if not pred and not label:
        return 1.0
    union = pred.union(label)
    if not union:
        return 1.0
    return len(pred.intersection(label)) / len(union)

def calculate_metrics(predictions: List[Dict[str, Any]], ground_truth: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes field-level accuracy and overall pass rates.
    
    predictions and ground_truth must contain rows in the same order.
    """
    total = len(predictions)
    if total == 0:
        return {}
        
    correct_counts = {
        "evidence_standard_met": 0,
        "risk_flags_exact": 0,
        "issue_type": 0,
        "object_part": 0,
        "claim_status": 0,
        "supporting_image_ids_exact": 0,
        "valid_image": 0,
        "severity": 0
    }
    
    jaccard_sums = {
        "risk_flags": 0.0,
        "supporting_image_ids": 0.0
    }
    
    strict_matches = 0
    
    for pred, label in zip(predictions, ground_truth):
        row_match = True
        
        # 1. evidence_standard_met
        p_ev = parse_bool_str(pred.get("evidence_standard_met"))
        l_ev = parse_bool_str(label.get("evidence_standard_met"))
        if p_ev == l_ev:
            correct_counts["evidence_standard_met"] += 1
        else:
            row_match = False
            
        # 2. valid_image
        p_val = parse_bool_str(pred.get("valid_image"))
        l_val = parse_bool_str(label.get("valid_image"))
        if p_val == l_val:
            correct_counts["valid_image"] += 1
        else:
            row_match = False
            
        # 3. issue_type
        p_iss = str(pred.get("issue_type")).strip().lower()
        l_iss = str(label.get("issue_type")).strip().lower()
        if p_iss == l_iss:
            correct_counts["issue_type"] += 1
        else:
            row_match = False
            
        # 4. object_part
        p_part = str(pred.get("object_part")).strip().lower()
        l_part = str(label.get("object_part")).strip().lower()
        if p_part == l_part:
            correct_counts["object_part"] += 1
        else:
            row_match = False
            
        # 5. claim_status
        p_status = str(pred.get("claim_status")).strip().lower()
        l_status = str(label.get("claim_status")).strip().lower()
        if p_status == l_status:
            correct_counts["claim_status"] += 1
        else:
            row_match = False
            
        # 6. severity
        p_sev = str(pred.get("severity")).strip().lower()
        l_sev = str(label.get("severity")).strip().lower()
        if p_sev == l_sev:
            correct_counts["severity"] += 1
        else:
            row_match = False
            
        # 7. risk_flags
        p_rf = parse_set(pred.get("risk_flags"))
        l_rf = parse_set(label.get("risk_flags"))
        jac_rf = compute_jaccard(p_rf, l_rf)
        jaccard_sums["risk_flags"] += jac_rf
        if p_rf == l_rf:
            correct_counts["risk_flags_exact"] += 1
        else:
            row_match = False
            
        # 8. supporting_image_ids
        p_sup = parse_set(pred.get("supporting_image_ids"))
        l_sup = parse_set(label.get("supporting_image_ids"))
        jac_sup = compute_jaccard(p_sup, l_sup)
        jaccard_sums["supporting_image_ids"] += jac_sup
        if p_sup == l_sup:
            correct_counts["supporting_image_ids_exact"] += 1
        else:
            row_match = False
            
        if row_match:
            strict_matches += 1
            
    # Calculate percentages
    metrics = {
        "count": total,
        "strict_pass_rate": strict_matches / total,
        "accuracies": {
            "evidence_standard_met": correct_counts["evidence_standard_met"] / total,
            "valid_image": correct_counts["valid_image"] / total,
            "issue_type": correct_counts["issue_type"] / total,
            "object_part": correct_counts["object_part"] / total,
            "claim_status": correct_counts["claim_status"] / total,
            "severity": correct_counts["severity"] / total,
            "risk_flags_exact": correct_counts["risk_flags_exact"] / total,
            "supporting_image_ids_exact": correct_counts["supporting_image_ids_exact"] / total
        },
        "jaccard": {
            "risk_flags": jaccard_sums["risk_flags"] / total,
            "supporting_image_ids": jaccard_sums["supporting_image_ids"] / total
        }
    }
    
    return metrics

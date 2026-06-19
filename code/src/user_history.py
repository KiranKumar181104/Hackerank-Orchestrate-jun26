from typing import Dict, Any, Optional
from .data_loader import UserHistory

PROPAGATED_HISTORY_FLAGS = {"user_history_risk", "manual_review_required"}
REJECTION_RATE_THRESHOLD = 0.4      # share of past claims rejected
MIN_CLAIMS_FOR_RATE_CHECK = 3       # don't compute a rate off 1-2 claims
HIGH_RECENT_VELOCITY = 5            # claims in the last 90 days

def assess_user_history(history: Optional[UserHistory]) -> Dict[str, Any]:
    if history is None:
        # unknown user, no row in user_history.csv: treat conservatively
        return {
            "risk_flags": ["manual_review_required"],
            "note": "no prior claim history is on file for this user"
        }

    has_user_history_risk = "user_history_risk" in history.history_flags
    has_manual_review_label = "manual_review_required" in history.history_flags

    # derive risk from raw numbers even when history_flags says "none"
    if (history.past_claim_count >= MIN_CLAIMS_FOR_RATE_CHECK
            and history.rejected_claim / history.past_claim_count >= REJECTION_RATE_THRESHOLD):
        has_user_history_risk = True
    if history.last_90_days_claim_count >= HIGH_RECENT_VELOCITY:
        has_user_history_risk = True

    flags = []
    if has_user_history_risk:
        # a flagged/derived risk pattern always pairs with manual_review_required
        flags = ["user_history_risk", "manual_review_required"]
    elif has_manual_review_label:
        # a bare manual_review_required label (no risk pattern) propagates alone
        flags = ["manual_review_required"]

    note = history.history_summary if flags else None
    return {"risk_flags": flags, "note": note}

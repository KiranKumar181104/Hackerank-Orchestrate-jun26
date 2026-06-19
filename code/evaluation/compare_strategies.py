import sys
import logging
import time
from pathlib import Path
from typing import Dict, Any, List

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import (
    SAMPLE_CLAIMS_CSV,
    USER_HISTORY_CSV,
    EVIDENCE_REQUIREMENTS_CSV,
    PRIMARY_MODEL,
    HAIPU_MODEL
)
from src.data_loader import load_claims, load_user_history, load_evidence_requirements
from src.pipeline import run_pipeline_batch
from evaluation.metrics import calculate_metrics

logger = logging.getLogger("compare_strategies")

def print_comparison_table(metrics_sonnet: Dict[str, Any], metrics_haiku: Dict[str, Any]):
    """Prints a comparison Markdown table of Sonnet vs Haiku."""
    header = "| Metric / Dimension | Strategy 1 (Claude 3.5 Sonnet) | Strategy 2 (Claude 3.5 Haiku) |"
    divider = "|---|---|---|"
    
    rows = [
        f"| **Overall Strict Pass Rate** | {metrics_sonnet['strict_pass_rate']:.1%} | {metrics_haiku['strict_pass_rate']:.1%} |",
        f"| Evidence Standard Met Acc | {metrics_sonnet['accuracies']['evidence_standard_met']:.1%} | {metrics_haiku['accuracies']['evidence_standard_met']:.1%} |",
        f"| Valid Image Accuracy | {metrics_sonnet['accuracies']['valid_image']:.1%} | {metrics_haiku['accuracies']['valid_image']:.1%} |",
        f"| Issue Type Accuracy | {metrics_sonnet['accuracies']['issue_type']:.1%} | {metrics_haiku['accuracies']['issue_type']:.1%} |",
        f"| Object Part Accuracy | {metrics_sonnet['accuracies']['object_part']:.1%} | {metrics_haiku['accuracies']['object_part']:.1%} |",
        f"| Claim Status Accuracy | {metrics_sonnet['accuracies']['claim_status']:.1%} | {metrics_haiku['accuracies']['claim_status']:.1%} |",
        f"| Severity Accuracy | {metrics_sonnet['accuracies']['severity']:.1%} | {metrics_haiku['accuracies']['severity']:.1%} |",
        f"| Risk Flags Exact-Match Acc | {metrics_sonnet['accuracies']['risk_flags_exact']:.1%} | {metrics_haiku['accuracies']['risk_flags_exact']:.1%} |",
        f"| Risk Flags Jaccard Overlap | {metrics_sonnet['jaccard']['risk_flags']:.3f} | {metrics_haiku['jaccard']['risk_flags']:.3f} |",
        f"| Supporting Images Exact Acc | {metrics_sonnet['accuracies']['supporting_image_ids_exact']:.1%} | {metrics_haiku['accuracies']['supporting_image_ids_exact']:.1%} |",
        f"| Supporting Images Jaccard | {metrics_sonnet['jaccard']['supporting_image_ids']:.3f} | {metrics_haiku['jaccard']['supporting_image_ids']:.3f} |",
        f"| **API Calls Executed** | {metrics_sonnet['api_calls']} | {metrics_haiku['api_calls']} |",
        f"| **Cache Hits Retrieved** | {metrics_sonnet['cache_hits']} | {metrics_haiku['cache_hits']} |",
        f"| **Input Tokens Used** | {metrics_sonnet['input_tokens']:,} | {metrics_haiku['input_tokens']:,} |",
        f"| **Output Tokens Used** | {metrics_sonnet['output_tokens']:,} | {metrics_haiku['output_tokens']:,} |",
        f"| **Repairs Required** | {metrics_sonnet['total_repairs']} | {metrics_haiku['total_repairs']} |",
        f"| **Total Latency** | {metrics_sonnet['elapsed_time']:.2f}s | {metrics_haiku['elapsed_time']:.2f}s |"
    ]
    
    table_str = "\n".join([header, divider] + rows)
    print(table_str)
    return table_str

def compare_strategies() -> Dict[str, Any]:
    logger.info("Loading evaluation data...")
    claims = load_claims(SAMPLE_CLAIMS_CSV)
    histories = load_user_history(USER_HISTORY_CSV)
    requirements = load_evidence_requirements(EVIDENCE_REQUIREMENTS_CSV)
    
    # Ground truth format conversion to standard dictionaries
    ground_truth = []
    for c in claims:
        ground_truth.append({
            "evidence_standard_met": c.evidence_standard_met,
            "valid_image": c.valid_image,
            "issue_type": c.issue_type,
            "object_part": c.object_part,
            "claim_status": c.claim_status,
            "severity": c.severity,
            "risk_flags": c.risk_flags,
            "supporting_image_ids": c.supporting_image_ids
        })
        
    # Run Strategy 1: Sonnet
    logger.info("Running Strategy 1: Claude 3.5 Sonnet...")
    res_sonnet, meta_sonnet = run_pipeline_batch(
        claims, histories, requirements, model=PRIMARY_MODEL, max_workers=4
    )
    metrics_sonnet = calculate_metrics(res_sonnet, ground_truth)
    metrics_sonnet.update(meta_sonnet)
    
    # Run Strategy 2: Haiku
    logger.info("Running Strategy 2: Claude 3.5 Haiku...")
    res_haiku, meta_haiku = run_pipeline_batch(
        claims, histories, requirements, model=HAIPU_MODEL, max_workers=4
    )
    metrics_haiku = calculate_metrics(res_haiku, ground_truth)
    metrics_haiku.update(meta_haiku)
    
    # Print and return
    print("\nMODEL STRATEGIES COMPARISON:")
    table_markdown = print_comparison_table(metrics_sonnet, metrics_haiku)
    
    return {
        "sonnet": metrics_sonnet,
        "haiku": metrics_haiku,
        "table_markdown": table_markdown
    }

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    compare_strategies()

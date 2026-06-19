import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import DATASET_DIR, PRIMARY_MODEL
from .data_loader import ClaimRow, UserHistory, EvidenceRequirement
from .image_utils import process_image
from .user_history import assess_user_history
from .prompts import get_system_prompt, get_user_prompt
from .vlm_client import call_vlm
from .schema import parse_model_response

logger = logging.getLogger(__name__)

def process_single_claim(
    claim: ClaimRow,
    histories: Dict[str, UserHistory],
    requirements: List[EvidenceRequirement],
    model: str = PRIMARY_MODEL
) -> Tuple[Dict[str, Any], Dict[str, int], bool, List[str]]:
    """
    Orchestrates the evaluation of a single claim.
    
    Returns:
        (result_row_dict, token_usage_dict, was_cached, repairs_log)
    """
    start_time = time.time()
    repairs = []
    token_usage = {"input_tokens": 0, "output_tokens": 0}
    was_cached = False
    
    # 1. Deterministic User History Check
    user_hist = histories.get(claim.user_id)
    history_assessment = assess_user_history(user_hist)
    history_flags = history_assessment["risk_flags"]
    
    # 2. Filter evidence requirements for this claim object
    relevant_reqs = []
    for req in requirements:
        if req.claim_object == claim.claim_object or req.claim_object == "all":
            relevant_reqs.append(f"- [{req.requirement_id}] {req.applies_to}: {req.minimum_image_evidence}")
    evidence_reqs_text = "\n".join(relevant_reqs)
    
    # 3. Load and process images
    valid_images_b64 = []
    valid_image_ids = []
    has_image_processing_error = False
    image_errors = []
    
    for img_rel_path in claim.image_paths:
        img_abs_path = DATASET_DIR / img_rel_path
        img_id = Path(img_rel_path).stem
        
        success, img_b64, err_msg = process_image(img_abs_path)
        if success:
            valid_images_b64.append(img_b64)
            valid_image_ids.append(img_id)
        else:
            has_image_processing_error = True
            image_errors.append(f"Image {img_id} failed to process: {err_msg}")
            logger.warning(err_msg)
            
    # 4. Handle Case: Genuinely no usable images
    if not valid_images_b64:
        # Construct fallback output without calling VLM (saves cost & prevents crash)
        fallback_flags = list(set(history_flags + ["blurry_image", "manual_review_required"]))
        if "none" in fallback_flags:
            fallback_flags.remove("none")
            
        result = {
            "user_id": claim.user_id,
            "image_paths": ";".join(claim.image_paths),
            "user_claim": claim.user_claim,
            "claim_object": claim.claim_object,
            "evidence_standard_met": False,
            "evidence_standard_met_reason": f"Failed to load or process any images. Errors: {'; '.join(image_errors)}",
            "risk_flags": ";".join(fallback_flags) if fallback_flags else "none",
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": f"All submitted images are invalid, missing, or corrupted. {'; '.join(image_errors)}",
            "supporting_image_ids": "none",
            "valid_image": False,
            "severity": "unknown"
        }
        repairs.append("Bypassed VLM call because all image loads failed.")
        return result, token_usage, False, repairs

    # 5. Build Prompts
    system_prompt = get_system_prompt(claim.claim_object)
    user_prompt = get_user_prompt(
        claim.user_claim,
        claim.claim_object,
        evidence_reqs_text,
        valid_image_ids
    )
    
    # 6. Call VLM API
    try:
        raw_vlm_response, token_usage, was_cached = call_vlm(
            model,
            system_prompt,
            user_prompt,
            valid_images_b64
        )
    except Exception as e:
        logger.error(f"VLM call failed for user_id {claim.user_id}: {str(e)}")
        # Construct fallback output on crash
        fallback_flags = list(set(history_flags + ["manual_review_required"]))
        if "none" in fallback_flags:
            fallback_flags.remove("none")
        result = {
            "user_id": claim.user_id,
            "image_paths": ";".join(claim.image_paths),
            "user_claim": claim.user_claim,
            "claim_object": claim.claim_object,
            "evidence_standard_met": False,
            "evidence_standard_met_reason": "API Call Crashed.",
            "risk_flags": ";".join(fallback_flags) if fallback_flags else "none",
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": f"The VLM client failed with an exception: {str(e)}",
            "supporting_image_ids": "none",
            "valid_image": True,
            "severity": "unknown"
        }
        repairs.append(f"VLM client crash: {str(e)}")
        return result, token_usage, False, repairs

    # 7. Parse and Validate/Repair VLM output
    vlm_result, schema_repairs = parse_model_response(raw_vlm_response, claim.claim_object, valid_image_ids)
    repairs.extend(schema_repairs)
    
    # 8. Merge deterministic and VLM risk flags
    final_risk_flags = set(vlm_result["risk_flags"])
    
    # Add any image processing error as blurry_image
    if has_image_processing_error:
        final_risk_flags.add("blurry_image")
        final_risk_flags.add("manual_review_required")
        repairs.append("Added blurry_image + manual_review_required because some images failed to load.")
        
    # Merge history flags
    for hf in history_flags:
        if hf != "none":
            final_risk_flags.add(hf)
            
    # Standardize 'none' behavior
    if len(final_risk_flags) > 1 and "none" in final_risk_flags:
        final_risk_flags.remove("none")
    if not final_risk_flags:
        final_risk_flags = {"none"}
        
    # Standardize list/string joins for output
    risk_flags_str = ";".join(sorted(list(final_risk_flags)))
    supporting_image_ids_str = ";".join(vlm_result["supporting_image_ids"])
    
    # Force evidence_standard_met = False if claim_status is not_enough_information
    if vlm_result["claim_status"] == "not_enough_information":
        vlm_result["evidence_standard_met"] = False
        
    # Force valid_image to be false if any image failed processing (conservative choice)
    final_valid_image = vlm_result["valid_image"]
    if has_image_processing_error:
        final_valid_image = False

    # 9. Format final prediction row in EXACT order of output schema
    result = {
        "user_id": claim.user_id,
        "image_paths": ";".join(claim.image_paths),
        "user_claim": claim.user_claim,
        "claim_object": claim.claim_object,
        "evidence_standard_met": str(vlm_result["evidence_standard_met"]).lower(),
        "evidence_standard_met_reason": vlm_result["evidence_standard_met_reason"],
        "risk_flags": risk_flags_str,
        "issue_type": vlm_result["issue_type"],
        "object_part": vlm_result["object_part"],
        "claim_status": vlm_result["claim_status"],
        "claim_status_justification": vlm_result["claim_status_justification"],
        "supporting_image_ids": supporting_image_ids_str,
        "valid_image": str(final_valid_image).lower(),
        "severity": vlm_result["severity"]
    }
    
    elapsed = time.time() - start_time
    logger.info(f"Processed claim for user_id {claim.user_id} in {elapsed:.2f}s (cached={was_cached})")
    
    return result, token_usage, was_cached, repairs

def run_pipeline_batch(
    claims: List[ClaimRow],
    histories: Dict[str, UserHistory],
    requirements: List[EvidenceRequirement],
    model: str = PRIMARY_MODEL,
    max_workers: int = 4
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Runs the pipeline over a batch of claims concurrently using a ThreadPool.
    
    Returns:
        (list_of_results_dicts, execution_metrics)
    """
    start_time = time.time()
    results = [None] * len(claims)  # keep same order as input
    
    total_input_tokens = 0
    total_output_tokens = 0
    cache_hits = 0
    api_calls = 0
    total_repairs = 0
    all_repairs = []
    
    # Map index to claim
    indexed_claims = {i: claim for i, claim in enumerate(claims)}
    
    logger.info(f"Starting batch pipeline for {len(claims)} claims with {max_workers} threads...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures_to_idx = {
            executor.submit(process_single_claim, claim, histories, requirements, model): idx
            for idx, claim in indexed_claims.items()
        }
        
        for future in as_completed(futures_to_idx):
            idx = futures_to_idx[future]
            try:
                res, tokens, cached, repairs_log = future.result()
                results[idx] = res
                
                # Update metrics
                total_input_tokens += tokens["input_tokens"]
                total_output_tokens += tokens["output_tokens"]
                if cached:
                    cache_hits += 1
                else:
                    api_calls += 1
                    
                total_repairs += len(repairs_log)
                all_repairs.extend([(claims[idx].user_id, r) for r in repairs_log])
                
            except Exception as e:
                logger.error(f"Thread worker for index {idx} failed with exception: {e}")
                # Create a bare minimum fallback so we never crash the batch
                claim = claims[idx]
                results[idx] = {
                    "user_id": claim.user_id,
                    "image_paths": ";".join(claim.image_paths),
                    "user_claim": claim.user_claim,
                    "claim_object": claim.claim_object,
                    "evidence_standard_met": "false",
                    "evidence_standard_met_reason": "Worker thread crashed.",
                    "risk_flags": "manual_review_required",
                    "issue_type": "unknown",
                    "object_part": "unknown",
                    "claim_status": "not_enough_information",
                    "claim_status_justification": f"The pipeline processing crashed: {str(e)}",
                    "supporting_image_ids": "none",
                    "valid_image": "true",
                    "severity": "unknown"
                }
                
    elapsed_time = time.time() - start_time
    
    metrics = {
        "elapsed_time": elapsed_time,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "cache_hits": cache_hits,
        "api_calls": api_calls,
        "total_repairs": total_repairs,
        "repairs_log": all_repairs
    }
    
    logger.info(f"Finished batch pipeline in {elapsed_time:.2f}s. "
                f"API Calls: {api_calls}, Cache Hits: {cache_hits}, Repairs: {total_repairs}")
                
    return results, metrics

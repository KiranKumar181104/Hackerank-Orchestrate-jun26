import argparse
import csv
import logging
import sys
import os
from pathlib import Path

# Add the code directory to path to resolve imports when running main.py directly
sys.path.append(str(Path(__file__).resolve().parent))

from src.config import (
    CLAIMS_CSV,
    USER_HISTORY_CSV,
    EVIDENCE_REQUIREMENTS_CSV,
    PRIMARY_MODEL,
    MAX_WORKERS
)
from src.data_loader import load_claims, load_user_history, load_evidence_requirements
from src.pipeline import run_pipeline_batch

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("main")

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
    "issue_type", "object_part", "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity"
]

def main():
    parser = argparse.ArgumentParser(description="Multi-Modal Evidence Review Pipeline CLI")
    parser.add_argument(
        "--input",
        type=str,
        default=str(CLAIMS_CSV),
        help="Path to the input claims CSV file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(os.getcwd()) / "output.csv"),
        help="Path to save the output CSV file"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=PRIMARY_MODEL,
        help="Anthropic VLM model name"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help="Maximum thread workers for batch processing"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    logger.info(f"Loading datasets...")
    logger.info(f"Input file: {input_path}")
    logger.info(f"User history: {USER_HISTORY_CSV}")
    logger.info(f"Evidence requirements: {EVIDENCE_REQUIREMENTS_CSV}")
    
    if not input_path.exists():
        logger.error(f"Input CSV file not found: {input_path}")
        sys.exit(1)
        
    try:
        claims = load_claims(input_path)
        histories = load_user_history(USER_HISTORY_CSV)
        requirements = load_evidence_requirements(EVIDENCE_REQUIREMENTS_CSV)
    except Exception as e:
        logger.error(f"Failed to load input CSVs: {e}")
        sys.exit(1)
        
    logger.info(f"Loaded {len(claims)} claim rows.")
    
    # Run the pipeline
    results, metrics = run_pipeline_batch(
        claims=claims,
        histories=histories,
        requirements=requirements,
        model=args.model,
        max_workers=args.workers
    )
    
    # Save the output CSV file
    logger.info(f"Saving predictions to {output_path}...")
    try:
        # Standard UTF-8 with standard newline handling
        with open(output_path, mode="w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            for row in results:
                # Select only the target columns in correct order
                filtered_row = {col: row[col] for col in OUTPUT_COLUMNS}
                writer.writerow(filtered_row)
        logger.info(f"Successfully wrote {len(results)} rows to {output_path}.")
    except Exception as e:
        logger.error(f"Failed to write output CSV: {e}")
        sys.exit(1)
        
    # Print operational statistics
    print("\n" + "="*50)
    print("OPERATIONAL RUN SUMMARY:")
    print("="*50)
    print(f"Total Rows Processed : {len(claims)}")
    print(f"API Calls Executed   : {metrics['api_calls']}")
    print(f"Cache Hits Retrieved : {metrics['cache_hits']}")
    print(f"Input Tokens Used    : {metrics['input_tokens']}")
    print(f"Output Tokens Used   : {metrics['output_tokens']}")
    print(f"Number of Repairs    : {metrics['total_repairs']}")
    print(f"Execution Latency    : {metrics['elapsed_time']:.2f} seconds")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()

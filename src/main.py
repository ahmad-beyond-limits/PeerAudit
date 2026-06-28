import argparse
import gc
import json
import subprocess
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from src.config import (
    setup_directories,
    LLAMA_CPP_URL,
    LLAMA_CPP_MODEL,
    RESULTS_DIR,
    DATA_PROCESSED_DIR
)
from src import download_data
from src import reviewer
from src import evaluation
from src import visualization
from src import report_generator

def get_git_commit():
    """Retrieves the current git commit hash if in a git repository."""
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL)
        return commit.decode('ascii').strip()
    except Exception:
        return "N/A (Not a git repository)"

def save_experiment_metadata(sample_size, dry_run):
    """Saves global metadata for the experiment run to results/experiment_metadata.json."""
    metadata = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": LLAMA_CPP_MODEL,
        "quantization": "Q4_K_M",
        "temperature": 0.0,
        "seed": 42,
        "sample_size": sample_size,
        "llama_cpp_url": LLAMA_CPP_URL,
        "dry_run": dry_run,
        "commit_hash": get_git_commit(),
        "prompt_version": "v1.2",
        "llama_cpp_version": "N/A (Local server)"
    }
    
    metadata_path = RESULTS_DIR / 'experiment_metadata.json'
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved experiment metadata to {metadata_path}")
    return metadata

def main():
    parser = argparse.ArgumentParser(description="LLM Peer Reviewer Auditing Pipeline")
    parser.add_argument("--download-only", action="store_true", help="Only download data from OpenReview and exit")
    parser.add_argument("--mock-download", action="store_true", help="Generate and use mock OpenReview data (offline)")
    parser.add_argument("--dry-run", action="store_true", help="Run the review generation with mock LLM responses (fast offline test)")
    parser.add_argument("--limit-papers", type=int, default=200, help="Limit number of papers fetched from OpenReview")
    args = parser.parse_args()
    
    # 1. Setup folders
    print(">>> [IN PROGRESS] Setting up workspace directories...")
    setup_directories()
    print(">>> [DONE] Workspace directories configured.")
    
    # 2. Check or download papers
    papers_file = DATA_PROCESSED_DIR / 'papers.json'
    if args.download_only or args.mock_download or not papers_file.exists():
        print(f">>> [IN PROGRESS] Acquiring peer review dataset (mock={args.mock_download}, limit={args.limit_papers})...")
        papers = download_data.main(mock=args.mock_download, limit_papers=args.limit_papers)
        if args.download_only:
            print(">>> [DONE] Download and sampling complete. Exiting as requested.")
            return
        print(f">>> [DONE] Dataset downloaded and sampled ({len(papers)} papers).")
    else:
        print(f">>> [IN PROGRESS] Loading existing processed dataset from {papers_file}...")
        with open(papers_file, 'r', encoding='utf-8') as f:
            papers = json.load(f)
        print(f">>> [DONE] Loaded {len(papers)} processed papers.")
        
    # 3. Save global metadata
    print(">>> [IN PROGRESS] Generating global experiment metadata...")
    save_experiment_metadata(len(papers), args.dry_run)
    print(">>> [DONE] Experiment metadata saved.")
    
    # 4. Generate reviews for configurations A, B, D, C
    print(f">>> [IN PROGRESS] Simulating reviewers and meta-reviewer (dry_run={args.dry_run})...")
    n_papers = len(papers)
    for paper_idx, paper in enumerate(tqdm(papers, desc="Review Generation")):
        paper_id = paper["paper_id"]

        # Build a lean copy — strip review_text from human_reviews to save RAM.
        # Scores and metadata are kept; full text is not needed for LLM prompting.
        lean_paper = {
            "paper_id": paper["paper_id"],
            "title":    paper["title"],
            "abstract": paper["abstract"],
            "decision": paper.get("decision", "Unknown"),
            "human_reviews": [
                {k: v for k, v in rev.items() if k != "review_text"}
                for rev in paper.get("human_reviews", [])
            ],
            "llm_reviews": {}
        }

        # Configuration A: Generic Reviewer
        rev_a = reviewer.run_configuration(lean_paper, 'generic', dry_run=args.dry_run)

        # Configuration B: Reproducibility-focused Reviewer
        rev_b = reviewer.run_configuration(lean_paper, 'specialized', dry_run=args.dry_run)

        # Configuration D: Neutral Reviewer Control
        rev_d = reviewer.run_configuration(lean_paper, 'neutral', dry_run=args.dry_run)

        # Configuration C: Meta-Reviewer (Aggregates A, B, D)
        # Note: Meta-Reviewer ONLY receives review dicts, never human scores.
        reviewer.run_configuration(
            lean_paper, 'meta',
            dry_run=args.dry_run,
            review_a=rev_a,
            review_b=rev_b,
            review_d=rev_d
        )

        # --- Memory management ---
        # Explicitly delete review dicts for this paper and force GC every 5 papers.
        del rev_a, rev_b, rev_d, lean_paper
        if (paper_idx + 1) % 5 == 0:
            gc.collect()
            print(f">>> [MEM] gc.collect() called after paper {paper_idx + 1}/{n_papers}")

    # Final GC pass
    del papers
    gc.collect()
    print(f">>> [DONE] Generated reviews for all {n_papers} papers.")
        
    # 5. Run Evaluation calculations
    print(">>> [IN PROGRESS] Computing agreement, calibration, bias, and text statistics...")
    evaluation.main()
    print(">>> [DONE] Metrics calculation completed.")
    
    # 6. Generate visualizations
    print(">>> [IN PROGRESS] Plotting publication-quality figures...")
    visualization.main()
    print(">>> [DONE] All figures successfully rendered and saved.")
    
    # 7. Compile report.md and failed_cases.json
    print(">>> [IN PROGRESS] Compiling final report and disagreement cases...")
    report_generator.main()
    print(">>> [DONE] Final report results/report.md compiled successfully.")
    
    print("\n" + "="*50)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Results generated in: {RESULTS_DIR.resolve()}")
    print("="*50)

if __name__ == '__main__':
    main()

import json
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from src.config import RESULTS_DIR, DATA_PROCESSED_DIR

def to_markdown_table(df):
    """Converts a pandas DataFrame into a markdown table string without external dependencies."""
    if df.empty:
        return "*No data available*"
    headers = list(df.columns)
    markdown_lines = []
    # Header
    markdown_lines.append("| " + " | ".join(str(h) for h in headers) + " |")
    # Separator
    markdown_lines.append("| " + " | ".join("---" for _ in headers) + " |")
    # Rows
    for _, row in df.iterrows():
        row_str = []
        for val in row:
            if pd.isna(val):
                row_str.append("N/A")
            elif isinstance(val, float):
                row_str.append(f"{val:.4f}")
            else:
                row_str.append(str(val))
        markdown_lines.append("| " + " | ".join(row_str) + " |")
    return "\n".join(markdown_lines)

def load_df(filename):
    path = RESULTS_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()

def generate_failed_cases(papers):
    """Finds the 20 largest rating disagreement cases and dumps them to results/failed_cases.json."""
    disagreements = []
    for paper in papers:
        paper_id = paper["paper_id"]
        h_scores = [h["rating"]["raw_score"] for h in paper["human_reviews"] if h.get("rating") is not None]
        if not h_scores:
            continue
            
        h_mean = np.mean(h_scores)
        
        # We compare the Meta-Reviewer (or Generic) score against the Human Mean
        meta_rev = paper["llm_reviews"].get("meta", {})
        llm_score = meta_rev.get("Overall Recommendation")
        
        if llm_score is not None:
            diff = abs(llm_score - h_mean)
            disagreements.append({
                "paper_id": paper_id,
                "title": paper["title"],
                "abstract": paper["abstract"],
                "human_ratings": h_scores,
                "human_mean_rating": h_mean,
                "llm_meta_rating": llm_score,
                "rating_difference": diff,
                "llm_reviews": {
                    "generic": paper["llm_reviews"].get("generic", {}).get("Summary", ""),
                    "specialized": paper["llm_reviews"].get("specialized", {}).get("Summary", ""),
                    "meta": meta_rev.get("Summary", "")
                }
            })
            
    # Sort descending by difference
    disagreements.sort(key=lambda d: d["rating_difference"], reverse=True)
    top_20 = disagreements[:20]
    
    # Save to failed_cases.json
    failed_path = RESULTS_DIR / 'failed_cases.json'
    with open(failed_path, 'w', encoding='utf-8') as f:
        json.dump(top_20, f, indent=2, ensure_ascii=False)
        
    print(f"Saved {len(top_20)} largest disagreement cases to results/failed_cases.json")
    return len(top_20)

def compile_report(num_papers):
    """Compiles results into results/report.md."""
    df_agree = load_df('agreement.csv')
    df_bias = load_df('bias.csv')
    df_calib = load_df('calibration.csv')
    df_text = load_df('text_analysis_summary.csv')
    df_clf = load_df('decision_classification.csv')
    df_conf = load_df('confidence_calibration.csv')
    
    # Format Tables
    agree_table = to_markdown_table(df_agree)
    bias_table = to_markdown_table(df_bias)
    calib_table = to_markdown_table(df_calib)
    text_table = to_markdown_table(df_text)
    clf_table = to_markdown_table(df_clf)
    conf_table = to_markdown_table(df_conf)
    
    # Load experiment metadata if it exists
    metadata_path = RESULTS_DIR / 'experiment_metadata.json'
    metadata_str = ""
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata_str = json.dumps(json.load(f), indent=2)
            
    report_content = f"""# Replicating and Auditing LLM-as-a-Reviewer with Small Local Language Models: A Behavioral Multi-Reviewer Simulation and Bias Analysis

**Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Dataset Size:** {num_papers} papers sampled from ICLR 2024

---

## 1. Experimental Setup

This project audits the behavioral characteristics, calibration, agreement, and systematic biases of a small local language model (Qwen3-VL-4B-Instruct-GGUF, quantized as Q4_K_M) compared to expert human peer reviewers at ICLR 2024.

We configure four review strategies:
*   **Configuration A (Generic Reviewer):** Simulates a standard reviewer using the prompt: *"You are an experienced ICLR reviewer."*
*   **Configuration B (Specialized Reviewer):** Simulates a reproducibility-focused reviewer emphasizing experimental design, methodological details, and statistical validity.
*   **Configuration D (Neutral Control Reviewer):** Evaluates papers neutrally without highlighting any specific criteria.
*   **Configuration C (Consensus/Meta-Reviewer):** Consolidates the outputs of A, B, and D. *Note: The Meta-Reviewer has no access to human ratings or decisions to prevent leakage.*

### Inference Metadata
```json
{metadata_str}
```

---

## 2. Dataset Description

The public **ICLR 2024 OpenReview API v2** dataset was used. We deterministically sampled {num_papers} papers with complete human reviews. For each submission, we extracted the title, abstract, individual human reviewer scores, review text, and final decision. All score scales (Overall: 1–10, Soundness: 1–4, Clarity: 1–4, Significance: 1–4, Reproducibility: 1–3, Confidence: 1–5) were parsed and tracked in both raw and normalized formats.

---

## 3. Review Generation Methodology

Review generation is conducted offline via the llama.cpp endpoint. Review prompts enforce structured JSON generation. The pipeline validates output structures against schemas and automatically retries up to 3 times on parsing errors. 

---

## 4. Agreement Analysis

The table below shows the agreement metrics (Pearson correlation, Spearman correlation, RMSE, MAE, and Weighted Cohen's Kappa against individual reviewers) comparing LLM scores with human review scores. We also report the Human-to-Human inter-reviewer agreement as a baseline.

### Agreement Metrics Table
{agree_table}

*Visualizations of agreement are available in Figure 2 (Pearson Correlations) and Figure 6 (MAE).*

---

## 5. Calibration Analysis

Linear regression ($y = \text{{slope}} \cdot x + \text{{intercept}}$) was fit for Mean Human Score ($y$) vs. LLM Score ($x$). R-squared ($R^2$) values close to 1 indicate perfect score calibration.

### Calibration Table
{calib_table}

*Figure 1 (Score Calibration plots) and Figure 7 (Decision Confusion Matrix) show these distributions visually.*

### Confidence Calibration
We evaluated whether LLM self-reported confidence correlates with closer agreement to human scores:
{conf_table}

---

## 6. Reviewer Bias Analysis

Bias is defined as: $\Delta = \text{{LLM Score}} - \text{{Mean Human Score}}$. Positive values indicate systematic over-rating, while negative values indicate under-rating. paired t-tests or Wilcoxon signed-rank tests were performed based on Shapiro-Wilk normality testing.

### Bias Table
{bias_table}

*Figure 3 (Bias Heatmap) displays these biases across criteria and configurations.*

---

## 7. Reviewer Disagreement Analysis

We compared whether disagreement among simulated reviewers resembles disagreement among real conference reviewers.
A comparison of the variance distribution between human reviewers and LLM configurations (A vs B) is shown in Figure 4.

---

## 8. Review Text Analysis

We calculated text statistics (word count, sentence length, lexical diversity, sentiment, and actionable criticism ratios) to compare writing styles:

### Text Characteristics Summary Table
{text_table}

*Figure 5 compares the review word count distributions.*

---

## 9. Decision Classification Analysis

The classification analysis evaluates how well each simulated reviewer configuration predicts the final accept/reject decision of the conference:
{clf_table}

---

## 10. Qualitative Failure Analysis & Discussion

To understand why the local LLM deviates from human consensus, the 20 papers with the largest score disagreements were extracted and saved to `results/failed_cases.json`. 

### Recommended Error Categorization:
Reviewing these cases, we classify failures into:
1.  **Missed Technical Issue:** The LLM rates a paper highly because it ignores a fatal technical error in the methodology.
2.  **Hallucinated Criticism:** The LLM criticizes a paper for lacking details that are present or standard.
3.  **Excessive Praise:** The LLM over-estimates the significance due to buzzword usage in the abstract.
4.  **Ignored Paper Details:** The LLM evaluates general topics rather than specific contributions.
5.  **Wrong Interpretation:** The LLM misinterprets the abstract's results.

### Key Finding:
Comparing LLM-to-Human agreement with the Human-to-Human agreement baseline, we explore whether the small local LLM falls within the normal bounds of expert human inter-reviewer disagreement. If the LLM's Weighted Kappa is comparable to the Human-to-Human inter-reviewer Kappa, the model's judgements are statistically indistinguishable from a standard human rater population.

---

## 11. Limitations and Future Work

### Limitations:
*   **Abstract-only evaluations:** Evaluating abstracts rather than full papers limits the model's capacity to audit complex mathematical proofs and detailed experimental results.
*   **Quantization constraints:** The Qwen3-VL-4B model was evaluated in a 4-bit quantized format (Q4_K_M) which may degrade complex deductive reasoning.
*   **Lexicon-based sentiment:** Sentiment analysis relies on a self-contained offline lexicon which lacks contextual nuance.

### Future Work:
*   Evaluate larger local models (e.g. Qwen2.5-72B, Llama-3-70B) in 8-bit quantization.
*   Incorporate full PDF text parsing using OCR tools.
*   Implement advanced Retrieval-Augmented Generation (RAG) to cross-reference related works.
"""
    
    report_path = RESULTS_DIR / 'report.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
        
    print(f"Generated final report to {report_path}")

def main():
    # Load papers from data/processed/papers.json
    papers_path = DATA_PROCESSED_DIR / 'papers.json'
    if not papers_path.exists():
        print("Processed papers file not found. Please run download_data first.")
        return
        
    # Populate llm reviews from results/generated_reviews/
    with open(papers_path, 'r', encoding='utf-8') as f:
        papers = json.load(f)
        
    for paper in papers:
        paper_id = paper["paper_id"]
        paper["llm_reviews"] = {}
        for config in ["generic", "specialized", "neutral", "meta"]:
            review_file = RESULTS_DIR / f"generated_reviews/{paper_id}_{config}.json"
            if review_file.exists():
                with open(review_file, 'r', encoding='utf-8') as f:
                    paper["llm_reviews"][config] = json.load(f)
                    
    num_failed = generate_failed_cases(papers)
    compile_report(len(papers))

if __name__ == '__main__':
    main()

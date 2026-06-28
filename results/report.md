# Replicating and Auditing LLM-as-a-Reviewer with Small Local Language Models: A Behavioral Multi-Reviewer Simulation and Bias Analysis

**Date:** 2026-06-28 14:54:45
**Dataset Size:** 50 papers sampled from ICLR 2024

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
{
  "date": "2026-06-28 08:33:05",
  "model": "llama cli -hf Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M",
  "quantization": "Q4_K_M",
  "temperature": 0.0,
  "seed": 42,
  "sample_size": 50,
  "llama_cpp_url": "http://localhost:8080/v1/chat/completions",
  "dry_run": false,
  "commit_hash": "N/A (Not a git repository)",
  "prompt_version": "v1.2",
  "llama_cpp_version": "N/A (Local server)"
}
```

---

## 2. Dataset Description

The public **ICLR 2024 OpenReview API v2** dataset was used. We deterministically sampled 50 papers with complete human reviews. For each submission, we extracted the title, abstract, individual human reviewer scores, review text, and final decision. All score scales (Overall: 1–10, Soundness: 1–4, Clarity: 1–4, Significance: 1–4, Reproducibility: 1–3, Confidence: 1–5) were parsed and tracked in both raw and normalized formats.

---

## 3. Review Generation Methodology

Review generation is conducted offline via the llama.cpp endpoint. Review prompts enforce structured JSON generation. The pipeline validates output structures against schemas and automatically retries up to 3 times on parsing errors. 

---

## 4. Agreement Analysis

The table below shows the agreement metrics (Pearson correlation, Spearman correlation, RMSE, MAE, and Weighted Cohen's Kappa against individual reviewers) comparing LLM scores with human review scores. We also report the Human-to-Human inter-reviewer agreement as a baseline.

### Agreement Metrics Table
| Configuration | Criterion | Pearson_R | Pearson_CI_Lower | Pearson_CI_Upper | Spearman_R | Spearman_CI_Lower | Spearman_CI_Upper | RMSE | MAE | Cohen_Kappa | Human_H2H_Kappa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| generic | Overall Recommendation | 0.4189 | 0.1898 | 0.6055 | 0.3971 | 0.1467 | 0.6110 | 2.9671 | 2.6352 | 0.1125 | 0.4244 |
| generic | Soundness | 0.5101 | 0.2752 | 0.7075 | 0.4680 | 0.2015 | 0.7044 | 1.1425 | 1.0112 | 0.1600 | 0.3189 |
| generic | Confidence | -0.0943 | -0.4500 | 0.2055 | -0.0294 | -0.3426 | 0.2425 | 0.6069 | 0.5003 | -0.0264 | 0.1045 |
| specialized | Overall Recommendation | 0.4876 | 0.2581 | 0.6614 | 0.4944 | 0.2563 | 0.6870 | 2.8863 | 2.6192 | 0.1151 | 0.4244 |
| specialized | Soundness | 0.4342 | 0.1853 | 0.6489 | 0.3934 | 0.1187 | 0.6394 | 1.0903 | 0.9472 | 0.1439 | 0.3189 |
| specialized | Confidence | -0.0978 | -0.4004 | 0.1930 | -0.0535 | -0.3352 | 0.2294 | 0.6178 | 0.5137 | -0.0435 | 0.1045 |
| neutral | Overall Recommendation | 0.4445 | 0.2270 | 0.6201 | 0.4206 | 0.1739 | 0.6265 | 2.9782 | 2.6752 | 0.1041 | 0.4244 |
| neutral | Soundness | 0.5017 | 0.2771 | 0.6906 | 0.4927 | 0.2464 | 0.7064 | 1.1702 | 1.0512 | 0.1421 | 0.3189 |
| neutral | Confidence | 0.0520 | -0.1719 | 0.2353 | 0.0617 | -0.1930 | 0.2714 | 0.5846 | 0.4937 | 0.0079 | 0.1045 |
| meta | Overall Recommendation | 0.5222 | 0.3144 | 0.6778 | 0.5333 | 0.2962 | 0.7149 | 2.8414 | 2.5752 | 0.1435 | 0.4244 |
| meta | Soundness | 0.5025 | 0.2682 | 0.6997 | 0.4542 | 0.1899 | 0.6828 | 1.1267 | 0.9912 | 0.1597 | 0.3189 |
| meta | Confidence | -0.0978 | -0.4004 | 0.1930 | -0.0535 | -0.3352 | 0.2294 | 0.6178 | 0.5137 | -0.0435 | 0.1045 |

*Visualizations of agreement are available in Figure 2 (Pearson Correlations) and Figure 6 (MAE).*

---

## 5. Calibration Analysis

Linear regression ($y = 	ext{slope} \cdot x + 	ext{intercept}$) was fit for Mean Human Score ($y$) vs. LLM Score ($x$). R-squared ($R^2$) values close to 1 indicate perfect score calibration.

### Calibration Table
| Configuration | Criterion | R_Squared | Slope | Intercept | Slope_StdErr | P_Value |
| --- | --- | --- | --- | --- | --- | --- |
| generic | Overall Recommendation | 0.1755 | 0.4762 | 1.1258 | 0.1490 | 0.0025 |
| generic | Soundness | 0.2602 | 0.4351 | 0.9660 | 0.1059 | 0.0002 |
| generic | Confidence | 0.0089 | -0.1656 | 4.2468 | 0.2523 | 0.5147 |
| specialized | Overall Recommendation | 0.2378 | 0.5771 | 0.4245 | 0.1491 | 0.0003 |
| specialized | Soundness | 0.1885 | 0.3740 | 1.2098 | 0.1120 | 0.0016 |
| specialized | Confidence | 0.0096 | -0.1359 | 4.1244 | 0.1996 | 0.4992 |
| neutral | Overall Recommendation | 0.1976 | 0.5321 | 0.7031 | 0.1548 | 0.0012 |
| neutral | Soundness | 0.2517 | 0.4578 | 0.8682 | 0.1139 | 0.0002 |
| neutral | Confidence | 0.0027 | 0.0799 | 3.2812 | 0.2215 | 0.7199 |
| meta | Overall Recommendation | 0.2727 | 0.6533 | -0.1069 | 0.1540 | 0.0001 |
| meta | Soundness | 0.2525 | 0.4289 | 0.9963 | 0.1065 | 0.0002 |
| meta | Confidence | 0.0096 | -0.1359 | 4.1244 | 0.1996 | 0.4992 |

*Figure 1 (Score Calibration plots) and Figure 7 (Decision Confusion Matrix) show these distributions visually.*

### Confidence Calibration
We evaluated whether LLM self-reported confidence correlates with closer agreement to human scores:
| Configuration | LLM_Confidence | Count | Mean_Abs_Error | Correlation |
| --- | --- | --- | --- | --- |
| generic | 3 | 3 | 1.2500 | 0.5000 |
| generic | 4 | 47 | 2.7236 | 0.3236 |
| neutral | 3 | 4 | 1.4958 | 0.9083 |
| neutral | 4 | 46 | 2.7777 | 0.3970 |
| specialized | 3 | 5 | 1.8967 | 0.5754 |
| specialized | 4 | 45 | 2.6994 | 0.4223 |

---

## 6. Reviewer Bias Analysis

Bias is defined as: $\Delta = 	ext{LLM Score} - 	ext{Mean Human Score}$. Positive values indicate systematic over-rating, while negative values indicate under-rating. paired t-tests or Wilcoxon signed-rank tests were performed based on Shapiro-Wilk normality testing.

### Bias Table
| Configuration | Criterion | Mean_Bias | Std_Bias | CI_Lower | CI_Upper | Test_Used | Test_Statistic | P_Value | Effect_Size_Type | Effect_Size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| generic | Overall Recommendation | 2.6352 | 1.3775 | 2.2724 | 3.0544 | Paired t-test | 13.5274 | 0.0000 | Cohen's d (paired) | 1.9131 |
| generic | Soundness | 1.0112 | 0.5373 | 0.8545 | 1.1633 | Paired t-test | 13.3065 | 0.0000 | Cohen's d (paired) | 1.8818 |
| generic | Confidence | 0.3457 | 0.5040 | 0.1989 | 0.4777 | Wilcoxon signed-rank test | 133.5000 | 0.0000 | Cliff's Delta | 0.5688 |
| specialized | Overall Recommendation | 2.5952 | 1.2762 | 2.2371 | 2.9678 | Paired t-test | 14.3796 | 0.0000 | Cohen's d (paired) | 2.0336 |
| specialized | Soundness | 0.9312 | 0.5729 | 0.7698 | 1.0960 | Paired t-test | 11.4926 | 0.0000 | Cohen's d (paired) | 1.6253 |
| specialized | Confidence | 0.3057 | 0.5424 | 0.1546 | 0.4540 | Wilcoxon signed-rank test | 194.0000 | 0.0001 | Cliff's Delta | 0.5080 |
| neutral | Overall Recommendation | 2.6752 | 1.3221 | 2.3167 | 3.0533 | Wilcoxon signed-rank test | 0.0000 | 0.0000 | Cliff's Delta | 0.8628 |
| neutral | Soundness | 1.0512 | 0.5195 | 0.9043 | 1.1937 | Paired t-test | 14.3083 | 0.0000 | Cohen's d (paired) | 2.0235 |
| neutral | Confidence | 0.3257 | 0.4904 | 0.1852 | 0.4577 | Paired t-test | 4.6960 | 0.0000 | Cohen's d (paired) | 0.6641 |
| meta | Overall Recommendation | 2.5752 | 1.2131 | 2.2367 | 2.9460 | Paired t-test | 15.0110 | 0.0000 | Cohen's d (paired) | 2.1229 |
| meta | Soundness | 0.9912 | 0.5412 | 0.8396 | 1.1424 | Paired t-test | 12.9510 | 0.0000 | Cohen's d (paired) | 1.8315 |
| meta | Confidence | 0.3057 | 0.5424 | 0.1546 | 0.4540 | Wilcoxon signed-rank test | 194.0000 | 0.0001 | Cliff's Delta | 0.5080 |

*Figure 3 (Bias Heatmap) displays these biases across criteria and configurations.*

---

## 7. Reviewer Disagreement Analysis

We compared whether disagreement among simulated reviewers resembles disagreement among real conference reviewers.
A comparison of the variance distribution between human reviewers and LLM configurations (A vs B) is shown in Figure 4.

---

## 8. Review Text Analysis

We calculated text statistics (word count, sentence length, lexical diversity, sentiment, and actionable criticism ratios) to compare writing styles:

### Text Characteristics Summary Table
| Group | Word_Count | Lexical_Diversity | Avg_Sentence_Length | Sentiment_Polarity | Actionable_Ratio | Strength_Count | Weakness_Count | Question_Count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| generic | 269.1200 | 0.5982 | 16.1266 | 0.7422 | 0.1877 | 3.6000 | 3.7200 | 3.6000 |
| meta | 297.3800 | 0.5960 | 16.6218 | 0.5964 | 0.2470 | 3.4200 | 4.0000 | 4.2000 |
| neutral | 233.6400 | 0.6266 | 16.4915 | 0.5685 | 0.2329 | 3.5000 | 3.4400 | 2.9400 |
| specialized | 247.6000 | 0.6224 | 15.3655 | 0.7431 | 0.2444 | 3.5000 | 3.5200 | 3.4200 |

*Figure 5 compares the review word count distributions.*

---

## 9. Decision Classification Analysis

The classification analysis evaluates how well each simulated reviewer configuration predicts the final accept/reject decision of the conference:
| Configuration | Accuracy | Precision | Recall | F1_Score | Sample_Size |
| --- | --- | --- | --- | --- | --- |
| generic | 0.2973 | 0.2571 | 1.0000 | 0.4091 | 37 |
| specialized | 0.2703 | 0.2500 | 1.0000 | 0.4000 | 37 |
| neutral | 0.2703 | 0.2500 | 1.0000 | 0.4000 | 37 |
| meta | 0.2703 | 0.2500 | 1.0000 | 0.4000 | 37 |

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

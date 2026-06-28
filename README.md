# Replicating and Auditing LLM-as-a-Reviewer with Small Local Language Models: A Behavioral Multi-Reviewer Simulation and Bias Analysis

## Executive Summary

Large Language Models (LLMs) have recently demonstrated promising performance as automated peer reviewers. However, most prior work evaluates large proprietary cloud models, leaving open the question of whether lightweight, locally deployable models can exhibit comparable reviewing behavior.

This study investigated the capabilities and limitations of **Qwen3-VL-4B-Instruct-GGUF (Q4_K_M)** running entirely offline via `llama.cpp`. Rather than proposing an automated reviewing system for production use, our goal was to audit how closely a small local LLM reproduces human reviewing behavior, identify systematic biases in its evaluations, and explore whether multi-agent consensus approaches improve alignment with human expert reviewers.

## Study Design and Dataset

We utilized the public **ICLR 2024 OpenReview** dataset. For a deterministic random sample of 50 submitted papers, we collected:

* Paper abstracts
* Individual human reviewer scores
* Individual reviewer comments
* Mean reviewer scores
* Final acceptance decisions

The evaluations were mapped to the official ICLR review rubric:
* Soundness
* Clarity
* Significance
* Reproducibility
* Overall Recommendation

## Experimental Methodology

We compared four distinct review-generation strategies to determine if explicit prompting or consensus improves the LLM's reviewing capabilities:

1. **Generic Reviewer:** A baseline zero-shot reviewer simulating a standard ICLR reviewer.
2. **Specialized Reviewer:** A reviewer prompted with a specific specialization (e.g., reproducibility-focused), prioritizing experimental design, methodological transparency, and statistical validity.
3. **Neutral Control Reviewer:** A reviewer prompted to evaluate papers neutrally without highlighting any specific criteria.
4. **Consensus Meta-Reviewer:** An aggregating LLM agent that synthesized the outputs from the Generic, Specialized, and Neutral reviewers to produce a final numerical score and consolidated review. This mimics the multi-review discussion process commonly used at machine learning conferences.

## Model Configuration

The study was conducted using **Qwen3-VL-4B-Instruct**, a lightweight 4-billion parameter model. To simulate resource-constrained local environments, the model was quantized to 4-bit (Q4_K_M) and run completely offline using the `llama.cpp` inference engine with strict zero-temperature generation for deterministic outputs.

## Results and Interpretation

The quantitative and qualitative analyses revealed several critical findings regarding the behavior of small local LLMs in academic peer review. 

### 1. The Positivity Bias: Systemic Leniency

![Reviewer Score Bias Heatmap](results/figures/fig3_bias_heatmap.png)

**Interpretation:** The bias heatmap clearly demonstrates a massive and systemic positivity bias across all simulated reviewer configurations. On the 10-point "Overall Recommendation" scale, the LLM over-rated papers by an average of approximately **+2.6 points** compared to the human mean score. This indicates the model fundamentally lacks the critical rigor of human experts and acts more as a cheerleader than an auditor, essentially rubber-stamping abstract claims without critical skepticism.

### 2. Agreement with Human Experts

![Pearson Correlations](results/figures/fig2_pearson_correlations.png)

**Interpretation:** The LLM's agreement with human reviewers is positive but weak. The Pearson correlation for Overall Recommendation ranged from ~0.41 to ~0.52. While the model can loosely distinguish between highly-rated and poorly-rated papers, its Inter-Rater Reliability (Weighted Cohen's Kappa) is between 0.10 and 0.14. For context, the human-to-human inter-reviewer agreement (Kappa) is 0.42. The LLM agrees with humans far less often than humans agree with each other. 

### 3. Score Calibration and Score Compression

![Score Calibration](results/figures/fig1_calibration.png)

**Interpretation:** The calibration scatter plots visually highlight the model's inability to penalize papers. The human scores (y-axis) are distributed normally across the entire scale (1 to 10). Conversely, the LLM scores (x-axis) are heavily compressed into the high-end range (6, 7, 8). The low R-squared values confirm that raw LLM scores are poor linear predictors of true human consensus.

### 4. Variance and Disagreement

![Distribution of Reviewer Disagreement](results/figures/fig4_disagreement_distribution.png)

**Interpretation:** This density plot compares the variance *among* human reviewers (blue) against the variance *among* LLM configurations (yellow). The sharp, narrow yellow spike indicates that the different LLM personas (Generic, Specialized, Neutral) almost always agree with each other—they all uniformly give high scores. Human reviewers, shown by the wide blue curve, frequently disagree with one another. The LLM configurations lack the natural diversity of opinion found in actual scientific peer review panels.

### 5. Review Depth and the Meta-Reviewer Advantage

![Comparison of Review Word Count](results/figures/fig5_review_length.png)

**Interpretation:** Among all tested configurations, the **Consensus Meta-Reviewer** strategy performed the best. It achieved the highest correlation with human scores (Pearson R = 0.52) and the best calibration. As seen in the review length boxplots, the Meta-Reviewer (red box) wrote the longest, most substantial reviews. By synthesizing multiple perspectives, the Meta-Reviewer generated slightly more critical evaluations, identifying more specific weaknesses and asking more probing questions than the standalone single-prompt models.

## Limitations and Future Work

While this study maps the performance envelope of lightweight local models, several limitations contextualize these findings:

1. **Abstract-Only Evaluations:** Evaluating abstracts rather than full PDF papers severely limits the model's capacity to audit complex mathematical proofs, verify experimental claims, and identify methodological flaws.
2. **Model Size and Quantization:** The 4B parameter model, further constrained by 4-bit quantization, may lack the complex deductive reasoning capabilities inherent in larger models (e.g., 70B+ parameters).
3. **RLHF Alignment:** Small models are heavily fine-tuned with Reinforcement Learning from Human Feedback (RLHF) to be polite, helpful, and agreeable. This conversational fine-tuning likely contributes to the observed systemic positivity bias, making the model hesitant to deliver harsh or reject-level critiques.

**Future Work** should evaluate larger local models (e.g., Llama-3-70B) in higher precision, incorporate full-text PDF parsing (e.g., using specialized OCR), and implement Retrieval-Augmented Generation (RAG) to allow the model to cross-reference related works during the review process.

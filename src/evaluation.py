import json
import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score
from src.config import DATA_PROCESSED_DIR, RESULTS_DIR, RESULTS_GENERATED_DIR
from src.statistics import run_paired_test, bootstrap_ci_mean, bootstrap_ci_correlation
import scipy.stats as stats

# Predefined lexicons for sentiment analysis
POSITIVE_WORDS = {"good", "excellent", "strong", "novel", "robust", "clear", "solid", "efficient", "well", "great", "outstanding", "elegant", "thorough", "significant"}
NEGATIVE_WORDS = {"weak", "insufficient", "unclear", "fail", "missing", "error", "poor", "ignore", "limited", "defect", "flawed", "incorrect", "incomplete", "typo"}

ACTIONABLE_KEYWORDS = ["should", "please", "would be helpful", "need to", "suggest", "recommend", "must", "can you", "provide", "report", "compare", "add", "explain", "clarify", "conduct", "verify"]

def split_sentences(text):
    """Splits text into sentences using simple regex."""
    if not text:
        return []
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

def get_word_count(text):
    if not text:
        return 0
    return len(text.split())

def calculate_ttr(text):
    """Computes Type-Token Ratio (Lexical Diversity)."""
    if not text:
        return 0.0
    words = [w.lower().strip(".,!?;:()\"'") for w in text.split()]
    words = [w for w in words if w]
    if not words:
        return 0.0
    return len(set(words)) / len(words)

def calculate_sentiment_polarity(text):
    """Calculates simple lexical sentiment polarity: (pos - neg) / (pos + neg + 1e-5)"""
    if not text:
        return 0.0
    words = [w.lower().strip(".,!?;:()\"'") for w in text.split()]
    pos_count = sum(1 for w in words if w in POSITIVE_WORDS)
    neg_count = sum(1 for w in words if w in NEGATIVE_WORDS)
    denom = pos_count + neg_count
    if denom == 0:
        return 0.0
    return (pos_count - neg_count) / denom

def is_actionable(sentence):
    """Determines if a sentence is actionable by looking for actionable keywords."""
    s_lower = sentence.lower()
    return any(kw in s_lower for kw in ACTIONABLE_KEYWORDS)

def count_actionable_criticism(items_list):
    """Counts actionable sentences in a list of text items (e.g. weaknesses/questions)."""
    total_sentences = 0
    actionable_sentences = 0
    for item in items_list:
        sentences = split_sentences(item)
        for s in sentences:
            total_sentences += 1
            if is_actionable(s):
                actionable_sentences += 1
    return actionable_sentences, total_sentences

def load_evaluation_data():
    """Loads sampled papers and their generated reviews."""
    papers_path = DATA_PROCESSED_DIR / 'papers.json'
    if not papers_path.exists():
        raise FileNotFoundError("Processed papers file not found. Please run download_data first.")
        
    with open(papers_path, 'r', encoding='utf-8') as f:
        papers = json.load(f)
        
    # Populate llm reviews from results/generated_reviews/
    for paper in papers:
        paper_id = paper["paper_id"]
        paper["llm_reviews"] = {}
        for config in ["generic", "specialized", "neutral", "meta"]:
            review_file = RESULTS_GENERATED_DIR / f"{paper_id}_{config}.json"
            if review_file.exists():
                with open(review_file, 'r', encoding='utf-8') as f:
                    paper["llm_reviews"][config] = json.load(f)
                    
    return papers

def analyze_agreement(papers):
    """Computes correlation and error metrics against human mean and individual reviewers."""
    configs = ["generic", "specialized", "neutral", "meta"]
    criteria = ["Overall Recommendation", "Soundness", "Clarity", "Significance", "Reproducibility", "Confidence"]
    
    records = []
    
    # Calculate Human-to-Human agreement baseline first
    h2h_pairs = []
    for paper in papers:
        reviews = paper["human_reviews"]
        for i in range(len(reviews)):
            for j in range(i + 1, len(reviews)):
                h2h_pairs.append((reviews[i], reviews[j]))
                
    h2h_kappa = {}
    for crit in criteria:
        h_vals_1 = []
        h_vals_2 = []
        for h1, h2 in h2h_pairs:
            v1 = h1.get(crit.lower().replace("overall recommendation", "rating"))
            v2 = h2.get(crit.lower().replace("overall recommendation", "rating"))
            if v1 and v2:
                h_vals_1.append(v1["raw_score"])
                h_vals_2.append(v2["raw_score"])
        if h_vals_1 and h_vals_2:
            try:
                # We compute weighted kappa using quadratic weights
                h2h_kappa[crit] = cohen_kappa_score(h_vals_1, h_vals_2, weights='quadratic')
            except Exception:
                h2h_kappa[crit] = np.nan
        else:
            h2h_kappa[crit] = np.nan

    agreement_rows = []
    for config in configs:
        for crit in criteria:
            llm_key = crit
            human_key = crit.lower().replace("overall recommendation", "rating")
            
            llm_vals = []
            human_means = []
            
            # For individual kappa
            indiv_llm = []
            indiv_human = []
            
            for paper in papers:
                if config not in paper["llm_reviews"]:
                    continue
                llm_rev = paper["llm_reviews"][config]
                h_revs = paper["human_reviews"]
                
                # Check for ethics special handling (handled separately, but keep standard loop for these)
                if llm_key not in llm_rev:
                    continue
                    
                llm_score = llm_rev[llm_key]
                if llm_score is None:
                    continue
                    
                # Collect human reviews for this paper
                h_scores = [h[human_key]["raw_score"] for h in h_revs if h.get(human_key) is not None]
                if not h_scores:
                    continue
                    
                mean_h = np.mean(h_scores)
                llm_vals.append(llm_score)
                human_means.append(mean_h)
                
                for h_score in h_scores:
                    indiv_llm.append(llm_score)
                    indiv_human.append(h_score)
                    
            if not llm_vals:
                continue
                
            llm_vals = np.array(llm_vals)
            human_means = np.array(human_means)
            
            # Pearson & Spearman
            pears_r, pears_low, pears_high = bootstrap_ci_correlation(llm_vals, human_means, "pearson")
            spear_r, spear_low, spear_high = bootstrap_ci_correlation(llm_vals, human_means, "spearman")
            
            # RMSE & MAE
            rmse = np.sqrt(np.mean((llm_vals - human_means)**2))
            mae = np.mean(np.abs(llm_vals - human_means))
            
            # Weighted Cohen's Kappa against individual human reviewers
            if indiv_llm and indiv_human:
                try:
                    kappa = cohen_kappa_score(indiv_llm, indiv_human, weights='quadratic')
                except Exception:
                    kappa = np.nan
            else:
                kappa = np.nan
                
            agreement_rows.append({
                "Configuration": config,
                "Criterion": crit,
                "Pearson_R": pears_r,
                "Pearson_CI_Lower": pears_low,
                "Pearson_CI_Upper": pears_high,
                "Spearman_R": spear_r,
                "Spearman_CI_Lower": spear_low,
                "Spearman_CI_Upper": spear_high,
                "RMSE": rmse,
                "MAE": mae,
                "Cohen_Kappa": kappa,
                "Human_H2H_Kappa": h2h_kappa.get(crit, np.nan)
            })
            
    df_agreement = pd.DataFrame(agreement_rows)
    df_agreement.to_csv(RESULTS_DIR / 'agreement.csv', index=False)
    print("Saved agreement metrics to results/agreement.csv")
    return df_agreement

def analyze_bias(papers):
    """Computes bias: LLM Score - Human Mean Score, with bootstrap CIs and paired significance tests."""
    configs = ["generic", "specialized", "neutral", "meta"]
    criteria = ["Overall Recommendation", "Soundness", "Clarity", "Significance", "Reproducibility", "Confidence"]
    
    bias_rows = []
    
    for config in configs:
        for crit in criteria:
            llm_key = crit
            human_key = crit.lower().replace("overall recommendation", "rating")
            
            biases = []
            llm_vals = []
            human_means = []
            
            for paper in papers:
                if config not in paper["llm_reviews"]:
                    continue
                llm_rev = paper["llm_reviews"][config]
                h_revs = paper["human_reviews"]
                
                if llm_key not in llm_rev or llm_rev[llm_key] is None:
                    continue
                    
                h_scores = [h[human_key]["raw_score"] for h in h_revs if h.get(human_key) is not None]
                if not h_scores:
                    continue
                    
                mean_h = np.mean(h_scores)
                bias = llm_rev[llm_key] - mean_h
                biases.append(bias)
                llm_vals.append(llm_rev[llm_key])
                human_means.append(mean_h)
                
            if not biases:
                continue
                
            mean_bias = np.mean(biases)
            std_bias = np.std(biases, ddof=1) if len(biases) > 1 else 0.0
            ci_low, ci_high = bootstrap_ci_mean(biases)
            
            # Hypothesis test LLM vs Human Mean
            test_res = run_paired_test(llm_vals, human_means)
            
            bias_rows.append({
                "Configuration": config,
                "Criterion": crit,
                "Mean_Bias": mean_bias,
                "Std_Bias": std_bias,
                "CI_Lower": ci_low,
                "CI_Upper": ci_high,
                "Test_Used": test_res["test_name"],
                "Test_Statistic": test_res["statistic"],
                "P_Value": test_res["p_value"],
                "Effect_Size_Type": test_res["effect_size_name"],
                "Effect_Size": test_res["effect_size"]
            })
            
    df_bias = pd.DataFrame(bias_rows)
    df_bias.to_csv(RESULTS_DIR / 'bias.csv', index=False)
    print("Saved bias analysis to results/bias.csv")
    return df_bias

def analyze_calibration(papers):
    """Performs linear regression calibration analysis: Mean Human Score ~ LLM Score."""
    configs = ["generic", "specialized", "neutral", "meta"]
    criteria = ["Overall Recommendation", "Soundness", "Clarity", "Significance", "Reproducibility", "Confidence"]
    
    calibration_rows = []
    
    for config in configs:
        for crit in criteria:
            llm_key = crit
            human_key = crit.lower().replace("overall recommendation", "rating")
            
            llm_vals = []
            human_means = []
            
            for paper in papers:
                if config not in paper["llm_reviews"]:
                    continue
                llm_rev = paper["llm_reviews"][config]
                h_revs = paper["human_reviews"]
                
                if llm_key not in llm_rev or llm_rev[llm_key] is None:
                    continue
                    
                h_scores = [h[human_key]["raw_score"] for h in h_revs if h.get(human_key) is not None]
                if not h_scores:
                    continue
                    
                llm_vals.append(llm_rev[llm_key])
                human_means.append(np.mean(h_scores))
                
            if not llm_vals or len(llm_vals) < 2:
                continue
                
            # Perform linear regression: human_means = slope * llm_vals + intercept
            slope, intercept, r_value, p_value, std_err = stats.linregress(llm_vals, human_means)
            
            calibration_rows.append({
                "Configuration": config,
                "Criterion": crit,
                "R_Squared": r_value**2,
                "Slope": slope,
                "Intercept": intercept,
                "Slope_StdErr": std_err,
                "P_Value": p_value
            })
            
    df_calibration = pd.DataFrame(calibration_rows)
    df_calibration.to_csv(RESULTS_DIR / 'calibration.csv', index=False)
    print("Saved calibration analysis to results/calibration.csv")
    return df_calibration

def analyze_confidence_calibration(papers):
    """Analyzes if higher LLM confidence corresponds to lower absolute review errors."""
    configs = ["generic", "specialized", "neutral"]
    records = []
    
    for config in configs:
        for paper in papers:
            if config not in paper["llm_reviews"]:
                continue
            llm_rev = paper["llm_reviews"][config]
            h_revs = paper["human_reviews"]
            
            llm_rating = llm_rev.get("Overall Recommendation")
            llm_conf = llm_rev.get("Confidence")
            
            if llm_rating is None or llm_conf is None:
                continue
                
            h_scores = [h["rating"]["raw_score"] for h in h_revs if h.get("rating") is not None]
            if not h_scores:
                continue
                
            h_mean = np.mean(h_scores)
            abs_error = abs(llm_rating - h_mean)
            
            records.append({
                "Configuration": config,
                "LLM_Confidence": llm_conf,
                "Abs_Error": abs_error,
                "LLM_Score": llm_rating,
                "Human_Mean": h_mean
            })
            
    if not records:
        return pd.DataFrame()
        
    df = pd.DataFrame(records)
    
    # Calculate stats per confidence level
    conf_stats = []
    for (config, conf), group in df.groupby(["Configuration", "LLM_Confidence"]):
        conf_stats.append({
            "Configuration": config,
            "LLM_Confidence": conf,
            "Count": len(group),
            "Mean_Abs_Error": group["Abs_Error"].mean(),
            "Correlation": group["LLM_Score"].corr(group["Human_Mean"])
        })
        
    df_conf = pd.DataFrame(conf_stats)
    df_conf.to_csv(RESULTS_DIR / 'confidence_calibration.csv', index=False)
    print("Saved confidence calibration to results/confidence_calibration.csv")
    return df_conf

def analyze_classification(papers):
    """Evaluates Accept/Reject classification accuracy for each LLM configuration."""
    configs = ["generic", "specialized", "neutral", "meta"]
    records = []
    
    # Decision map
    # Decisions in OpenReview can be "Accept (Oral)", "Accept (Spotlight)", "Accept (Poster)", "Reject"
    # Map them to binary 1 (Accept) and 0 (Reject)
    
    y_true = []
    y_preds = {c: [] for c in configs}
    
    valid_papers = 0
    for paper in papers:
        decision_str = str(paper.get("decision", "")).lower()
        if "accept" in decision_str:
            true_decision = 1
        elif "reject" in decision_str:
            true_decision = 0
        else:
            continue  # Skip unknown decisions
            
        # Check if we have all configurations
        if not all(c in paper["llm_reviews"] for c in configs):
            continue
            
        y_true.append(true_decision)
        valid_papers += 1
        
        for c in configs:
            llm_rating = paper["llm_reviews"][c].get("Overall Recommendation")
            # Map rating >= 6 to Accept (1), else Reject (0)
            pred_decision = 1 if llm_rating is not None and llm_rating >= 6 else 0
            y_preds[c].append(pred_decision)
            
    if valid_papers == 0:
        print("No papers with valid accept/reject decisions for classification.")
        return pd.DataFrame()
        
    clf_metrics = []
    for c in configs:
        acc = accuracy_score(y_true, y_preds[c])
        prec = precision_score(y_true, y_preds[c], zero_division=0)
        rec = recall_score(y_true, y_preds[c], zero_division=0)
        f1 = f1_score(y_true, y_preds[c], zero_division=0)
        
        clf_metrics.append({
            "Configuration": c,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1_Score": f1,
            "Sample_Size": valid_papers
        })
        
    df_clf = pd.DataFrame(clf_metrics)
    df_clf.to_csv(RESULTS_DIR / 'decision_classification.csv', index=False)
    print("Saved decision classification metrics to results/decision_classification.csv")
    return df_clf

def analyze_disagreement(papers):
    """Compares the distribution of reviewer disagreement (variances) between humans and LLMs (A vs B)."""
    disagreement_records = []
    
    for paper in papers:
        h_revs = paper["human_reviews"]
        h_scores = [h["rating"]["raw_score"] for h in h_revs if h.get("rating") is not None]
        
        if len(h_scores) < 2:
            continue
            
        # Human variance
        h_var = np.var(h_scores, ddof=1)
        h_std = np.std(h_scores, ddof=1)
        
        # LLM A (generic) vs B (specialized) disagreement
        gen_rev = paper["llm_reviews"].get("generic", {})
        spec_rev = paper["llm_reviews"].get("specialized", {})
        neut_rev = paper["llm_reviews"].get("neutral", {})
        
        g_score = gen_rev.get("Overall Recommendation")
        s_score = spec_rev.get("Overall Recommendation")
        n_score = neut_rev.get("Overall Recommendation")
        
        if g_score is not None and s_score is not None:
            # Variance between A and B
            llm_ab_var = np.var([g_score, s_score], ddof=1)
            llm_ab_std = np.std([g_score, s_score], ddof=1)
            
            # Variance between A, B, and D
            llm_all_var = np.var([g_score, s_score, n_score], ddof=1) if n_score is not None else np.nan
            
            disagreement_records.append({
                "paper_id": paper["paper_id"],
                "Human_Variance": h_var,
                "Human_Std": h_std,
                "LLM_AB_Variance": llm_ab_var,
                "LLM_AB_Std": llm_ab_std,
                "LLM_All_Variance": llm_all_var
            })
            
    if not disagreement_records:
        return pd.DataFrame()
        
    df_dis = pd.DataFrame(disagreement_records)
    df_dis.to_csv(RESULTS_DIR / 'disagreement.csv', index=False)
    
    # Compare human vs LLM AB variance distributions
    valid_vars = df_dis.dropna(subset=["Human_Variance", "LLM_AB_Variance"])
    if not valid_vars.empty:
        test_res = run_paired_test(valid_vars["LLM_AB_Variance"], valid_vars["Human_Variance"])
        print(f"Disagreement Comparison (LLM A-vs-B vs Human Variance): {test_res['test_name']} p-val = {test_res['p_value']:.4f}")
        
    return df_dis

def analyze_text_characteristics(papers):
    """Performs qualitative text analysis of human and LLM reviews (length, diversity, sentiment, actionability)."""
    configs = ["generic", "specialized", "neutral", "meta"]
    text_records = []
    
    # 1. Collect human review text metrics
    for paper in papers:
        for h in paper["human_reviews"]:
            text = h.get("review_text", "")
            if not text:
                continue
                
            w_count = get_word_count(text)
            ttr = calculate_ttr(text)
            sentences = split_sentences(text)
            avg_sent_len = w_count / len(sentences) if sentences else 0.0
            sentiment = calculate_sentiment_polarity(text)
            
            # For actionability, we estimate based on the entire human review sentences
            act_cnt = sum(1 for s in sentences if is_actionable(s))
            act_ratio = act_cnt / len(sentences) if sentences else 0.0
            
            text_records.append({
                "Group": "human",
                "Word_Count": w_count,
                "Lexical_Diversity": ttr,
                "Avg_Sentence_Length": avg_sent_len,
                "Sentiment_Polarity": sentiment,
                "Actionable_Ratio": act_ratio,
                "Strength_Count": len(re.findall(r'(?i)strength', text)), # Proxy for human reviews
                "Weakness_Count": len(re.findall(r'(?i)weakness', text)),
                "Question_Count": len(re.findall(r'\?', text))
            })
            
    # 2. Collect LLM review text metrics
    for c in configs:
        for paper in papers:
            if c not in paper["llm_reviews"]:
                continue
            llm_rev = paper["llm_reviews"][c]
            
            # Reconstruct the review text to analyze overall style
            strengths_text = " ".join(llm_rev.get("Strengths", []))
            weaknesses_text = " ".join(llm_rev.get("Weaknesses", []))
            questions_text = " ".join(llm_rev.get("Questions", []))
            summary_text = llm_rev.get("Summary", "")
            
            full_text = f"Strengths: {strengths_text}\nWeaknesses: {weaknesses_text}\nQuestions: {questions_text}\nSummary: {summary_text}"
            w_count = get_word_count(full_text)
            ttr = calculate_ttr(full_text)
            
            sentences = split_sentences(full_text)
            avg_sent_len = w_count / len(sentences) if sentences else 0.0
            sentiment = calculate_sentiment_polarity(full_text)
            
            # Actionable criticism ratio on Weaknesses + Questions specifically
            criticism_items = llm_rev.get("Weaknesses", []) + llm_rev.get("Questions", [])
            act_cnt, crit_sent_cnt = count_actionable_criticism(criticism_items)
            act_ratio = act_cnt / (crit_sent_cnt + 1e-5)
            
            text_records.append({
                "Group": c,
                "Word_Count": w_count,
                "Lexical_Diversity": ttr,
                "Avg_Sentence_Length": avg_sent_len,
                "Sentiment_Polarity": sentiment,
                "Actionable_Ratio": act_ratio,
                "Strength_Count": len(llm_rev.get("Strengths", [])),
                "Weakness_Count": len(llm_rev.get("Weaknesses", [])),
                "Question_Count": len(llm_rev.get("Questions", []))
            })
            
    df_text = pd.DataFrame(text_records)
    df_text.to_csv(RESULTS_DIR / 'text_analysis.csv', index=False)
    
    # Calculate group-level aggregates
    summary_df = df_text.groupby("Group").mean().reset_index()
    summary_df.to_csv(RESULTS_DIR / 'text_analysis_summary.csv', index=False)
    print("Saved text analysis to results/text_analysis.csv")
    return df_text

def main():
    papers = load_evaluation_data()
    print(f"Loaded {len(papers)} papers for evaluation.")
    
    analyze_agreement(papers)
    analyze_bias(papers)
    analyze_calibration(papers)
    analyze_confidence_calibration(papers)
    analyze_classification(papers)
    analyze_disagreement(papers)
    analyze_text_characteristics(papers)
    
if __name__ == '__main__':
    main()

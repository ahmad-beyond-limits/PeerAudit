import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix
from src.config import RESULTS_FIGURES_DIR, RESULTS_DIR

# Set professional plotting style
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 15,
    'figure.dpi': 300,
    'savefig.dpi': 300
})

# Safe color palette
PALETTE = sns.color_palette("muted")

def load_data(filename):
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Result file {filename} not found. Run evaluation.py first.")
    return pd.read_csv(path)

def plot_fig1_calibration():
    """Figure 1: Overall score calibration (2x2 grid for configurations)."""
    # Load processed papers to extract ratings directly
    papers_path = RESULTS_DIR / '../data/processed/papers.json'
    if not papers_path.exists():
        return
        
    with open(papers_path, 'r', encoding='utf-8') as f:
        papers = json.load(f)
        
    configs = ["generic", "specialized", "neutral", "meta"]
    records = []
    
    for paper in papers:
        paper_id = paper["paper_id"]
        # Populate LLM reviews from generated files
        for config in configs:
            review_file = RESULTS_DIR / f"generated_reviews/{paper_id}_{config}.json"
            if review_file.exists():
                with open(review_file, 'r', encoding='utf-8') as f:
                    llm_rev = json.load(f)
                    
                h_scores = [h["rating"]["raw_score"] for h in paper["human_reviews"] if h.get("rating") is not None]
                if h_scores:
                    records.append({
                        "Configuration": config,
                        "LLM_Score": llm_rev.get("Overall Recommendation"),
                        "Human_Mean": np.mean(h_scores)
                    })
                    
    if not records:
        return
        
    df = pd.DataFrame(records)
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 10), sharex=True, sharey=True)
    axes = axes.flatten()
    
    for idx, config in enumerate(configs):
        ax = axes[idx]
        subset = df[df["Configuration"] == config]
        if subset.empty:
            continue
            
        x = subset["LLM_Score"].values
        y = subset["Human_Mean"].values
        
        # Jitter x to see overlapping points
        x_jitter = x + np.random.normal(0, 0.15, size=len(x))
        
        ax.scatter(x_jitter, y, alpha=0.6, color=PALETTE[idx], edgecolors='none', s=40)
        
        # Identity line
        ax.plot([1, 10], [1, 10], 'k--', alpha=0.5, label="Identity Line")
        
        # Fit line
        if len(x) > 1:
            slope, intercept = np.polyfit(x, y, 1)
            ax.plot([1, 10], [slope*1 + intercept, slope*10 + intercept], color=PALETTE[idx], linewidth=2, label="Fit Line")
            
            # Compute R2
            correlation_matrix = np.corrcoef(x, y)
            r_squared = correlation_matrix[0, 1]**2
            ax.text(1.5, 9.0, f"$R^2 = {r_squared:.2f}$", fontsize=11, bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.3'))
            
        ax.set_title(config.capitalize() + " Reviewer")
        ax.set_xlim(1, 10)
        ax.set_ylim(1, 10)
        ax.set_aspect('equal')
        
        if idx >= 2:
            ax.set_xlabel("LLM Score (Overall)")
        if idx % 2 == 0:
            ax.set_ylabel("Mean Human Score")
            
    plt.suptitle("Overall Recommendation Calibration", y=0.98)
    plt.tight_layout()
    plt.savefig(RESULTS_FIGURES_DIR / 'fig1_calibration.png')
    plt.close()
    print("Generated Fig 1: fig1_calibration.png")

def plot_fig2_pearson_correlations(df_agreement):
    """Figure 2: Per-criterion Pearson correlations."""
    plt.figure(figsize=(10, 6))
    
    # Filter and format df
    df = df_agreement.copy()
    df["Configuration"] = df["Configuration"].str.capitalize()
    
    sns.barplot(
        data=df,
        x="Criterion",
        y="Pearson_R",
        hue="Configuration",
        palette="muted"
    )
    
    plt.ylabel("Pearson Correlation ($R$)")
    plt.xlabel("Review Criterion")
    plt.ylim(-0.2, 1.0)
    plt.title("Pearson Correlation against Mean Human Scores by Criterion")
    plt.xticks(rotation=15)
    plt.legend(title="LLM Reviewer")
    plt.tight_layout()
    plt.savefig(RESULTS_FIGURES_DIR / 'fig2_pearson_correlations.png')
    plt.close()
    print("Generated Fig 2: fig2_pearson_correlations.png")

def plot_fig3_bias_heatmap(df_bias):
    """Figure 3: Bias heatmap (Criterion x Configuration)."""
    # Pivot dataframe: Rows = Criterion, Columns = Configuration
    pivot_df = df_bias.pivot(index="Criterion", columns="Configuration", values="Mean_Bias")
    
    # Reorder columns and index
    cols = [c for c in ["generic", "specialized", "neutral", "meta"] if c in pivot_df.columns]
    pivot_df = pivot_df[cols]
    pivot_df.columns = [c.capitalize() for c in pivot_df.columns]
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        pivot_df,
        annot=True,
        fmt="+.2f",
        cmap="coolwarm",
        center=0.0,
        cbar_kws={'label': 'Mean Bias (LLM - Human Mean)'},
        linewidths=0.5
    )
    plt.title("Reviewer Score Bias Heatmap")
    plt.ylabel("Criterion")
    plt.xlabel("LLM Configuration")
    plt.tight_layout()
    plt.savefig(RESULTS_FIGURES_DIR / 'fig3_bias_heatmap.png')
    plt.close()
    print("Generated Fig 3: fig3_bias_heatmap.png")

def plot_fig4_disagreement_distribution():
    """Figure 4: Reviewer disagreement distribution (KDE of variances)."""
    dis_file = RESULTS_DIR / 'disagreement.csv'
    if not dis_file.exists():
        return
        
    df_dis = pd.read_csv(dis_file)
    
    plt.figure(figsize=(8, 5))
    
    # Plot KDE of Human rating variance
    sns.kdeplot(df_dis["Human_Variance"].dropna(), fill=True, label="Human-to-Human Variance", color="blue", alpha=0.3)
    # Plot KDE of LLM rating variance (A vs B)
    sns.kdeplot(df_dis["LLM_AB_Variance"].dropna(), fill=True, label="LLM (Generic vs Specialized) Variance", color="orange", alpha=0.3)
    
    plt.title("Distribution of Reviewer Disagreement (Variances)")
    plt.xlabel("Score Variance per Paper")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_FIGURES_DIR / 'fig4_disagreement_distribution.png')
    plt.close()
    print("Generated Fig 4: fig4_disagreement_distribution.png")

def plot_fig5_review_length():
    """Figure 5: Review length comparison (box plot)."""
    text_file = RESULTS_DIR / 'text_analysis.csv'
    if not text_file.exists():
        return
        
    df_text = pd.read_csv(text_file)
    
    # Capitalize Group names for display
    df_text["Group"] = df_text["Group"].str.capitalize()
    
    plt.figure(figsize=(9, 5))
    sns.boxplot(
        data=df_text,
        x="Group",
        y="Word_Count",
        palette="pastel"
    )
    plt.title("Comparison of Review Word Count Length")
    plt.xlabel("Reviewer Group")
    plt.ylabel("Word Count")
    plt.tight_layout()
    plt.savefig(RESULTS_FIGURES_DIR / 'fig5_review_length.png')
    plt.close()
    print("Generated Fig 5: fig5_review_length.png")

def plot_fig6_criterion_mae(df_agreement):
    """Figure 6: Criterion-wise MAE."""
    plt.figure(figsize=(10, 6))
    
    df = df_agreement.copy()
    df["Configuration"] = df["Configuration"].str.capitalize()
    
    sns.barplot(
        data=df,
        x="Criterion",
        y="MAE",
        hue="Configuration",
        palette="muted"
    )
    
    plt.ylabel("Mean Absolute Error (MAE)")
    plt.xlabel("Review Criterion")
    plt.title("Mean Absolute Error against Mean Human Scores by Criterion")
    plt.xticks(rotation=15)
    plt.legend(title="LLM Reviewer")
    plt.tight_layout()
    plt.savefig(RESULTS_FIGURES_DIR / 'fig6_criterion_mae.png')
    plt.close()
    print("Generated Fig 6: fig6_criterion_mae.png")

def plot_fig7_recommendation_confusion():
    """Figure 7: Confusion matrix for recommendation categories (Accept vs Reject) for Meta-Reviewer."""
    clf_file = RESULTS_DIR / 'decision_classification.csv'
    papers_path = RESULTS_DIR / '../data/processed/papers.json'
    
    if not clf_file.exists() or not papers_path.exists():
        return
        
    with open(papers_path, 'r', encoding='utf-8') as f:
        papers = json.load(f)
        
    y_true = []
    y_pred_meta = []
    y_pred_generic = []
    
    for paper in papers:
        decision_str = str(paper.get("decision", "")).lower()
        if "accept" in decision_str:
            true_decision = 1
        elif "reject" in decision_str:
            true_decision = 0
        else:
            continue
            
        # Parse Meta reviewer
        meta_rev = paper["llm_reviews"].get("meta", {})
        g_rev = paper["llm_reviews"].get("generic", {})
        
        meta_rating = meta_rev.get("Overall Recommendation")
        g_rating = g_rev.get("Overall Recommendation")
        
        if meta_rating is not None and g_rating is not None:
            y_true.append(true_decision)
            y_pred_meta.append(1 if meta_rating >= 6 else 0)
            y_pred_generic.append(1 if g_rating >= 6 else 0)
            
    if not y_true:
        return
        
    cm_meta = confusion_matrix(y_true, y_pred_meta)
    cm_generic = confusion_matrix(y_true, y_pred_generic)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Generic Plot
    sns.heatmap(cm_generic, annot=True, fmt="d", cmap="Blues", ax=axes[0], 
                xticklabels=["Reject", "Accept"], yticklabels=["Reject", "Accept"], cbar=False)
    axes[0].set_title("Generic Reviewer Classification")
    axes[0].set_ylabel("Human Final Decision")
    axes[0].set_xlabel("LLM Predicted Decision")
    
    # Meta Plot
    sns.heatmap(cm_meta, annot=True, fmt="d", cmap="Blues", ax=axes[1],
                xticklabels=["Reject", "Accept"], yticklabels=["Reject", "Accept"], cbar=False)
    axes[1].set_title("Meta-Reviewer Classification")
    axes[1].set_ylabel("Human Final Decision")
    axes[1].set_xlabel("LLM Predicted Decision")
    
    plt.suptitle("Decision Prediction Confusion Matrix (Accept/Reject)")
    plt.tight_layout()
    plt.savefig(RESULTS_FIGURES_DIR / 'fig7_recommendation_confusion.png')
    plt.close()
    print("Generated Fig 7: fig7_recommendation_confusion.png")

def main():
    try:
        df_agreement = load_data('agreement.csv')
        df_bias = load_data('bias.csv')
        
        plot_fig1_calibration()
        plot_fig2_pearson_correlations(df_agreement)
        plot_fig3_bias_heatmap(df_bias)
        plot_fig4_disagreement_distribution()
        plot_fig5_review_length()
        plot_fig6_criterion_mae(df_agreement)
        plot_fig7_recommendation_confusion()
        print("All figures plotted successfully.")
    except Exception as e:
        print(f"Error plotting figures: {e}")

if __name__ == '__main__':
    main()

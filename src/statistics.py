import numpy as np
import scipy.stats as stats

def check_normality(diff):
    """
    Performs Shapiro-Wilk test for normality on a set of differences.
    Returns (p_value, is_normal) where is_normal is True if p_value >= 0.05.
    """
    diff_arr = np.array(diff)
    if len(diff_arr) < 3:
        return 1.0, True  # Default to normal for tiny samples to prevent errors
    # If all values are identical, Shapiro-Wilk is not defined, return normal=True
    if np.all(diff_arr == diff_arr[0]):
        return 1.0, True
    
    stat, p = stats.shapiro(diff_arr)
    return p, (p >= 0.05)

def run_paired_test(x, y):
    """
    Performs a normality check on differences, then runs paired t-test or Wilcoxon signed-rank.
    Returns dict with test name, statistic, p-value, and effect size.
    """
    x_arr = np.array(x)
    y_arr = np.array(y)
    diff = x_arr - y_arr
    
    # If all differences are zero
    if np.all(diff == 0):
        return {
            "test_name": "No difference",
            "statistic": 0.0,
            "p_value": 1.0,
            "is_normal": True,
            "effect_size_name": "None",
            "effect_size": 0.0
        }
        
    p_norm, is_normal = check_normality(diff)
    
    if is_normal:
        test_name = "Paired t-test"
        res = stats.ttest_rel(x_arr, y_arr)
        stat, p_val = res.statistic, res.pvalue
        eff_size_name = "Cohen's d (paired)"
        eff_size = cohens_d_paired(x_arr, y_arr)
    else:
        test_name = "Wilcoxon signed-rank test"
        # If all differences are positive or negative, Wilcoxon might error or be simple
        try:
            res = stats.wilcoxon(x_arr, y_arr)
            stat, p_val = res.statistic, res.pvalue
        except Exception:
            # Fallback to sign test or paired t-test
            res = stats.ttest_rel(x_arr, y_arr)
            stat, p_val = res.statistic, res.pvalue
            test_name = "Wilcoxon (Fallback to t-test)"
            
        eff_size_name = "Cliff's Delta"
        eff_size = cliffs_delta(x_arr, y_arr)
        
    return {
        "test_name": test_name,
        "statistic": float(stat) if not np.isnan(stat) else 0.0,
        "p_value": float(p_val) if not np.isnan(p_val) else 1.0,
        "is_normal": is_normal,
        "effect_size_name": eff_size_name,
        "effect_size": float(eff_size) if not np.isnan(eff_size) else 0.0
    }

def cohens_d_paired(x, y):
    """
    Computes Cohen's d for paired samples: mean(diff) / std(diff).
    """
    diff = np.array(x) - np.array(y)
    std = np.std(diff, ddof=1)
    if std == 0:
        return 0.0
    return np.mean(diff) / std

def cliffs_delta(x, y):
    """
    Computes Cliff's delta between two distributions.
    """
    n_x = len(x)
    n_y = len(y)
    if n_x == 0 or n_y == 0:
        return 0.0
    
    greater = 0
    less = 0
    for i in x:
        for j in y:
            if i > j:
                greater += 1
            elif i < j:
                less += 1
                
    return (greater - less) / (n_x * n_y)

def bootstrap_ci_mean(data, num_resamples=1000, ci=0.95):
    """
    Computes bootstrap confidence interval for the mean of a 1D dataset.
    Returns (lower_bound, upper_bound).
    """
    arr = np.array(data)
    if len(arr) == 0:
        return 0.0, 0.0
    if np.all(arr == arr[0]):
        return float(arr[0]), float(arr[0])
        
    rng = np.random.default_rng(42)
    boot_means = []
    for _ in range(num_resamples):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot_means.append(np.mean(sample))
        
    alpha = 1.0 - ci
    lower = np.percentile(boot_means, (alpha / 2.0) * 100)
    upper = np.percentile(boot_means, (1.0 - alpha / 2.0) * 100)
    return float(lower), float(upper)

def bootstrap_ci_correlation(x, y, corr_type="pearson", num_resamples=1000, ci=0.95):
    """
    Computes bootstrap confidence interval for Pearson or Spearman correlation coefficient.
    Returns (correlation_coefficient, lower_bound, upper_bound).
    """
    x = np.array(x)
    y = np.array(y)
    n = len(x)
    
    # Calculate point estimate
    if corr_type == "pearson":
        point_estimate, _ = stats.pearsonr(x, y)
    else:
        point_estimate, _ = stats.spearmanr(x, y)
        
    if np.isnan(point_estimate):
        point_estimate = 0.0
        
    if n < 3:
        return point_estimate, point_estimate, point_estimate
        
    # Check if constant
    if np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0, 0.0, 0.0
        
    rng = np.random.default_rng(42)
    boot_corrs = []
    indices = np.arange(n)
    
    for _ in range(num_resamples):
        boot_idx = rng.choice(indices, size=n, replace=True)
        bx, by = x[boot_idx], y[boot_idx]
        
        # Avoid constant slices which throw warnings/NaNs
        if np.all(bx == bx[0]) or np.all(by == by[0]):
            continue
            
        if corr_type == "pearson":
            r, _ = stats.pearsonr(bx, by)
        else:
            r, _ = stats.spearmanr(bx, by)
            
        if not np.isnan(r):
            boot_corrs.append(r)
            
    if not boot_corrs:
        return point_estimate, point_estimate, point_estimate
        
    alpha = 1.0 - ci
    lower = np.percentile(boot_corrs, (alpha / 2.0) * 100)
    upper = np.percentile(boot_corrs, (1.0 - alpha / 2.0) * 100)
    return float(point_estimate), float(lower), float(upper)

import pandas as pd
import numpy as np
from scipy import stats

class BayesianReasoning:
    """
    A toolkit for the Analyst Agent to perform Bayesian Inference 
    on Product Metrics.
    """
    
    def analyze_experiment(self, df: pd.DataFrame, metric: str = 'days_to_submit'):
        """
        Takes raw logs, clusters by Company (B2B Requirement), 
        and runs a Bayesian analysis.
        """
        print(f"🕵️ Agent is analyzing '{metric}' using Bayesian Inference...")
        
        # 1. AGGREGATE (The B2B 'Cluster' Step)
        # Critical: We must aggregate to Company level first to avoid false positives
        df_company_level = df.groupby(['company_id', 'experiment_group'])[metric].mean().reset_index()
        
        # 2. SEPARATE GROUPS
        control = df_company_level[df_company_level['experiment_group'] == 'control'][metric].values
        treatment = df_company_level[df_company_level['experiment_group'] == 'treatment'][metric].values
        
        # 3. BAYESIAN SIMULATION (Monte Carlo)
        # We model the posterior distribution of the Mean for both groups.
        # Using Student-T distribution which approximates the posterior 
        # for a Normal likelihood with unknown variance (standard practice).
        
        n_samples = 100_000
        
        # Simulation for Control Group
        # loc = mean, scale = standard error
        control_posterior = stats.t.rvs(df=len(control)-1, 
                                      loc=np.mean(control), 
                                      scale=stats.sem(control), 
                                      size=n_samples)
                                      
        # Simulation for Treatment Group
        treatment_posterior = stats.t.rvs(df=len(treatment)-1, 
                                        loc=np.mean(treatment), 
                                        scale=stats.sem(treatment), 
                                        size=n_samples)
        
        # 4. CALCULATE METRICS
        # Since lower is better for 'days_to_submit', we check prob(Treatment < Control)
        # For revenue (higher is better), we'd check prob(Treatment > Control)
        
        if metric == 'days_to_submit':
            prob_better = np.mean(treatment_posterior < control_posterior)
            uplift_dist = (control_posterior - treatment_posterior) # Positive means we saved days
        else:
            prob_better = np.mean(treatment_posterior > control_posterior)
            uplift_dist = (treatment_posterior - control_posterior)
            
        expected_uplift = np.mean(uplift_dist)
        credible_interval = np.percentile(uplift_dist, [2.5, 97.5])
        
        # 5. RISK ASSESSMENT (Principal Level Thinking)
        # "Expected Loss": If we switch to Treatment, but it's actually worse, 
        # what is the average penalty?
        loss_dist = np.where(uplift_dist < 0, uplift_dist, 0)
        expected_loss = np.abs(np.mean(loss_dist))

        return {
            "decision_metric": "Probability to Beat Control",
            "value": round(prob_better * 100, 2),
            "lift_mean": round(expected_uplift, 2),
            "credible_interval_95": (round(credible_interval[0], 2), round(credible_interval[1], 2)),
            "risk_expected_loss": round(expected_loss, 4),
            "n_companies_analyzed": len(df_company_level)
        }

# --- Quick Test ---
if __name__ == "__main__":
    # Load the data we made in Module 1
    df_trans = pd.read_csv("transaction_logs.csv")
    df_meta = pd.read_csv("company_metadata.csv")
    
    # Merge (The Agent would do this step via pandas)
    full_df = df_trans.merge(df_meta, on='company_id')
    
    # Run Analysis
    tool = BayesianReasoning()
    result = tool.analyze_experiment(full_df)
    
    print("\n📢 ANALYSIS REPORT:")
    print(f"Probability Treatment is Better: {result['value']}%")
    print(f"Estimated Reduction in Days: {result['lift_mean']} days")
    print(f"95% Credible Interval: {result['credible_interval_95']}")
    print(f"Risk (Expected Loss): {result['risk_expected_loss']}")
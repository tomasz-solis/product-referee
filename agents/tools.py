import pandas as pd
import numpy as np
import logging
from scipy import stats
import config

logger = logging.getLogger(__name__)

class BayesianReasoning:
    def analyze_experiment(self, df: pd.DataFrame, metric: str = 'days_to_submit'):
        logger.info(f"analyzing {metric}")

        if df.empty:
            raise ValueError("empty dataframe")

        required_cols = {'company_id', 'experiment_group', metric}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"missing columns: {required_cols - set(df.columns)}")

        # aggregate to company level (B2B requirement)
        df_agg = df.groupby(['company_id', 'experiment_group'])[metric].mean().reset_index()

        ctrl = df_agg[df_agg['experiment_group'] == 'control'][metric].values
        trt = df_agg[df_agg['experiment_group'] == 'treatment'][metric].values

        if len(ctrl) < 2 or len(trt) < 2:
            raise ValueError("not enough samples: ctrl=%d, trt=%d" % (len(ctrl), len(trt)))

        n_samples = config.MONTE_CARLO_SAMPLES

        ctrl_post = stats.t.rvs(
            df=len(ctrl)-1,
            loc=np.mean(ctrl),
            scale=stats.sem(ctrl),
            size=n_samples
        )

        trt_post = stats.t.rvs(
            df=len(trt)-1,
            loc=np.mean(trt),
            scale=stats.sem(trt),
            size=n_samples
        )
        
        if metric == 'days_to_submit':
            prob = np.mean(trt_post < ctrl_post)
            lift = ctrl_post - trt_post
        else:
            prob = np.mean(trt_post > ctrl_post)
            lift = trt_post - ctrl_post

        mean_lift = np.mean(lift)
        ci = np.percentile(lift, [2.5, 97.5])

        # expected loss if we're wrong
        loss = np.where(lift < 0, lift, 0)
        exp_loss = np.abs(np.mean(loss))

        return {
            "decision_metric": "Probability to Beat Control",
            "value": round(prob * 100, 2),
            "lift_mean": round(mean_lift, 2),
            "credible_interval_95": (round(ci[0], 2), round(ci[1], 2)),
            "risk_expected_loss": round(exp_loss, 4),
            "n_companies_analyzed": len(df_agg)
        }

if __name__ == "__main__":
    import os
    if not os.path.exists("transaction_logs.csv"):
        print("run simulation first")
    else:
        df_trans = pd.read_csv("transaction_logs.csv")
        df_meta = pd.read_csv("company_metadata.csv")
        full_df = df_trans.merge(df_meta, on='company_id')

        tool = BayesianReasoning()
        result = tool.analyze_experiment(full_df)

        print("\nResults:")
        print(f"Prob better: {result['value']}%")
        print(f"Lift: {result['lift_mean']} days")
        print(f"95% CI: {result['credible_interval_95']}")
        print(f"Risk: {result['risk_expected_loss']}")
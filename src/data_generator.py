import pandas as pd
import numpy as np
import uuid
from datetime import datetime, timedelta
from typing import Tuple, Dict, Optional

# Constants for reproducibility and config
SEED = 42
np.random.seed(SEED)

class B2BSpendSimulator:
    """
    Simulates B2B spend management data with injectable causal effects.
    Designed to test Causal Inference agents.
    """
    
    def __init__(self, start_date: str = '2024-01-01', duration_days: int = 180):
        self.start_date = pd.to_datetime(start_date)
        self.end_date = self.start_date + timedelta(days=duration_days)
        self.duration_days = duration_days
        # The specific date we launch the feature
        self.launch_date = self.start_date + timedelta(days=90) 
        
    def _generate_companies(self, n_companies: int) -> pd.DataFrame:
        """
        Generates company metadata and assigns A/B test groups (Cluster Randomization).
        """
        ids = [str(uuid.uuid4())[:8] for _ in range(n_companies)]
        sizes = np.random.choice(['SMB', 'Enterprise'], size=n_companies, p=[0.6, 0.4])
        
        # Random assignment at COMPANY level (Critical for valid inference)
        groups = np.random.choice(['control', 'treatment'], size=n_companies, p=[0.5, 0.5])
        
        return pd.DataFrame({
            'company_id': ids,
            'company_size': sizes,
            'experiment_group': groups
        })

    def _generate_users(self, df_companies: pd.DataFrame) -> pd.DataFrame:
        """
        Expands companies into users. Enterprises get more users.
        """
        users = []
        for _, row in df_companies.iterrows():
            # Enterprises: 10-50 users, SMBs: 2-10 users
            n_users = np.random.randint(10, 50) if row['company_size'] == 'Enterprise' else np.random.randint(2, 10)
            
            for _ in range(n_users):
                users.append({
                    'user_id': str(uuid.uuid4())[:8],
                    'company_id': row['company_id'],
                    'company_size': row['company_size'],
                    'experiment_group': row['experiment_group'] # Inherits group
                })
        return pd.DataFrame(users)

    def generate_transactions(self, n_companies: int = 200, effect_size_days: float = -2.0) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Main execution method. 
        Returns: (transactions_df, companies_metadata_df)
        """
        print(f"🏗️  Spinning up B2B Simulation: {n_companies} companies...")
        
        df_companies = self._generate_companies(n_companies)
        df_users = self._generate_users(df_companies)
        
        # --- Vectorized Transaction Generation ---
        # Instead of looping days (slow), we simulate volume per user and explode
        
        # 1. Determine transaction volume per user
        # Enterprise users transact more frequently
        df_users['avg_daily_tx'] = np.where(df_users['company_size'] == 'Enterprise', 0.2, 0.1)
        
        # 2. Generate transaction skeleton
        records = []
        # This part is still a loop but highly optimized per user-block
        # In a real Spark job we'd do this differently, but for <1M rows this is fine
        for _, user in df_users.iterrows():
            # Poisson distribution for number of transactions over the period
            n_tx = np.random.poisson(user['avg_daily_tx'] * self.duration_days)
            if n_tx == 0: continue
            
            # Random dates within the range
            random_days = np.random.randint(0, self.duration_days, n_tx)
            dates = [self.start_date + timedelta(days=int(d)) for d in random_days]
            
            records.extend([{
                'user_id': user['user_id'],
                'company_id': user['company_id'],
                'company_size': user['company_size'],
                'experiment_group': user['experiment_group'],
                'transaction_date': d,
                'amount': round(np.random.lognormal(3, 1), 2) # Lognormal is better for money
            } for d in dates])
            
        df_trans = pd.DataFrame(records).sort_values('transaction_date')
        
        # --- Apply Business Logic & Causal Effects (Vectorized) ---
        
        # 1. Base Logic: Size impacts speed
        # Enterprise = slower bureaucracy (mean 7 days), SMB = agile (mean 3 days)
        base_lag = np.where(df_trans['company_size'] == 'Enterprise', 7.0, 3.0)
        
        # 2. Seasonality: Fridays are lazy (slower submission)
        # 0=Mon, 4=Fri
        is_friday = df_trans['transaction_date'].dt.dayofweek == 4 
        seasonality = np.where(is_friday, 1.5, 0.0)
        
        # 3. The Intervention (Treatment Effect)
        # Logic: Only apply if Group=Treatment AND Date >= Launch Date
        is_treated = df_trans['experiment_group'] == 'treatment'
        is_post_launch = df_trans['transaction_date'] >= self.launch_date
        
        # The "Lift"
        lift = np.where(is_treated & is_post_launch, effect_size_days, 0.0)
        
        # 4. Final Calculation with Noise
        # Using pure numpy arrays for speed
        noise = np.random.normal(0, 2.0, size=len(df_trans))
        final_lag = base_lag + seasonality + lift + noise
        
        # Clip to 0 (can't submit before spending)
        df_trans['days_to_submit'] = np.maximum(0, final_lag).round(1)
        
        # Cleanup
        output_cols = ['transaction_date', 'user_id', 'company_id', 'amount', 'days_to_submit']
        
        print(f"✅ Simulation Complete. Generated {len(df_trans)} transactions.")
        print(f"📉 Ground Truth Effect: {effect_size_days} days reduction in submission time.")
        
        return df_trans[output_cols], df_companies

# Usage
if __name__ == "__main__":
    sim = B2BSpendSimulator()
    df_logs, df_meta = sim.generate_transactions()
    
    # Save to "Raw Data" folder for the agent to consume
    df_logs.to_csv("transaction_logs.csv", index=False)
    df_meta.to_csv("company_metadata.csv", index=False)
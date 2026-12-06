# generate_mzansi_data.py
import pandas as pd
import numpy as np

def generate_mzansi_data(n_samples=5000, random_state=42):
    np.random.seed(random_state)
    
    provinces = ['Gauteng', 'Western Cape', 'KwaZulu-Natal', 'Eastern Cape', 'Free State']
    area_types = ['Urban', 'Township', 'Rural', 'Suburban']
    area_probs = [0.35, 0.35, 0.15, 0.15]
    
    areas = np.random.choice(area_types, size=n_samples, p=area_probs)
    
    income = np.random.lognormal(mean=10.2, sigma=0.9, size=n_samples)
    income = np.clip(income, 2500, 150000)
    
    age = np.random.normal(34, 11, n_samples).astype(int)
    age = np.clip(age, 18, 70)
    
    stokvel = np.zeros(n_samples)
    stokvel[areas == 'Township'] = np.random.exponential(600, sum(areas == 'Township'))
    stokvel[areas == 'Rural'] = np.random.exponential(450, sum(areas == 'Rural'))
    stokvel[areas == 'Urban'] = np.random.exponential(250, sum(areas == 'Urban'))
    stokvel[areas == 'Suburban'] = np.random.exponential(150, sum(areas == 'Suburban'))
    
    mobile_txns = np.random.poisson(lam=12, size=n_samples)
    
    # Inject anomalies (extreme mobile money usage)
    anomaly_idx = np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    mobile_txns[anomaly_idx] = np.random.randint(150, 400, size=len(anomaly_idx))
    
    credit_proxy = (income / 1200) + (age * 8) - (mobile_txns * 2) + np.random.normal(0, 30, n_samples)
    
    df = pd.DataFrame({
        'customer_id': [f"MZ-{i:05d}" for i in range(n_samples)],
        'province': np.random.choice(provinces, n_samples),
        'area_type': areas,
        'age': age,
        'income_zar': np.round(income, 2),
        'stokvel_contribution_zar': np.round(stokvel, 2),
        'mobile_money_txns': mobile_txns,
        'avg_txn_value_zar': np.round(np.random.lognormal(4.5, 1.2, n_samples), 2),
        'credit_proxy_score': np.round(credit_proxy, 2),
        'account_balance_zar': np.round(income * np.random.uniform(0.1, 3.0, n_samples), 2),
        'product_holdings': np.random.poisson(2.5, n_samples)
    })
    
    # Inject missing values
    mask = np.random.rand(n_samples) < 0.02
    df.loc[mask, 'credit_proxy_score'] = np.nan
    
    df.to_csv('mzansi_customers.csv', index=False)
    print("Successfully generated mzansi_customers.csv with 5,000 South African customer profiles.")

if __name__ == "__main__":
    generate_mzansi_data()
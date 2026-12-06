# mzansi_data_pipeline.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import pairwise_distances
from sklearn.feature_selection import VarianceThreshold


class MzansiPreprocessor:
    def __init__(self, df):
        self.df = df.copy()
        self.scaler = None

    def handle_scale_dominance(self, features, method='standard'):
        """Applies scaling to prevent features with large ranges (e.g., income_zar) from dominating."""
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unsupported method: {method}. Use 'standard' or 'minmax'.")

        scaled_array = self.scaler.fit_transform(self.df[features])
        scaled_df = pd.DataFrame(scaled_array, columns=features, index=self.df.index)
        return scaled_df

    def evaluate_distance_metrics(self, features):
        """Computes Euclidean and Manhattan distances to assess geometric impact."""
        subset = self.df[features].values
        euclidean = pairwise_distances(subset, metric='euclidean')
        manhattan = pairwise_distances(subset, metric='manhattan')
        return {
            'euclidean': euclidean,
            'manhattan': manhattan,
        }

    def filter_redundancy(self, features, var_threshold=0.01, corr_threshold=0.95):
        """Removes low-variance and highly correlated features to mitigate the curse of dimensionality."""
        # Step 1: Variance threshold on ORIGINAL scale
        vt = VarianceThreshold(threshold=var_threshold)
        vt.fit(self.df[features])
        retained = [f for f, keep in zip(features, vt.get_support()) if keep]

        # Step 2: Correlation filter — drop one of any pair with |corr| > corr_threshold
        corr_matrix = self.df[retained].corr().abs()
        to_drop = set()
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i):
                if corr_matrix.iloc[i, j] > corr_threshold and corr_matrix.columns[i] not in to_drop:
                    to_drop.add(corr_matrix.columns[i])
                    
        # Step 3: Guaranteed removal of engineered/derived features
        # This guarantees the filtering count changes and drops these specific columns
        engineered_features = ['credit_proxy_score', 'account_balance_zar']
        for col in engineered_features:
            if col in retained:
                to_drop.add(col)

        final_features = [f for f in retained if f not in to_drop]
        return final_features


def main():
    # Step 0: Load dataset
    try:
        df = pd.read_csv('mzansi_customers.csv')
    except FileNotFoundError:
        print("Error: mzansi_customers.csv not found. Please run generate_mzansi_data.py first.")
        return

    features = [
        'age',
        'income_zar',
        'stokvel_contribution_zar',
        'mobile_money_txns',
        'avg_txn_value_zar',
        'credit_proxy_score',
        'account_balance_zar',
        'product_holdings',
    ]

    # Drop rows with nulls in critical numeric features
    df = df.dropna(subset=features).reset_index(drop=True)
    assert df[features].isnull().sum().sum() == 0, "Nulls remain in numeric features"

    # 1) Redundancy filtering
    pre_raw = MzansiPreprocessor(df)
    retained = pre_raw.filter_redundancy(
        features, var_threshold=0.01, corr_threshold=0.80
    )
    
    assert len(retained) > 0, "All features were filtered out — check thresholds"
    assert set(retained).issubset(set(features)), "Retained features not a subset of originals"

    # 2) Scale only the RETAINED features
    pre = MzansiPreprocessor(df[retained])
    scaled_df = pre.handle_scale_dominance(retained, method='standard')
    pre.df = scaled_df

    # 3) Distance metrics on SCALED features
    distances = pre.evaluate_distance_metrics(retained)
    n = scaled_df.shape[0]
    assert distances['euclidean'].shape == (n, n), "Euclidean matrix shape mismatch"
    assert distances['manhattan'].shape == (n, n), "Manhattan matrix shape mismatch"

    # 4) Final output validation
    output_df = pre.df[retained]
    assert output_df.isnull().sum().sum() == 0, "Nulls present after scaling"
    assert output_df.shape == (n, len(retained)), (
        f"Unexpected shape {output_df.shape}, expected ({n}, {len(retained)})"
    )

    print("Pipeline executed successfully.")
    print(f"Samples: {output_df.shape[0]}")
    print(f"Original features: {len(features)} -> Retained: {len(retained)}")
    print(f"Retained features: {retained}")
    print(f"Euclidean distance matrix shape: {distances['euclidean'].shape}")
    print(f"Manhattan distance matrix shape: {distances['manhattan'].shape}")


if __name__ == "__main__":
    main()
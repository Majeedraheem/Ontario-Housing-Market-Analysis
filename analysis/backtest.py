"""Evaluate one-month-ahead Ontario housing benchmark estimates."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parents[1] / "streamlit/Resources/all_values_superset.csv"
HOLDOUT_MONTHS = 36
REDUNDANT_CPI = [
    "All-items 8",
    "All-items excluding food",
    "All-items excluding food and energy",
]


def main():
    monthly = pd.read_csv(DATA, index_col="date")
    monthly.index = pd.PeriodIndex(monthly.index, freq="M")
    monthly = monthly.sort_index()
    expected_months = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
    if not monthly.index.equals(expected_months) or not np.isfinite(monthly).all().all():
        raise ValueError("Expected a complete, finite monthly panel.")

    benchmarks = monthly.filter(like="Benchmark")
    indicators = monthly.drop(columns=[*benchmarks.columns, *REDUNDANT_CPI])
    # Use a two-month lag to allow for publication delays in economic indicators.
    # This dataset contains historical values without release dates or vintages.
    features = indicators.shift(2).iloc[2:]
    actual = benchmarks.loc[features.index]
    persistence = benchmarks.shift(1).loc[features.index]

    x_train, x_test = features.iloc[:-HOLDOUT_MONTHS], features.iloc[-HOLDOUT_MONTHS:]
    y_train, y_test = actual.loc[x_train.index], actual.loc[x_test.index]
    feature_scaler = StandardScaler().fit(x_train)
    target_scaler = StandardScaler().fit(y_train)
    model = MLPRegressor(
        hidden_layer_sizes=(128, 512, 1024),
        activation="relu",
        solver="adam",
        batch_size=10,
        max_iter=100,
        tol=0.0,
        n_iter_no_change=100,
        random_state=42,
    )
    # Exactly 100 epochs, matching the original Streamlit model's training budget.
    x_scaled = feature_scaler.transform(x_train)
    y_scaled = target_scaler.transform(y_train)
    for _ in range(100):
        model.partial_fit(x_scaled, y_scaled)

    neural = pd.DataFrame(
        target_scaler.inverse_transform(model.predict(feature_scaler.transform(x_test))),
        index=y_test.index,
        columns=y_test.columns,
    )
    baseline = persistence.loc[y_test.index]
    print(f"Train: {x_train.index.min()} to {x_train.index.max()} ({len(x_train)} months)")
    print(f"Test:  {x_test.index.min()} to {x_test.index.max()} ({len(x_test)} months)")
    print(f"Benchmark series: {y_test.shape[1]}")
    print(f"{'Model':<22} {'MAE (CAD)':>12} {'RMSE (CAD)':>12}")
    for name, prediction in [("Neural network", neural), ("Last known benchmark", baseline)]:
        error = (prediction - y_test).to_numpy()
        print(f"{name:<22} {np.abs(error).mean():>12,.2f} {np.sqrt(np.square(error).mean()):>12,.2f}")

    neural_mae = (neural - y_test).abs().mean()
    baseline_mae = (baseline - y_test).abs().mean()
    print(f"Series where neural network had lower MAE: {(neural_mae < baseline_mae).sum()}")


if __name__ == "__main__":
    main()

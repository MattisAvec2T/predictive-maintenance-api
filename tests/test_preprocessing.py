import pandas as pd

from src.preprocessing import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET,
    build_preprocessor, clean_raw, clip_to_bounds, compute_iqr_bounds, split_features_target,
)


def _sample_df():
    return pd.DataFrame([
        {
            "timestamp": "2024-01-01", "machine_id": "M1", "machine_type": "pump",
            "vibration_rms": 0.4, "temperature_motor": 70.0, "current_phase_avg": 10.0,
            "pressure_level": 3.1, "rpm": 1500.0, "operating_mode": "normal",
            "hours_since_maintenance": 100.0, "ambient_temp": 21.0,
            "rul_hours": 300.0, "failure_within_24h": 0,
            "failure_type": "none", "estimated_repair_cost": 0.0,
        },
        {
            "timestamp": "2024-01-02", "machine_id": "M2", "machine_type": "compressor",
            "vibration_rms": 0.9, "temperature_motor": 95.0, "current_phase_avg": 14.0,
            "pressure_level": 4.5, "rpm": 1800.0, "operating_mode": "degraded",
            "hours_since_maintenance": 900.0, "ambient_temp": 28.0,
            "rul_hours": 5.0, "failure_within_24h": 1,
            "failure_type": "mechanical", "estimated_repair_cost": 500.0,
        },
    ])


def test_clean_raw_drops_identifiers():
    df = clean_raw(_sample_df())
    assert "timestamp" not in df.columns
    assert "machine_id" not in df.columns


def test_split_features_target_excludes_leaky_columns():
    df = clean_raw(_sample_df())
    X, y = split_features_target(df)
    assert set(X.columns) == set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    assert "rul_hours" not in X.columns
    assert "estimated_repair_cost" not in X.columns
    assert "failure_type" not in X.columns
    assert y.name == TARGET


def test_preprocessor_shape():
    df = clean_raw(_sample_df())
    X, _ = split_features_target(df)
    pre = build_preprocessor()
    pre.fit(X)
    out = pre.transform(X)
    assert out.shape == (2, len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))


def test_iqr_bounds_computed_on_train_only_and_clip_test():
    train_df = pd.DataFrame({"vibration_rms": [0.1, 0.2, 0.2, 0.3, 0.2, 0.1, 0.2, 0.3]})
    bounds = compute_iqr_bounds(train_df, ["vibration_rms"])

    test_df = pd.DataFrame({"vibration_rms": [10.0, -10.0, 0.2]})
    clipped = clip_to_bounds(test_df, bounds)

    low, high = bounds["vibration_rms"]
    assert clipped["vibration_rms"].max() <= high
    assert clipped["vibration_rms"].min() >= low
    assert clipped.loc[2, "vibration_rms"] == 0.2  # valeur dans les bornes : inchangée

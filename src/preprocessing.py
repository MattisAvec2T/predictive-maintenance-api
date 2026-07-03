import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer

ID_COLUMNS = ["timestamp", "machine_id"]
LEAKY_COLUMNS = ["rul_hours", "estimated_repair_cost", "failure_type"]

NUMERIC_FEATURES = [
    "vibration_rms",
    "temperature_motor",
    "current_phase_avg",
    "pressure_level",
    "rpm",
    "hours_since_maintenance",
    "ambient_temp",
]
CATEGORICAL_FEATURES = ["operating_mode", "machine_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "failure_within_24h"


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les identifiants ; ne touche pas aux valeurs manquantes
    (gérées par l'imputer du pipeline, appris uniquement sur le train set)."""
    return df.drop(columns=[c for c in ID_COLUMNS if c in df.columns])


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """rul_hours / estimated_repair_cost / failure_type sont exclues de X :
    ce sont d'autres variables cibles du dataset, les inclure fuiterait
    directement l'information de panne dans les features."""
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    return X, y


def compute_iqr_bounds(train_df: pd.DataFrame, columns: list[str], factor: float = 1.5) -> dict:
    """Bornes IQR calculées uniquement sur le train set (évite la fuite via le test set)."""
    bounds = {}
    for col in columns:
        q1, q3 = train_df[col].quantile(0.25), train_df[col].quantile(0.75)
        iqr = q3 - q1
        bounds[col] = (q1 - factor * iqr, q3 + factor * iqr)
    return bounds


def clip_to_bounds(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    """Écrête (ne supprime pas) les valeurs hors bornes : préserve les lignes/labels
    du test set tout en neutralisant l'effet des outliers extrêmes."""
    df = df.copy()
    for col, (low, high) in bounds.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=low, upper=high)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

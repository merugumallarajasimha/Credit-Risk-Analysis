import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

RAW_PATH = os.path.join("raw dataset", "credit_risk.csv")
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

TARGET = "default"

NUMERIC_FEATURES = [
    "age", "income", "loan_amount", "credit_score", "employment_length",
    "debt_to_income", "num_credit_lines", "loan_term", "interest_rate",
    "delinq_2yrs", "revol_util", "total_acc", "open_acc", "pub_rec",
    "revol_bal", "total_rec_prncp", "last_pymnt_amnt"
]

CATEGORICAL_FEATURES = [
    "loan_purpose", "home_ownership", "verification_status"
]

BINARY_FEATURES = ["annual_inc_joint"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES


def load_data():
    df = pd.read_csv(RAW_PATH)
    df = df[FEATURES + [TARGET]]
    df = df.dropna()
    return df


def preprocess(df):
    X = df[FEATURES]
    y = df[TARGET]

    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = Pipeline(steps=[("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)

    joblib.dump(preprocessor, os.path.join(DATA_DIR, "preprocessor.pkl"))

    np.save(os.path.join(DATA_DIR, "X_train.npy"), X_train_proc)
    np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train.values)
    np.save(os.path.join(DATA_DIR, "X_val.npy"), X_val_proc)
    np.save(os.path.join(DATA_DIR, "y_val.npy"), y_val.values)
    np.save(os.path.join(DATA_DIR, "X_test.npy"), X_test_proc)
    np.save(os.path.join(DATA_DIR, "y_test.npy"), y_test.values)

    with open(os.path.join(DATA_DIR, "input_dim.txt"), "w") as f:
        f.write(str(X_train_proc.shape[1]))

    input_dim = X_train_proc.shape[1]
    print(f"Preprocessing complete. Input dim: {input_dim}")
    print(f"Train: {X_train_proc.shape}, Val: {X_val_proc.shape}, Test: {X_test_proc.shape}")
    return input_dim


if __name__ == "__main__":
    df = load_data()
    preprocess(df)

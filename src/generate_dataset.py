import numpy as np
import pandas as pd

np.random.seed(42)

n_samples = 50000

data = {
    "age": np.random.randint(18, 70, n_samples),
    "income": np.random.randint(20000, 150000, n_samples),
    "loan_amount": np.random.randint(1000, 50000, n_samples),
    "credit_score": np.random.randint(300, 850, n_samples),
    "employment_length": np.random.randint(0, 40, n_samples),
    "debt_to_income": np.round(np.random.uniform(0, 1, n_samples), 2),
    "num_credit_lines": np.random.randint(0, 20, n_samples),
    "loan_purpose": np.random.choice(["debt_consolidation", "home_improvement", "business", "education", "medical", "other"], n_samples),
    "home_ownership": np.random.choice(["rent", "own", "mortgage"], n_samples),
    "loan_term": np.random.choice([36, 60], n_samples),
    "interest_rate": np.round(np.random.uniform(5, 25, n_samples), 2),
    "delinq_2yrs": np.random.randint(0, 5, n_samples),
    "revol_util": np.round(np.random.uniform(0, 100, n_samples), 2),
    "total_acc": np.random.randint(1, 50, n_samples),
    "annual_inc_joint": np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    "verification_status": np.random.choice(["verified", "not_verified"], n_samples),
    "open_acc": np.random.randint(1, 20, n_samples),
    "pub_rec": np.random.randint(0, 3, n_samples),
    "revol_bal": np.random.randint(0, 50000, n_samples),
    "total_rec_prncp": np.random.randint(0, 50000, n_samples),
    "last_pymnt_amnt": np.random.randint(0, 5000, n_samples),
}

df = pd.DataFrame(data)

prob = (
    0.3 * (df["credit_score"] < 500).astype(int)
    + 0.2 * (df["debt_to_income"] > 0.6).astype(int)
    + 0.15 * (df["delinq_2yrs"] > 0).astype(int)
    + 0.1 * (df["loan_amount"] > 30000).astype(int)
    + 0.05 * (df["interest_rate"] > 15).astype(int)
)

prob = prob / prob.max()
df["default"] = np.random.binomial(1, prob)

df.to_csv("raw dataset/credit_risk.csv", index=False)
print("Dataset saved to raw dataset/credit_risk.csv")
print(df["default"].value_counts())

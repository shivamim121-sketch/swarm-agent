from faker import Faker
import pandas as pd
import numpy as np
import os

fake = Faker()
Faker.seed(42)
np.random.seed(42)

def generate_churn_dataset(n_customers=1000):
    print("Generating churn dataset with %d customers..." % n_customers)
    data = []
    for i in range(n_customers):
        tenure = np.random.randint(1, 72)
        monthly_charges = np.random.normal(70, 30)
        monthly_charges = max(20, monthly_charges)
        total_charges = tenure * monthly_charges * (1 + np.random.normal(0, 0.1))
        num_support_calls = np.random.poisson(2)
        num_purchases = np.random.poisson(5)
        satisfaction = np.random.randint(1, 6)
        churn_prob = 0.1
        churn_prob += (5 - satisfaction) * 0.08
        churn_prob += np.clip(num_support_calls - 2, 0, 5) * 0.05
        churn_prob += np.clip(12 - tenure, 0, 12) * 0.01
        churn_prob = np.clip(churn_prob, 0.05, 0.95)
        churn = 1 if np.random.random() < churn_prob else 0
        data.append({
            "customer_id": "CUST_%04d" % i,
            "tenure_months": tenure,
            "monthly_charges": round(monthly_charges, 2),
            "total_charges": round(total_charges, 2),
            "num_support_calls": num_support_calls,
            "num_purchases": num_purchases,
            "satisfaction_score": satisfaction,
            "contract_type": np.random.choice(["Month-to-month", "One year", "Two year"], p=[0.5, 0.3, 0.2]),
            "payment_method": np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], p=[0.35, 0.2, 0.25, 0.2]),
            "internet_service": np.random.choice(["DSL", "Fiber optic", "No"], p=[0.4, 0.4, 0.2]),
            "churn": churn
        })
    return pd.DataFrame(data)

if __name__ == "__main__":
    os.makedirs("data/synthetic", exist_ok=True)
    df = generate_churn_dataset(n_customers=1000)
    df.to_csv("data/synthetic/churn_dataset.csv", index=False)
    print("Saved churn_dataset.csv (%d rows)" % len(df))
    print("Run: python run.py --dataset data/synthetic/churn_dataset.csv --verbose")

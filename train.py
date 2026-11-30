import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Exchange rate to convert dataset USD charges into Indian Rupees (INR)
USD_TO_INR = 85.0

# 1. Load the dataset
print("1. Downloading medical insurance dataset...")
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv(url)

# Convert target charges from USD ($) to INR (₹)
df["charges"] = df["charges"] * USD_TO_INR

print(f"   Loaded {df.shape[0]} patient records successfully.")
print(
    f"   Average Non-Smoker Cost: ₹{df[df['smoker'] == 'no']['charges'].mean():,.2f}"
)
print(
    f"   Average Smoker Cost:     ₹{df[df['smoker'] == 'yes']['charges'].mean():,.2f}\n"
)

# 2. Separate input features (X) and target output (y)
X = df.drop("charges", axis=1)
y = df["charges"]

# 3. Define preprocessing for text and numeric columns
categorical_cols = ["sex", "smoker", "region"]
numerical_cols = ["age", "bmi", "children"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(drop="first", handle_unknown="ignore"),
            categorical_cols,
        ),
        ("num", "passthrough", numerical_cols),
    ]
)

# 4. Split data: 80% for training, 20% held back for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Build and train two models to compare performance
print("2. Training models...")

# Baseline: Linear Regression
lr_pipeline = Pipeline(
    steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())]
)
lr_pipeline.fit(X_train, y_train)

# Main Model: Random Forest Regressor
rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=150, max_depth=6, min_samples_leaf=3, random_state=42
            ),
        ),
    ]
)
rf_pipeline.fit(X_train, y_train)


# 6. Evaluate both models on unseen test data
def evaluate(name, model):
  preds = model.predict(X_test)
  mae = mean_absolute_error(y_test, preds)
  rmse = np.sqrt(mean_squared_error(y_test, preds))
  r2 = r2_score(y_test, preds)
  print(f"--- {name} ---")
  print(f"   Mean Absolute Error (MAE):  ₹{mae:,.2f}")
  print(f"   Root Mean Sq. Error (RMSE): ₹{rmse:,.2f}")
  print(f"   Accuracy Score (R²):        {r2 * 100:.2f}%\n")


print("\n3. Evaluation Results on Test Data:")
evaluate("Linear Regression (Baseline)", lr_pipeline)
evaluate("Random Forest Regressor (Final Model)", rf_pipeline)

# 7. Save the winning Random Forest pipeline to disk
joblib.dump(rf_pipeline, "insurance_pipeline.pkl")
print("4. Saved trained pipeline to 'insurance_pipeline.pkl'!")
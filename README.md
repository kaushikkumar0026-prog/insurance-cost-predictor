# 🩺 Medical Insurance Cost Estimator (₹ INR)

An end-to-end Machine Learning web application that estimates annual and monthly medical insurance costs based on age, BMI, smoking habits, dependents, and region.

## 📌 Highlights
- **Leak-Free ML Pipeline:** Uses Scikit-Learn's `ColumnTransformer` and `OneHotEncoder` bundled with a `RandomForestRegressor` (`~87% R²` accuracy, outperforming the `~78%` Linear Regression baseline).
- **Interactive Streamlit Dashboard:** Includes a sidebar BMI calculator, annual (`₹/yr`) and monthly (`₹/mo`) cost projections, risk-tier classification, and a visual comparison against dataset averages.

## 🛠️ Tech Stack
- **Language:** Python
- **Machine Learning:** Scikit-Learn, Pandas, NumPy, Joblib
- **Web App & Deployment:** Streamlit, Streamlit Community Cloud

## 🚀 Run Locally
```bash
git clone [https://github.com/kaushikkumar0026-prog/insurance-cost-predictor.git](https://github.com/kaushikkumar0026-prog/insurance-cost-predictor.git)
cd insurance-cost-predictor
pip install -r requirements.txt
streamlit run app.py
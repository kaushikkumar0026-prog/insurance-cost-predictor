import joblib
import pandas as pd
import streamlit as st

# Page setup
st.set_page_config(
    page_title="Medical Insurance Cost Estimator (INR)",
    page_icon="🩺",
    layout="wide",
)


# Load the trained pipeline once and cache it in memory
@st.cache_resource
def load_model():
  return joblib.load("insurance_pipeline.pkl")


model = load_model()

# --- SIDEBAR: Helper Tools & Model Info ---
with st.sidebar:
  st.header("🧮 Quick BMI Calculator")
  st.caption("Don't know your BMI? Calculate it here first:")
  height_cm = st.number_input(
      "Height (cm)", min_value=100.0, max_value=230.0, value=170.0, step=1.0
  )
  weight_kg = st.number_input(
      "Weight (kg)", min_value=30.0, max_value=200.0, value=68.0, step=0.5
  )
  calculated_bmi = weight_kg / ((height_cm / 100) ** 2)
  st.info(f"Your calculated BMI is **{calculated_bmi:.1f}**")

  st.divider()
  st.header("ℹ️ About This Model")
  st.write(
      "This app uses a **Random Forest Regressor** trained on 1,338 medical"
      " insurance records to estimate annual healthcare expenses."
  )
  st.markdown("""
    - **Model Accuracy ($R^2$):** ~87%
    - **Typical Error Margin:** ± ₹2,15,000
    - **Currency Note:** Benchmark USD figures are converted to INR at **1 USD = ₹85**.
    """)

# --- MAIN PAGE HEADER ---
st.title("🩺 Medical Insurance Cost Estimator (₹ INR)")
st.write(
    "Fill in the beneficiary profile below to generate a detailed annual and"
    " monthly medical insurance cost projection."
)

# --- INPUT FORM ---
with st.form("insurance_form"):
  col1, col2, col3 = st.columns(3)

  with col1:
    st.subheader("1. Personal Details")
    age = st.slider("Age (Years)", min_value=18, max_value=65, value=28)
    sex = st.selectbox("Biological Sex", options=["male", "female"])
    children = st.selectbox(
        "Dependent Children", options=[0, 1, 2, 3, 4, 5]
    )

  with col2:
    st.subheader("2. Health & Biometrics")
    bmi = st.number_input(
        "BMI (Body Mass Index)",
        min_value=15.0,
        max_value=55.0,
        value=round(calculated_bmi, 1),
        step=0.1,
    )
    if bmi < 18.5:
      st.caption("Category: **Underweight** (< 18.5)")
    elif bmi < 25.0:
      st.caption("Category: **Normal Weight** (18.5 – 24.9)")
    elif bmi < 30.0:
      st.caption("Category: **Overweight** (25.0 – 29.9)")
    else:
      st.caption("Category: **Obese** (30.0+)")

  with col3:
    st.subheader("3. Lifestyle & Region")
    smoker = st.radio(
        "Tobacco / Cigarette Smoker?", options=["no", "yes"], horizontal=True
    )
    region = st.selectbox(
        "Dataset Region Baseline",
        options=["southwest", "southeast", "northwest", "northeast"],
        help="Geographic pricing tiers from the training dataset.",
    )

  submitted = st.form_submit_button(
      "Generate Detailed Cost Estimate",
      type="primary",
      use_container_width=True,
  )

# --- PREDICTION & ELABORATE REPORT ---
if submitted:
  # Package inputs into a single-row DataFrame matching training columns
  input_data = pd.DataFrame({
      "age": [age],
      "sex": [sex],
      "bmi": [bmi],
      "children": [children],
      "smoker": [smoker],
      "region": [region],
  })

  # Run prediction
  annual_cost = model.predict(input_data)[0]
  monthly_cost = annual_cost / 12

  st.divider()
  st.subheader("📊 Estimated Insurance Cost Breakdown")

  # Top KPI Metrics
  m1, m2, m3 = st.columns(3)
  m1.metric("Estimated Annual Cost", f"₹{annual_cost:,.2f} / yr")
  m2.metric("Estimated Monthly Equivalent", f"₹{monthly_cost:,.2f} / mo")
  m3.metric(
      "Risk Classification",
      "High Risk"
      if smoker == "yes"
      else ("Moderate" if bmi >= 30 else "Standard"),
  )

  st.write("")

  # Two-column layout for Visual Comparison & Detailed Explanation
  left_col, right_col = st.columns([1.2, 1])

  with left_col:
    st.markdown("#### 🔍 Factor-by-Factor Analysis")

    # 1. Smoking impact
    if smoker == "yes":
      st.error(
          "**Smoking Impact (Major Cost Driver):** Active smoking is the"
          " strongest predictor in the model and increases projected premiums"
          " by roughly 3x to 4x compared to a non-smoker."
      )
    else:
      st.success(
          "**Smoking Impact (Favorable):** Non-smoker status keeps your base"
          " premium in the lowest actuarial tier."
      )

    # 2. BMI impact
    if bmi >= 30.0 and smoker == "yes":
      st.warning(
          f"**BMI & Compound Risk ({bmi:.1f}):** A BMI of 30+ combined with"
          " smoking creates a compounding health risk spike in the Random"
          " Forest decision trees."
      )
    elif bmi >= 30.0:
      st.info(
          f"**BMI Impact ({bmi:.1f} – Obese Tier):** Elevated BMI adds"
          " moderate upward pressure to expected medical bills, though far less"
          " than smoking."
      )
    else:
      st.info(
          f"**BMI Impact ({bmi:.1f}):** Your BMI is outside the high-risk"
          " obesity threshold, keeping biometric surcharges minimal."
      )

    # 3. Age & Dependents
    st.write(
        f"- **Age Factor ({age} yrs):** Healthcare costs rise steadily with"
        " age due to preventative care and long-term risk."
    )
    st.write(
        f"- **Family Coverage ({children} dependent(s)):** Adding dependents"
        " incrementally increases expected annual household medical expenses."
    )

  with right_col:
    st.markdown("#### 📈 Comparison vs. Dataset Averages")
    comparison_df = pd.DataFrame({
        "Profile": ["Avg Non-Smoker", "Your Estimate", "Avg Smoker"],
        "Annual Cost (₹)": [717000, round(annual_cost, 2), 2724000],
    }).set_index("Profile")
    st.bar_chart(comparison_df)

  with st.expander("📌 Methodology & Educational Disclaimer"):
    st.write(
        "This tool is built for educational and portfolio demonstration"
        " purposes. Predictions are generated by a Random Forest ensemble"
        " trained on the public Medical Cost Personal Dataset, scaled from USD"
        " to INR at ₹85 per dollar. Actual Indian health insurance premiums"
        " depend on insurer underwriting, sum insured, and specific policy"
        " riders."
    )
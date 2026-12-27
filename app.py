import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "model.joblib"

FEATURE_ORDER = [
    "Customer_Age",
    "Gender",
    "Dependent_count",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
    "Avg_Trans_Value",
    "Inactive_Ratio",
    "Contacts_per_Product",
]

GENDER_OPTIONS = ["M", "F"]
EDUCATION_OPTIONS = [
    "Uneducated",
    "High School",
    "College",
    "Graduate",
    "Post-Graduate",
    "Doctorate",
    "Unknown",
]
MARITAL_OPTIONS = ["Single", "Married", "Divorced", "Unknown"]
INCOME_OPTIONS = [
    "Less than $40K",
    "$40K - $60K",
    "$60K - $80K",
    "$80K - $120K",
    "$120K +",
    "Unknown",
]
CARD_OPTIONS = ["Blue", "Silver", "Gold", "Platinum"]


@st.cache_resource
def load_pipeline(path: str):
    return joblib.load(path)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Avg_Trans_Value"] = out["Total_Trans_Amt"] / out["Total_Trans_Ct"].replace(0, pd.NA)
    out["Avg_Trans_Value"] = pd.to_numeric(out["Avg_Trans_Value"], errors="coerce").fillna(0.0)

    out["Inactive_Ratio"] = out["Months_Inactive_12_mon"] / out["Months_on_book"].replace(0, pd.NA)
    out["Inactive_Ratio"] = pd.to_numeric(out["Inactive_Ratio"], errors="coerce").fillna(0.0)

    out["Contacts_per_Product"] = (
        out["Contacts_Count_12_mon"] / out["Total_Relationship_Count"].replace(0, pd.NA)
    )
    out["Contacts_per_Product"] = pd.to_numeric(
        out["Contacts_per_Product"], errors="coerce"
    ).fillna(0.0)
    return out


st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
st.title("Customer Churn Prediction (XGBoost Pipeline)")

try:
    pipeline = load_pipeline(MODEL_PATH)
except Exception as e:
    st.error(f"Model load nahi ho saka ({MODEL_PATH}): {e}")
    st.stop()

tab1, tab2 = st.tabs(["Single Customer", "Batch CSV"])

with tab1:
    col1, col2, col3 = st.columns(3)

    with col1:
        customer_age = st.number_input("Customer_Age", min_value=18, max_value=100, value=45)
        gender = st.selectbox("Gender", GENDER_OPTIONS)
        dependent_count = st.number_input("Dependent_count", min_value=0, max_value=10, value=2)
        education_level = st.selectbox("Education_Level", EDUCATION_OPTIONS, index=3)
        marital_status = st.selectbox("Marital_Status", MARITAL_OPTIONS, index=1)
        income_category = st.selectbox("Income_Category", INCOME_OPTIONS, index=1)
        card_category = st.selectbox("Card_Category", CARD_OPTIONS, index=0)

    with col2:
        months_on_book = st.number_input("Months_on_book", min_value=1, max_value=120, value=36)
        total_rel_count = st.number_input(
            "Total_Relationship_Count", min_value=1, max_value=10, value=4
        )
        months_inactive = st.number_input(
            "Months_Inactive_12_mon", min_value=0, max_value=12, value=2
        )
        contacts_count = st.number_input(
            "Contacts_Count_12_mon", min_value=0, max_value=12, value=3
        )
        credit_limit = st.number_input(
            "Credit_Limit", min_value=0.0, value=8500.0, step=100.0
        )
        total_rev_bal = st.number_input(
            "Total_Revolving_Bal", min_value=0.0, value=1500.0, step=50.0
        )
        avg_open_to_buy = st.number_input(
            "Avg_Open_To_Buy", min_value=0.0, value=7000.0, step=100.0
        )

    with col3:
        amt_chng = st.number_input(
            "Total_Amt_Chng_Q4_Q1", min_value=0.0, value=0.75, step=0.01
        )
        total_trans_amt = st.number_input(
            "Total_Trans_Amt", min_value=0.0, value=4200.0, step=50.0
        )
        total_trans_ct = st.number_input(
            "Total_Trans_Ct", min_value=0, max_value=300, value=65
        )
        ct_chng = st.number_input(
            "Total_Ct_Chng_Q4_Q1", min_value=0.0, value=0.70, step=0.01
        )
        avg_util_ratio = st.number_input(
            "Avg_Utilization_Ratio", min_value=0.0, max_value=1.0, value=0.18, step=0.01
        )

    if st.button("Predict Churn", type="primary"):
        row = pd.DataFrame(
            [
                {
                    "Customer_Age": customer_age,
                    "Gender": gender,
                    "Dependent_count": dependent_count,
                    "Education_Level": education_level,
                    "Marital_Status": marital_status,
                    "Income_Category": income_category,
                    "Card_Category": card_category,
                    "Months_on_book": months_on_book,
                    "Total_Relationship_Count": total_rel_count,
                    "Months_Inactive_12_mon": months_inactive,
                    "Contacts_Count_12_mon": contacts_count,
                    "Credit_Limit": credit_limit,
                    "Total_Revolving_Bal": total_rev_bal,
                    "Avg_Open_To_Buy": avg_open_to_buy,
                    "Total_Amt_Chng_Q4_Q1": amt_chng,
                    "Total_Trans_Amt": total_trans_amt,
                    "Total_Trans_Ct": total_trans_ct,
                    "Total_Ct_Chng_Q4_Q1": ct_chng,
                    "Avg_Utilization_Ratio": avg_util_ratio,
                }
            ]
        )
        row = add_engineered_features(row)[FEATURE_ORDER]

        pred = pipeline.predict(row)[0]
        st.subheader("Result")
        st.write(f"**Predicted Class:** `{pred}`")

        if hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(row)[0]
            classes = getattr(pipeline, "classes_", range(len(proba)))
            prob_df = pd.DataFrame({"Class": classes, "Probability": proba})
            st.dataframe(prob_df, use_container_width=True)

with tab2:
    uploaded = st.file_uploader("CSV file upload karein", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        required_base = [
            c
            for c in FEATURE_ORDER
            if c not in {"Avg_Trans_Value", "Inactive_Ratio", "Contacts_per_Product"}
        ]
        missing = [c for c in required_base if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            X = add_engineered_features(df)[FEATURE_ORDER]
            preds = pipeline.predict(X)
            result_df = df.copy()
            result_df["Prediction"] = preds
            if hasattr(pipeline, "predict_proba"):
                proba = pipeline.predict_proba(X)
                for idx, cls in enumerate(getattr(pipeline, "classes_", range(proba.shape[1]))):
                    result_df[f"Prob_{cls}"] = proba[:, idx]
            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                "Download Predictions CSV",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
            )

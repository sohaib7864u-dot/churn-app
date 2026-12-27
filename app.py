import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
st.title("Customer Churn Prediction")

MODEL_PATH = "churn_model.joblib"


@st.cache_resource
def load_model():
    data = joblib.load(MODEL_PATH)
    return data["pipeline"], data["feature_columns"]


try:
    pipeline, feature_columns = load_model()
except FileNotFoundError:
    st.error("churn_model.joblib nahi mili. Pehle `python train.py` chalayein.")
    st.stop()

threshold = st.sidebar.slider("Churn Threshold", 0.10, 0.90, 0.50, 0.05)

tab1, tab2 = st.tabs(["Single Customer", "Batch CSV"])

with tab1:
    c1, c2, c3 = st.columns(3)

    with c1:
        Customer_Age = st.number_input("Customer_Age", 18, 100, 45)
        Gender = st.selectbox("Gender", ["M", "F"])
        Dependent_count = st.number_input("Dependent_count", 0, 10, 2)
        Education_Level = st.selectbox(
            "Education_Level",
            ["Uneducated", "High School", "College", "Graduate", "Post-Graduate", "Doctorate", "Unknown"],
        )
        Marital_Status = st.selectbox("Marital_Status", ["Single", "Married", "Divorced", "Unknown"])
        Income_Category = st.selectbox(
            "Income_Category",
            ["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +", "Unknown"],
        )
        Card_Category = st.selectbox("Card_Category", ["Blue", "Silver", "Gold", "Platinum"])

    with c2:
        Months_on_book = st.number_input("Months_on_book", 1, 120, 36)
        Total_Relationship_Count = st.number_input("Total_Relationship_Count", 1, 10, 4)
        Months_Inactive_12_mon = st.number_input("Months_Inactive_12_mon", 0, 12, 2)
        Contacts_Count_12_mon = st.number_input("Contacts_Count_12_mon", 0, 12, 2)
        Credit_Limit = st.number_input("Credit_Limit", 500.0, 100000.0, 8500.0)
        Total_Revolving_Bal = st.number_input("Total_Revolving_Bal", 0, 5000, 1200)

    with c3:
        Avg_Open_To_Buy = st.number_input("Avg_Open_To_Buy", 0.0, 100000.0, 7300.0)
        Total_Amt_Chng_Q4_Q1 = st.number_input("Total_Amt_Chng_Q4_Q1", 0.0, 5.0, 0.75)
        Total_Trans_Amt = st.number_input("Total_Trans_Amt", 0, 50000, 4200)
        Total_Trans_Ct = st.number_input("Total_Trans_Ct", 0, 300, 65)
        Total_Ct_Chng_Q4_Q1 = st.number_input("Total_Ct_Chng_Q4_Q1", 0.0, 5.0, 0.72)
        Avg_Utilization_Ratio = st.number_input("Avg_Utilization_Ratio", 0.0, 1.0, 0.25)

    if st.button("Predict", type="primary"):
        row = pd.DataFrame([{
            "Customer_Age": Customer_Age,
            "Gender": Gender,
            "Dependent_count": Dependent_count,
            "Education_Level": Education_Level,
            "Marital_Status": Marital_Status,
            "Income_Category": Income_Category,
            "Card_Category": Card_Category,
            "Months_on_book": Months_on_book,
            "Total_Relationship_Count": Total_Relationship_Count,
            "Months_Inactive_12_mon": Months_Inactive_12_mon,
            "Contacts_Count_12_mon": Contacts_Count_12_mon,
            "Credit_Limit": Credit_Limit,
            "Total_Revolving_Bal": Total_Revolving_Bal,
            "Avg_Open_To_Buy": Avg_Open_To_Buy,
            "Total_Amt_Chng_Q4_Q1": Total_Amt_Chng_Q4_Q1,
            "Total_Trans_Amt": Total_Trans_Amt,
            "Total_Trans_Ct": Total_Trans_Ct,
            "Total_Ct_Chng_Q4_Q1": Total_Ct_Chng_Q4_Q1,
            "Avg_Utilization_Ratio": Avg_Utilization_Ratio,
        }])[feature_columns]

        prob = float(pipeline.predict_proba(row)[0, 1])
        st.metric("Churn Probability", f"{prob:.2%}")
        if prob >= threshold:
            st.warning("High Churn Risk")
        else:
            st.success("Low Churn Risk")

with tab2:
    file = st.file_uploader("CSV upload karein", type=["csv"])
    if file is not None:
        df_up = pd.read_csv(file)
        drop_cols = [c for c in df_up.columns if c == "CLIENTNUM" or c.startswith("Naive_Bayes")]
        clean = df_up.drop(columns=drop_cols + ["Attrition_Flag"], errors="ignore")

        probs = pipeline.predict_proba(clean[feature_columns])[:, 1]
        out = df_up.copy()
        out["churn_prob"] = np.round(probs, 4)
        out["churn_pred"] = (probs >= threshold).astype(int)

        st.dataframe(out.head(50), use_container_width=True)
        st.download_button(
            "Download CSV",
            out.to_csv(index=False).encode("utf-8"),
            "churn_predictions.csv",
            "text/csv",
        )
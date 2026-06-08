import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="AI Ad Campaign Optimizer", layout="wide")

st.title("AI-Powered Ad Campaign Optimization Platform")

df = pd.read_csv("campaign_data.csv")

# Metrics
df["CTR (%)"] = (df["clicks"] / df["impressions"]) * 100
df["Conversion Rate (%)"] = (df["conversions"] / df["clicks"]) * 100
df["ROI"] = (df["revenue"] - df["budget"]) / df["budget"]

# ML Model
X = df[["budget", "clicks", "conversions"]]
y = df["revenue"]

model = LinearRegression()
model.fit(X, y)

st.subheader("Campaign Data")
st.dataframe(df)

col1, col2, col3 = st.columns(3)

col1.metric("Total Budget", f"₹{df['budget'].sum()}")
col2.metric("Total Revenue", f"₹{df['revenue'].sum()}")
col3.metric("Average ROI", round(df["ROI"].mean(), 2))

st.subheader("ROI by Platform")

fig = px.bar(
    df,
    x="platform",
    y="ROI",
    color="platform"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Best Platform Recommendation")

best_platform = df.groupby("platform")["ROI"].mean().idxmax()

st.success(f"Recommended Platform: {best_platform}")

st.subheader("Campaign Planner")

campaign_name = st.text_input("Campaign Name")

budget = st.number_input(
    "Campaign Budget",
    min_value=1000,
    value=5000
)

platform = st.selectbox(
    "Select Platform",
    df["platform"].unique()
)

if st.button("Analyze Campaign"):
    st.success(
        f"{campaign_name} is planned for {platform} with budget ₹{budget}"
    )

# ML Prediction Section

st.subheader("AI Revenue Prediction")

budget_input = st.number_input(
    "Budget for Prediction",
    min_value=1000,
    value=5000,
    key="budget_pred"
)

clicks_input = st.number_input(
    "Expected Clicks",
    min_value=100,
    value=1000
)

conv_input = st.number_input(
    "Expected Conversions",
    min_value=10,
    value=50
)

if st.button("Predict Revenue"):
    prediction = model.predict(
        [[budget_input, clicks_input, conv_input]]
    )[0]

    st.success(
        f"Predicted Revenue: ₹{round(prediction, 2)}"
    )

st.subheader("Product Feature Roadmap")

roadmap = pd.DataFrame({
    "Feature": [
        "ROI Prediction",
        "Budget Optimization",
        "Campaign Analytics",
        "User Feedback",
        "Automated Reports"
    ],
    "Priority": [
        "Must Have",
        "Must Have",
        "Must Have",
        "Should Have",
        "Could Have"
    ]
})

st.dataframe(roadmap)
st.subheader("Budget Optimization Engine")

total_budget = st.number_input(
    "Enter Total Advertising Budget",
    min_value=1000,
    value=10000,
    step=1000
)

roi_scores = df.groupby("platform")["ROI"].mean()
roi_weights = roi_scores / roi_scores.sum()
allocation = (roi_weights * total_budget).round(2)

st.write("### Recommended Budget Allocation")
st.dataframe(
    allocation.reset_index().rename(
        columns={"ROI": "Recommended Budget"}
    )
)

fig_budget = px.pie(
    values=allocation.values,
    names=allocation.index,
    title="Optimized Budget Allocation by Platform"
)

st.plotly_chart(fig_budget, use_container_width=True)

st.success(
    "Budget is allocated based on each platform's historical ROI performance."
)

st.subheader("User Feedback Module")

user_name = st.text_input("User Name")
feedback = st.text_area("Enter Feature Request or Feedback")

if st.button("Submit Feedback"):
    st.success("Feedback submitted successfully for product improvement.")
    st.write("Feature request captured:", feedback)
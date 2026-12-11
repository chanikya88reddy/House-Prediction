import joblib
import streamlit as st

st.set_page_config(page_title="House Price Predictor", layout="centered")
st.title("House Price Predictor (XGBoost)")
st.write("Adjust the key property features below to estimate the sale price.")

@st.cache_resource
def load_assets():
    model = joblib.load("xgboost_house_price_pipeline.joblib")
    meta = joblib.load("app_metadata.joblib")
    return model, meta["template"], meta["neighborhoods"]

model, template_row, neighborhoods = load_assets()

col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 7)
    gr_liv_area = st.number_input("Living Area (sq ft)", min_value=300, max_value=6000, value=1800, step=50)
    total_bsmt_sf = st.number_input("Basement Area (sq ft)", min_value=0, max_value=4000, value=1000, step=50)

with col2:
    year_built = st.slider("Year Built", 1900, 2025, 2005)
    garage_cars = st.slider("Garage Capacity (Cars)", 0, 4, 2)
    full_bath = st.slider("Full Bathrooms", 0, 4, 2)
    neighborhood = st.selectbox("Neighborhood", neighborhoods)

if st.button("Predict Price", type="primary"):
    input_df = template_row.copy()
    input_df["OverallQual"] = overall_qual
    input_df["GrLivArea"] = gr_liv_area
    input_df["TotalBsmtSF"] = total_bsmt_sf
    input_df["YearBuilt"] = year_built
    input_df["GarageCars"] = garage_cars
    input_df["FullBath"] = full_bath
    input_df["Neighborhood"] = neighborhood

    prediction = model.predict(input_df)[0]
    st.success(f"Estimated Sale Price: **${prediction:,.2f}**")

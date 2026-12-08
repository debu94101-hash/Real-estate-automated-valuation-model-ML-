
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="EstateIQ | Property Valuation",
    page_icon="🏠",
    layout="wide"
)

# Load saved models
@st.cache_resource
def load_resources():
    model = joblib.load("estateiq_avm_model.pkl")

    neighborhood_medians = joblib.load(
        "estateiq_neighborhood_medians.pkl"
    )
    template = joblib.load(
        "estateiq_property_template.pkl"
    )
    explainer = shap.TreeExplainer(
        model.named_steps["model"]
    )
    return model, neighborhood_medians, explainer, template
model, neighborhood_medians, explainer, sample_property = load_resources()

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #17365D;
}
.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dddddd;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("🏠 EstateIQ")
st.subheader("AI-Powered Real Estate Valuation System")

st.write(
    "Predict property prices using Machine Learning "
    "and understand valuations through Explainable AI."
)

st.divider()

# Sidebar
st.sidebar.header("Property Details")

# Use training data categories saved in the model
neighborhoods = sorted(neighborhood_medians.index.tolist())

# Property inputs
gr_liv_area = st.sidebar.number_input(
    "Living Area (sq ft)",
    min_value=300,
    max_value=10000,
    value=2000
)

overall_qual = st.sidebar.slider(
    "Overall Quality",
    min_value=1,
    max_value=10,
    value=7
)

year_built = st.sidebar.number_input(
    "Year Built",
    min_value=1800,
    max_value=2026,
    value=2015
)

garage_cars = st.sidebar.selectbox(
    "Garage Capacity",
    [0, 1, 2, 3, 4]
)

full_bath = st.sidebar.selectbox(
    "Full Bathrooms",
    [0, 1, 2, 3, 4]
)

neighborhood = st.sidebar.selectbox(
    "Neighborhood",
    neighborhoods
)

st.sidebar.divider()

predict_button = st.sidebar.button(
    "Predict Property Price",
    type="primary",
    use_container_width=True
)

# Prediction section
if predict_button:
    input_property = sample_property.copy()
    input_property = input_property.copy()
    input_property["GrLivArea"] = gr_liv_area
    input_property["OverallQual"] = overall_qual
    input_property["YearBuilt"] = year_built
    input_property["GarageCars"] = garage_cars
    input_property["FullBath"] = full_bath
    input_property["Neighborhood"] = neighborhood

    predicted_price = model.predict(input_property)[0]

    neighborhood_median = neighborhood_medians[
        neighborhood
    ]

    difference = predicted_price - neighborhood_median

    percentage = (
        difference / neighborhood_median
    ) * 100

    st.header("Valuation Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Property Price",
        f"${predicted_price:,.0f}"
    )

    col2.metric(
        "Neighborhood Median",
        f"${neighborhood_median:,.0f}"
    )

    col3.metric(
        "Difference",
        f"{percentage:+.2f}%"
    )

    st.divider()

    # Above or below median
    if difference > 0:
        st.success(
            "This property is valued ABOVE its "
            "neighborhood median."
        )
    elif difference < 0:
        st.warning(
            "This property is valued BELOW its "
            "neighborhood median."
        )
    else:
        st.info(
            "This property is valued AT its "
            "neighborhood median."
        )

    # SHAP explanation
    st.header("Explainable AI - SHAP Analysis")
    preprocessor = model.named_steps["preprocessor"]
    transformed_data = preprocessor.transform(
        input_property
    )
    feature_names = preprocessor.get_feature_names_out()
    shap_values = explainer.shap_values(
        transformed_data
    )
    base_value = float(
        np.array(explainer.expected_value).reshape(-1)[0]
    )
    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=base_value,
        data=transformed_data[0],
        feature_names=feature_names
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.waterfall(
        explanation,
        max_display=12,
        show=False
    )
    st.pyplot(plt.gcf())
    plt.close()

    st.caption(
        "SHAP shows how individual property features "
        "contribute to the model's predicted valuation."
    )
    st.divider()
    st.header("Property Summary")
    st.write("**Neighborhood:**", neighborhood)
    st.write("**Living Area:**", gr_liv_area, "sq ft")
    st.write("**Overall Quality:**", overall_qual)
    st.write("**Year Built:**", year_built)
    st.write("**Garage Capacity:**", garage_cars)
    st.write("**Bathrooms:**", full_bath)
else:
    st.info(
        "Enter property details in the sidebar "
        "and click Predict Property Price."
    )
st.divider()
st.caption(
    "EstateIQ | Academic Machine Learning Project | "
    "Ames Housing Dataset"
)
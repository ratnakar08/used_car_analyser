import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Page configuration
st.set_page_config(page_title="Used Car Analyzer", page_icon="🚗", layout="wide")

st.title("🚗 Used Car Price Analyzer & Recommender")

@st.cache_resource
def load_assets():
    with open('model/rf_model.pkl', 'rb') as f:
        model = pickle.load(f)

    with open('model/encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
        
    with open('model/metrics.pkl', 'rb') as f:
        metrics = pickle.load(f)
        
    df = pd.read_csv('data/car_dataset.csv')
    return model, encoders, metrics, df

try:
    model, encoders, metrics, df = load_assets()
except Exception as e:
    st.error(f"Error loading assets: {str(e)}\nPlease ensure data/ and model/ directories are intact.")
    st.stop()

CAR_MODELS = sorted(df['Car_Name'].unique().tolist())
FUEL_TYPES = sorted(df['Fuel_Type'].unique().tolist())
SELLER_TYPES = sorted(df['Seller_Type'].unique().tolist())
TRANSMISSIONS = sorted(df['Transmission'].unique().tolist())

tab1, tab2, tab3 = st.tabs(["Price Predictor", "Top Recommendations", "Data Insights"])

with tab1:
    st.header("Predict Car Selling Price")
    st.markdown("Enter details below to get an estimated selling price based on our ML model.")
    
    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            car = st.selectbox("Car Model", CAR_MODELS)
            year = st.number_input("Manufacturing Year", min_value=1990, max_value=2024, value=2015)
            owner = st.number_input("Number of Previous Owners", min_value=0, max_value=5, value=0)
            
        with col2:
            present_price = st.number_input("Present Showroom Price (in Lakhs)", min_value=0.1, max_value=100.0, value=5.5)
            kms = st.number_input("Kilometers Driven", min_value=0, max_value=500000, value=35000)
            
        with col3:
            fuel = st.selectbox("Fuel Type", FUEL_TYPES)
            seller = st.selectbox("Seller Type", SELLER_TYPES)
            trans = st.selectbox("Transmission", TRANSMISSIONS)
            
        submit = st.form_submit_button("Predict Price", use_container_width=True)

    if submit:
        try:
            input_df = pd.DataFrame([[car, year, present_price, kms, fuel, seller, trans, owner]], 
                                    columns=['Car_Name', 'Year', 'Present_Price', 'Kms_Driven', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner'])
            
            for col in ['Car_Name', 'Fuel_Type', 'Seller_Type', 'Transmission']:
                input_df[col] = encoders[col].transform(input_df[col])
                
            prediction = model.predict(input_df)[0]
            prediction = round(prediction, 2)
            
            st.success("Prediction Successful!")
            st.metric(label="Estimated Selling Price (in Lakhs)", value=f"₹ {prediction}")
            st.info(f"Model Metrics -> R2 Score: {metrics.get('r2_score', 'N/A')}, MAE: {metrics.get('mae', 'N/A')}")
        except Exception as e:
            st.error(f"Prediction Error: {str(e)}")

with tab2:
    st.header("Top 5 Best Value Used Cars")
    st.markdown("We calculate a specialized **Value Score** based on low kilometers, newer models, and low depreciation to find you the best deals.")
    
    if st.button("Generate Best Value Recommendations"):
        try:
            rec_df = df.copy()
            rec_df['norm_year'] = (rec_df['Year'] - rec_df['Year'].min()) / (rec_df['Year'].max() - rec_df['Year'].min())
            rec_df['norm_kms'] = (rec_df['Kms_Driven'] - rec_df['Kms_Driven'].min()) / (rec_df['Kms_Driven'].max() - rec_df['Kms_Driven'].min())
            rec_df['price_ratio'] = rec_df['Selling_Price'] / (rec_df['Present_Price'] + 0.001)
            rec_df['norm_ratio'] = (rec_df['price_ratio'] - rec_df['price_ratio'].min()) / (rec_df['price_ratio'].max() - rec_df['price_ratio'].min())
            
            rec_df['Value_Score'] = (0.4 * rec_df['norm_year']) - (0.3 * rec_df['norm_kms']) - (0.3 * rec_df['norm_ratio'])
            top_5 = rec_df.sort_values(by='Value_Score', ascending=False).head(5)
            
            # Select relevant columns to display
            display_cols = ['Car_Name', 'Year', 'Selling_Price', 'Present_Price', 'Kms_Driven', 'Fuel_Type', 'Value_Score']
            st.dataframe(top_5[display_cols].reset_index(drop=True), use_container_width=True)
        except Exception as e:
            st.error(f"Recommendation Error: {str(e)}")

with tab3:
    st.header("Dataset Insights")
    st.markdown("Interactive visualizations based on our marketplace data.")
    
    colA, colB = st.columns(2)
    
    with colA:
        st.subheader("Average Selling Price vs. Year")
        year_price = df.groupby('Year')['Selling_Price'].mean().round(2).reset_index()
        # Streamlit line chart expects the index to be the x-axis or specific rules
        st.line_chart(year_price.set_index('Year')[['Selling_Price']])
        
    with colB:
        st.subheader("Fuel Type Distribution")
        fuel_dist = df['Fuel_Type'].value_counts()
        st.bar_chart(fuel_dist)

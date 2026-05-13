import streamlit as st
import pandas as pd
import joblib
import os

# --- Configurations ---
st.set_page_config(page_title="AI Project Hub", page_icon="🤖", layout="wide")

# --- Engine Feature Mapping ---
engine_sensor_names = {
   
    "setting_1": "Altitude (kft)",
    "setting_2": "Mach Number (Speed)",
    "setting_3": "Throttle Resolver Angle",
    "s_1": "Fan Inlet Temp (R)",
    "s_2": "LPC Outlet Temp (R)",
    "s_3": "HPC Outlet Temp (R)",
    "s_4": "LPT Outlet Temp (R)",
    "s_5": "Fan Inlet Press (psia)",
    "s_6": "Bypass Duct Press (psia)",
    "s_7": "Total HPC Outlet Press (psia)",
    "s_8": "Physical Fan Speed (rpm)",
    "s_9": "Physical Core Speed (rpm)",
    "s_10": "Engine Pressure Ratio",
    "s_11": "HPC Outlet Static Press (psia)",
    "s_12": "Ratio of Fuel Flow to Ps30",
    "s_13": "Corrected Fan Speed (rpm)",
    "s_14": "Corrected Core Speed (rpm)",
    "s_15": "Bypass Ratio",
    "s_16": "Burner Fuel-Air Ratio",
    "s_17": "Bleed Enthalpy",
    "s_18": "Demanded Fan Speed",
    "s_19": "Demanded Corrected Fan Speed",
    "s_20": "HPT Outlet Static Press (psia)",
    "s_21": "LPT Outlet Static Press (psia)"

}

# --- Sidebar Navigation ---
st.sidebar.title("🚀 Main Navigation")
project_choice = st.sidebar.radio("Select AI Project", ["Aircraft Engine RUL", "Air Traffic Passenger Predictor"])

# =================================================================
# PROJECT A: AIRCRAFT ENGINE RUL (Existing Project)
# =================================================================
if project_choice == "Aircraft Engine RUL":
    st.title("✈️ Aircraft Engine Health Monitor")
    subset = st.selectbox("Engine Dataset Environment", ["FD001", "FD002", "FD003", "FD004"])
    
    model_path = f'models/engine_model_{subset}.pkl'
    feat_path = f'models/features_{subset}.pkl'

    if os.path.exists(model_path):
        model = joblib.load(model_path)
        features = joblib.load(feat_path)
        
        tab1, tab2 = st.tabs(["Manual Entry", "Batch Analysis"])
        
        with tab1:
            st.write("Enter sensor readings:")
            user_input = {}
            cols = st.columns(3)
            for i, f in enumerate(features):
                label = engine_sensor_names.get(f, f)
                with cols[i % 3]:
                    user_input[f] = st.number_input(label, value=0.0, format="%.4f", key=f"eng_{f}")
            
            if st.button("Predict Engine Health"):
                pred = model.predict(pd.DataFrame([user_input]))[0]
                st.metric("Estimated RUL", f"{int(pred)} Cycles")
                if pred < 55: st.error("CRITICAL: Maintenance required.")
                elif pred < 85: st.warning("CAUTION: Inspection needed.")
                else: st.success("NOMINAL: Safe state.")

        with tab2:
            up = st.file_uploader("Upload engine test CSV", type="csv")
            if up:
                df_up = pd.read_csv(up)
                latest = df_up.groupby('unit_nr').last()[features]
                preds = model.predict(latest)
                res = pd.DataFrame({"Unit": latest.index, "RUL": preds.astype(int)})
                st.dataframe(res.style.map(lambda v: f"background-color: {'#ff4b4b' if v<55 else '#ffa500' if v<85 else '#008000'}", subset=['RUL']))
    else:
        st.info("Engine model files not found.")
# =================================================================
# PROJECT B: AIR TRAFFIC PASSENGER PREDICTOR
# =================================================================
else:
    st.title("📊 Air Traffic Passenger Predictor")
    
    model_path = 'models/passenger_rf_model.pkl'
    feat_path = 'models/passenger_feature_list.pkl'

    if os.path.exists(model_path) and os.path.exists(feat_path):
        model = joblib.load(model_path)
        all_training_columns = joblib.load(feat_path)

        valid_airlines = [col.replace("Operating Airline_", "") for col in all_training_columns if "Operating Airline_" in col]
        valid_airlines = sorted(list(set(valid_airlines)))

        # --- Create Tabs for Manual and Batch ---
        tab1, tab2 = st.tabs(["Individual Manual Entry", "Batch CSV Upload"])

        with tab1:
            st.subheader("Input Flight Details")
            col1, col2 = st.columns(2)
            with col1:
                month_name = st.selectbox("Month", ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"])
                year = st.number_input("Year", min_value=2000, max_value=2024, value=2015)
                price_cat = st.selectbox("Price Category", ["Low Fare", "Other"])
            with col2:
                is_intl = st.toggle("Is International Flight?")
                airline_choice = st.selectbox("Operating Airline", valid_airlines)

            if st.button("Estimate Passenger Count"):
                df_input = pd.DataFrame(0, index=[0], columns=all_training_columns)
                month_map = {"January":1,"February":2,"March":3,"April":4,"May":5,"June":6,"July":7,"August":8,"September":9,"October":10,"November":11,"December":12}
                
                # Mapping Logic (Matches Manual Predictor)
                df_input.at[0, 'Year'] = year
                df_input.at[0, 'Month_Num'] = month_map[month_name]
                df_input.at[0, 'Is_International'] = 1 if is_intl else 0
                df_input.at[0, 'Is_Low_Fare'] = 1 if price_cat == "Low Fare" else 0
                df_input.at[0, 'GEO_Summary_Encoded'] = 1 if is_intl else 0
                df_input.at[0, 'GEO_Region_Encoded'] = 8 if not is_intl else 2
                
                # Dummies
                if f"Month_{month_name}" in df_input.columns: df_input.at[0, f"Month_{month_name}"] = 1
                if f"Operating Airline_{airline_choice}" in df_input.columns: df_input.at[0, f"Operating Airline_{airline_choice}"] = 1

                prediction = model.predict(df_input)[0]
                st.subheader(f"Predicted Passenger Count: **{int(max(1, prediction)):,}**")

        with tab2:
            st.subheader("Fleet Prediction")
            up_file = st.file_uploader("Upload passenger test CSV", type="csv", key="passenger_batch")
            
            if up_file:
                input_df = pd.read_csv(up_file)
                st.write("Uploaded Data Preview:", input_df.head())
                
                if st.button("Process Batch Predictions"):
                    # 1. Create the correctly shaped empty matrix for the entire batch
                    batch_encoded = pd.DataFrame(0, index=range(len(input_df)), columns=all_training_columns)
                    
                    # 2. Map existing columns from the CSV to the encoded matrix
                    # This assumes the CSV contains columns like 'Year', 'Month_Num', 'Is_International', etc.
                    for col in input_df.columns:
                        if col in batch_encoded.columns:
                            batch_encoded[col] = input_df[col]
                    
                    # 3. Handle Category Dummies for the batch
                    # This logic checks for string columns and sets the 1s accordingly
                    if 'Month' in input_df.columns:
                        for idx, row in input_df.iterrows():
                            m_col = f"Month_{row['Month']}"
                            if m_col in batch_encoded.columns: batch_encoded.at[idx, m_col] = 1
                    
                    if 'Operating Airline' in input_df.columns:
                        for idx, row in input_df.iterrows():
                            a_col = f"Operating Airline_{row['Operating Airline']}"
                            if a_col in batch_encoded.columns: batch_encoded.at[idx, a_col] = 1

                    # 4. Predict
                    batch_preds = model.predict(batch_encoded)
                    
                    # 5. Display Results
                    input_df['Predicted_Count'] = batch_preds.astype(int)
                    st.success("Batch Prediction Complete!")
                    st.dataframe(input_df[['Year', 'Month', 'Operating Airline', 'Predicted_Count']], use_container_width=True)
                    
                    # Download option
                    csv = input_df.to_csv(index=False).encode('utf-8')
                    st.download_button("Download Predictions", data=csv, file_name="passenger_predictions.csv", mime="text/csv")
    else:
        st.error("Model files missing.")
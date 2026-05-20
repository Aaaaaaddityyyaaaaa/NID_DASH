import streamlit as st
import os
import  sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
from common.shap_dash import NetworkTrafficInput
import requests
import pandas as pd

uploaded_file = st.file_uploader(label="Upload csv" ,type=["csv"])

if uploaded_file :

  df =pd.read_csv(uploaded_file)
  st.subheader("Preview")
  st.dataframe(df.head(n=5))
  row_index = int(st.number_input(
        "Select row index",
        min_value=0,
        max_value=len(df) - 1,
        step=1
  ))
  if row_index :
    st.subheader("selected row")
    st.dataframe(df.iloc[row_index])

  if st.button("Analyze Selected Row"):
    selected_row = df.iloc[row_index]

    payload = selected_row.drop(["attack_cat", "label"],
    errors="ignore").to_dict()
    #http://127.0.0.1:8000/explanation url build
    response = requests.post(url="http://backend:8000/explanation",
            json=payload)
    result = response.json()

    st.write("Prediction:", result["pred"])
    st.write("Explanation:", result["answer"])
    st.image(
            f"data:image/png;base64,{result['plot']}"
        )
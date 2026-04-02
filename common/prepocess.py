from sklearn.preprocessing import  StandardScaler 
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import yaml
import joblib


with open("config.yml" , "r") as f :
  config = yaml.safe_load(f)


def preprocess(config):
  df = pd.read_csv(config["dataset"]["path"] )
  df_num_cols = df.select_dtypes(include=["number"])
  
  #standard_scaler = StandardScaler() 
  standard_scaler = joblib.load("models/scaler.pkl")

  y = df_num_cols["label"]
  x =df.drop(labels=["attack_cat","label"] ,axis=1)
  col_list = x.columns.to_list()

  #in the line below if running first time use standard_scaler.fit_transform(x) 
  x = pd.DataFrame(data=standard_scaler.transform(x) , columns=col_list)

  # joblib.dump(standard_scaler , config["model"]["scaler"]) 

  return x , y
preprocess(config)

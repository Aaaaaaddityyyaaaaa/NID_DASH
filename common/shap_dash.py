from shap import TreeExplainer
from shap.plots import waterfall
from shap import Explanation
from pydantic import BaseModel
import joblib
import yaml
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import base64
import io

from pydantic import BaseModel, Field

class NetworkTrafficInput(BaseModel):
    dur: float
    spkts: int
    dpkts: int
    sbytes: int
    dbytes: int
    rate: float
    sttl: int
    dttl: int
    sload: float
    dload: float
    sloss: int
    dloss: int
    sinpkt: float
    dinpkt: float
    sjit: float
    djit: float
    swin: int
    stcpb: int
    dtcpb: int
    dwin: int
    tcprtt: float
    synack: float
    ackdat: float
    smean: int
    dmean: int
    trans_depth: int
    response_body_len: int
    ct_srv_src: int
    ct_state_ttl: int
    ct_dst_ltm: int
    ct_src_dport_ltm: int
    ct_dst_sport_ltm: int
    ct_dst_src_ltm: int
    is_ftp_login: int
    ct_ftp_cmd: int
    ct_flw_http_mthd: int
    ct_src_ltm: int
    ct_srv_dst: int
    is_sm_ips_ports: int

def shap_dash(config , data:NetworkTrafficInput) :
  model =  joblib.load(config["model"]["random_forest"])
  scaler = joblib.load(config["model"]["scaler"])

  tree_exp=TreeExplainer(model)

  data_frame = pd.DataFrame(data=[data.model_dump()])
  scaled_data= scaler.transform(data_frame)
  scaled_data = pd.DataFrame(data=scaled_data , columns=data_frame.columns.to_list())

  shap_values = tree_exp.shap_values(scaled_data)
  pred = model.predict(scaled_data)[0]
  class_pred = int(pred)
  shap_class = shap_values[0,:,class_pred]
  
  dict_shap = dict(zip(data_frame.columns.to_list(),shap_class))

  exp = Explanation(values=shap_class , base_values=tree_exp.expected_value[pred] , data=data_frame.iloc[0],feature_names=data_frame.columns)
  plt.figure(figsize=(10, 6))
  waterfall(exp, show=False)
  
  buffer = io.BytesIO()
  plt.savefig(buffer, format="png", bbox_inches="tight")
  buffer.seek(0)

  plot_base64 = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

  plt.close()
  

  
  return {"prediction":pred ,
          "shap_values":dict_shap , 
          "plot" : plot_base64
          }


  

with open("config.yml","r") as f :
  config=yaml.safe_load(f)



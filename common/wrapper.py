from common.ai_llm import get_llm , get_chain
from common.shap_dash import  NetworkTrafficInput , shap_dash

class Wrapper :
  def __init__(self , config):
    self.config = config
    self.llm = get_llm(config)
    self.chain = get_chain(self.llm)
  
  def llm_response(self , inp:NetworkTrafficInput) :
    shap_response = shap_dash(self.config , inp)
    pred = shap_response["prediction"]
    shap_class = shap_response["shap_values"]
    plot = shap_response["plot"]
    pred_label = "Attack" if pred == 1 else "Normal"

    answer = self.chain.invoke({"data":inp.model_dump() , "prediction":pred_label , "shap_dict" :shap_class})
    
    return {"answer":answer , "pred" : pred_label , "plot" :plot}
    
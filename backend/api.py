from common.shap_dash import NetworkTrafficInput
from fastapi import FastAPI 
import yaml
from common.wrapper import Wrapper

with open("config.yml" , "r") as f :
  config = yaml.safe_load(f)

app = FastAPI() 
wrapper_obj = Wrapper(config)

@app.post("/explanation") 
def getExplanantion( inp:NetworkTrafficInput ) :
  response = wrapper_obj.llm_response(inp)
  return response

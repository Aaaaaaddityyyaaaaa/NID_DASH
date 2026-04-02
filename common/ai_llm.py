from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from common.shap_dash import shap_dash
from os import getenv

load_dotenv()

def get_llm(config) :
  llm = ChatGroq(api_key=getenv("GROQ_API_KEY") , temperature=config["ai"]["temperature"] , model= config["ai"]["name"] )
  return llm

def get_chain(llm) :
  prompt = PromptTemplate(
    input_variables=["data", "shap_dict", "prediction"],
    template="""
    You are a cybersecurity expert specializing in network intrusion detection.

    A machine learning model has analyzed the following network traffic sample:

    {data}

    The model predicted this traffic as: {prediction}

    The SHAP feature contributions for this prediction are:

    {shap_dict}

    Please explain:
    1. Which features contributed most to this prediction
    2. Whether each feature pushed the prediction toward or away from the predicted class
    3. What these features may indicate from a cybersecurity perspective
    4. Why this traffic may be considered normal or malicious

    Provide the explanation in simple, analyst-friendly language.
    """
    )  
  
  output_parser = StrOutputParser()

  chain = prompt|llm|output_parser 

  return chain
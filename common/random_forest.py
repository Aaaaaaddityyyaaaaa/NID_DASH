from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV ,StratifiedKFold
from prepocess import preprocess
import joblib
import yaml

with open("config.yml" , "r") as f :
  config = yaml.safe_load(f)

def get_model(config) :
  x , y = preprocess(config)
  param_grid = {"n_estimators":[100,150,200,250,300] , "max_depth":[None , 10, 20 ,30 ,40]}
  model = RandomForestClassifier()
  skf = StratifiedKFold(n_splits=5 , shuffle= True , random_state= 42)
  cv= GridSearchCV(estimator=model , param_grid=param_grid , cv = skf ,scoring="f1_weighted" ,n_jobs=-1)
  cv.fit(x , y )
  joblib.dump(cv.best_estimator_ , config["model"]["random_forest"])


get_model(config)
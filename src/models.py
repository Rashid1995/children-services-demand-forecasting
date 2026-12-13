import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor,RandomForestRegressor,ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
def candidates():
    return {
 "Persistence (naive)":None,
 "Ridge regression":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=10)),
 "Random forest":make_pipeline(SimpleImputer(strategy="median"),RandomForestRegressor(400,min_samples_leaf=3,n_jobs=-1,random_state=42)),
 "Extra trees":make_pipeline(SimpleImputer(strategy="median"),ExtraTreesRegressor(400,min_samples_leaf=3,n_jobs=-1,random_state=42)),
 "Histogram gradient boosting":make_pipeline(SimpleImputer(strategy="median"),HistGradientBoostingRegressor(max_iter=300,learning_rate=.05,max_leaf_nodes=15,l2_regularization=.1,random_state=42))}
def metrics(y,p):
    e=np.asarray(y)-np.asarray(p); return {"mae":float(np.mean(abs(e))),"rmse":float(np.sqrt(np.mean(e**2))),"mape_pct":float(np.mean(abs(e/np.asarray(y)))*100),"bias":float(np.mean(e))}

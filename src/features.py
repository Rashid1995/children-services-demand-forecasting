import pandas as pd, numpy as np
def build_panel(cin,imd):
    d=cin.merge(imd,on="la_code",how="left").sort_values(["la_code","year"]).copy()
    g=d.groupby("la_code")
    d["lag1"]=g.cin_31march_rate.shift(1); d["lag2"]=g.cin_31march_rate.shift(2)
    d["roll3"]=g.cin_31march_rate.transform(lambda s:s.shift(1).rolling(3).mean())
    d["trend3"]=d.lag1-d.lag2; d["started_lag"]=g.cin_started_rate.shift(1)
    d["awaiting_lag"]=g.awaiting_assessment_start_rate.shift(1)
    d["ended_lag"]=g.cin_ended_rate.shift(1)
    return d
FEATURES=["lag1","lag2","roll3","trend3","started_lag","awaiting_lag","ended_lag","imd_score","income_score","employment_score","education_score","health_score","crime_score","barriers_score","living_score","idaci_score","year"]

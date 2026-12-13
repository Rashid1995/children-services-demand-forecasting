import pandas as pd
from src.features import build_panel
from src.models import metrics
def test_no_leakage_lag():
    cin=pd.DataFrame({"la_code":["A"]*3,"year":[2020,2021,2022],"cin_31march_rate":[10.,20.,30.],"cin_started_rate":[1,2,3],"awaiting_assessment_start_rate":[0,0,0],"cin_ended_rate":[1,1,1]})
    imd=pd.DataFrame({"la_code":["A"],"imd_score":[1]})
    p=build_panel(cin,imd); assert p.loc[p.year==2022,"lag1"].iloc[0]==20
def test_metrics():
    m=metrics([10,20],[12,18]); assert m["mae"]==2

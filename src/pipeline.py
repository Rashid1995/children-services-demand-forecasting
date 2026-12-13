import json, os, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from .data import load_cin,load_imd,validate,download
from .features import build_panel,FEATURES
from .models import candidates,metrics
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def main():
    cfg=json.load(open(f"{ROOT}/config/config.json"))
    cin=load_cin(cfg["cin_url"]); imd=load_imd(cfg["imd_upper_url"]); panel=build_panel(cin,imd)
    quality=validate(panel); quality["imd_match_rate"]=float(panel.imd_score.notna().mean())
    os.makedirs(f"{ROOT}/data/processed",exist_ok=True); os.makedirs(f"{ROOT}/reports/figures",exist_ok=True); os.makedirs(f"{ROOT}/models",exist_ok=True)
    panel.to_csv(f"{ROOT}/data/processed/panel.csv",index=False)
    data=panel.dropna(subset=["lag1","cin_31march_rate"]).copy()
    # Rolling-origin backtest: train strictly before each test year
    rows=[]; preds={}
    for name,model in candidates().items():
        allp=[]
        for yr in range(2021,int(data.year.max())+1):
            tr=data[data.year<yr]; te=data[data.year==yr]
            if len(te)<50: continue
            if model is None: p=te.lag1.values
            else:
                from sklearn.base import clone; m=clone(model); m.fit(tr[FEATURES],tr.cin_31march_rate); p=m.predict(te[FEATURES])
            allp.append(pd.DataFrame({"year":yr,"la_code":te.la_code,"la_name":te.la_name,"actual":te.cin_31march_rate,"predicted":p}))
        pp=pd.concat(allp); preds[name]=pp; rows.append({"model":name,**metrics(pp.actual,pp.predicted),"n":len(pp)})
    scores=pd.DataFrame(rows).sort_values("mae"); scores.to_csv(f"{ROOT}/reports/model_scores.csv",index=False)
    best=scores.iloc[0].model; preds[best].to_csv(f"{ROOT}/reports/backtest_predictions.csv",index=False)
    # Final model (persistence fallback handled)
    final=candidates()[best]
    if final is not None:
        final.fit(data[FEATURES],data.cin_31march_rate)
        with open(f"{ROOT}/models/final_model.pkl","wb") as f: pickle.dump(final,f)
        imp=permutation_importance(final,data[data.year>=2023][FEATURES],data[data.year>=2023].cin_31march_rate,n_repeats=5,random_state=42)
        importance=pd.DataFrame({"feature":FEATURES,"importance":imp.importances_mean}).sort_values("importance",ascending=False)
    else:
        importance=pd.DataFrame({"feature":["lag1"],"importance":[1.0]})
    importance.to_csv(f"{ROOT}/reports/feature_importance.csv",index=False)
    resid=preds[best].actual-preds[best].predicted; sigma=float(resid.std())
    # Recursive LA forecasts
    latest=panel.sort_values("year").groupby("la_code").tail(1).copy(); forecasts=[]
    state=panel.copy()
    for step in range(1,cfg["forecast_years"]+1):
        yr=int(panel.year.max())+step; cur=latest.copy(); cur["year"]=yr
        # rebuild lags from state
        rec=[]
        for code,grp in state.sort_values("year").groupby("la_code"):
            vals=grp.cin_31march_rate.dropna().tolist(); row=grp.iloc[-1].copy()
            if len(vals)<2: continue
            row["year"]=yr; row["lag1"]=vals[-1]; row["lag2"]=vals[-2]; row["roll3"]=np.mean(vals[-3:]); row["trend3"]=vals[-1]-vals[-2]
            rec.append(row)
        cur=pd.DataFrame(rec)
        p=cur.lag1.values if final is None else final.predict(cur[FEATURES])
        cur["forecast_rate"]=np.clip(p,0,None); cur["lower_80"]=np.clip(p-1.28*sigma*np.sqrt(step),0,None); cur["upper_80"]=p+1.28*sigma*np.sqrt(step)
        forecasts.append(cur[["la_code","la_name","region_name","year","forecast_rate","lower_80","upper_80"]])
        nxt=cur.copy(); nxt["cin_31march_rate"]=nxt.forecast_rate; state=pd.concat([state,nxt],ignore_index=True)
    fc=pd.concat(forecasts); fc.to_csv(f"{ROOT}/reports/forecasts.csv",index=False)
    # Clustering on latest demand/deprivation/trend
    cl=panel.dropna(subset=["imd_score","cin_31march_rate"]).sort_values("year").groupby("la_code").tail(1).copy()
    hist=panel.groupby("la_code").cin_31march_rate.apply(lambda s:s.iloc[-1]-s.iloc[0] if len(s)>5 else np.nan)
    cl["change_since_first"]=cl.la_code.map(hist); X=cl[["cin_31march_rate","imd_score","idaci_score","change_since_first"]].fillna(cl[["cin_31march_rate","imd_score","idaci_score","change_since_first"]].median())
    cl["segment"]=KMeans(4,n_init=20,random_state=42).fit_predict(StandardScaler().fit_transform(X))
    cl[["la_code","la_name","region_name","cin_31march_rate","imd_score","idaci_score","change_since_first","segment"]].to_csv(f"{ROOT}/reports/segments.csv",index=False)
    seg=cl.groupby("segment")[["cin_31march_rate","imd_score","idaci_score","change_since_first"]].mean().round(2)
    seg.to_csv(f"{ROOT}/reports/segment_profiles.csv")
    # Figures
    nat=cin.groupby("year").cin_31march_rate.median()
    plt.figure(figsize=(10,5)); plt.plot(nat.index,nat.values,marker="o",color="#0B5563"); plt.title("Median children in need rate by local authority"); plt.ylabel("Per 10,000 children"); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{ROOT}/reports/figures/trend.svg"); plt.close()
    plt.figure(figsize=(8,6)); plt.scatter(preds[best].actual,preds[best].predicted,s=12,alpha=.55,color="#C75146"); lim=[0,max(preds[best].actual.max(),preds[best].predicted.max())]; plt.plot(lim,lim,"k--"); plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.title(f"Rolling-origin backtest: {best}"); plt.tight_layout(); plt.savefig(f"{ROOT}/reports/figures/backtest.svg"); plt.close()
    plt.figure(figsize=(9,5)); top=importance.head(10).iloc[::-1]; plt.barh(top.feature,top.importance,color="#0B5563"); plt.title("Permutation importance (2023 onwards)"); plt.tight_layout(); plt.savefig(f"{ROOT}/reports/figures/importance.svg"); plt.close()
    plt.figure(figsize=(9,6)); plt.scatter(cl.imd_score,cl.cin_31march_rate,c=cl.segment,cmap="tab10",s=35,alpha=.8); plt.xlabel("IMD average score (higher = more deprived)"); plt.ylabel("CIN rate per 10,000"); plt.title("Demand, deprivation and LA segments"); plt.tight_layout(); plt.savefig(f"{ROOT}/reports/figures/segments.svg"); plt.close()
    corr=float(cl[["imd_score","cin_31march_rate"]].corr().iloc[0,1]); corr_idaci=float(cl[["idaci_score","cin_31march_rate"]].corr().iloc[0,1])
    summary={"quality":quality,"best_model":best,"scores":scores.round(3).to_dict("records"),"residual_sd":round(sigma,3),"latest_year":int(panel.year.max()),"forecast_median":{str(int(k)):round(float(v),1) for k,v in fc.groupby("year").forecast_rate.median().items()},"corr_imd_rate":round(corr,3),"corr_idaci_rate":round(corr_idaci,3),"segments":seg.reset_index().to_dict("records"),"top_importance":importance.head(8).round(3).to_dict("records")}
    json.dump(summary,open(f"{ROOT}/reports/summary.json","w"),indent=2)
    # Dashboard
    try:
        import plotly.express as px
        fig=px.scatter(cl,x="imd_score",y="cin_31march_rate",color="segment",hover_name="la_name",title="Children in need demand vs deprivation")
        fig2=px.line(fc.groupby("year").forecast_rate.median().reset_index(),x="year",y="forecast_rate",markers=True,title="Median LA forecast rate")
        html="<html><head><meta charset='utf-8'><title>CIN Demand Dashboard</title></head><body><h1>Children's Services Demand Dashboard</h1><p>Real DfE Children in Need and MHCLG IMD2019 data. See README for limitations.</p>"+fig.to_html(full_html=False,include_plotlyjs="cdn")+fig2.to_html(full_html=False,include_plotlyjs=False)+"</body></html>"
        os.makedirs(f"{ROOT}/dashboard",exist_ok=True); open(f"{ROOT}/dashboard/index.html","w").write(html)
    except Exception as e: print("dashboard skipped",e)
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()

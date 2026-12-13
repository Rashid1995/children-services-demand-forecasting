import io, urllib.request, pandas as pd
def download(url):
    req=urllib.request.Request(url,headers={"User-Agent":"portfolio-research/1.0"})
    with urllib.request.urlopen(req,timeout=120) as r: return r.read()
def load_cin(url):
    d=pd.read_csv(io.BytesIO(download(url)))
    d=d[d.geographic_level=="Local authority"].copy()
    for c in d.columns[10:]: d[c]=pd.to_numeric(d[c],errors="coerce")
    return d.rename(columns={"time_period":"year","new_la_code":"la_code"}).sort_values(["la_code","year"])
def load_imd(url):
    x=pd.ExcelFile(io.BytesIO(download(url))); out=None
    sheets={"IMD":"imd","Income":"income","Employment":"employment","Education":"education","Health":"health","Crime":"crime","Barriers":"barriers","Living":"living","IDACI":"idaci"}
    for sheet,prefix in sheets.items():
        d=pd.read_excel(x,sheet); d.columns=[str(c).strip() for c in d.columns]
        code=d.columns[0]; score=[c for c in d.columns if "Average score" in c][0]
        part=d[[code,score]].rename(columns={code:"la_code",score:f"{prefix}_score"})
        out=part if out is None else out.merge(part,on="la_code",how="outer")
    return out
def validate(df):
    assert df.la_code.notna().all() and df.year.between(2013,2030).all()
    assert not df.duplicated(["la_code","year"]).any()
    return {"rows":int(len(df)),"authorities":int(df.la_code.nunique()),"years":[int(df.year.min()),int(df.year.max())],"missing_target":int(df.cin_31march_rate.isna().sum())}

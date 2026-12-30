"""Historical Week 5 settings on the fixed development folds, outside selection."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import GradientBoostingRegressor, AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from .data import load, save, parts, scores, NOM, EDU, verify_columns

def estimator(family):
    if family=="GB":
        return GradientBoostingRegressor(n_estimators=200,learning_rate=.05,max_depth=3,
                subsample=.8,loss="squared_error",random_state=42)
    return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3,random_state=42),
                n_estimators=150,learning_rate=.05,loss="linear",random_state=42)

def run():
    d=load()
    verify_columns(d.x)
    pred={f"{f}_{s}":np.full(len(d.y),np.nan) for f in ["GB","AdaBoost"] for s in ["raw","log"]}
    result=[]
    for k in range(1,6):
        t,v=parts(d,k)
        enc=ColumnTransformer([("nominal",OneHotEncoder(handle_unknown="ignore"),NOM),
            ("ordinal",OrdinalEncoder(categories=[[1,2,3,4]]),[EDU]),("numerical","passthrough",["Age"])])
        a=enc.fit_transform(d.x.iloc[t])
        b=enc.transform(d.x.iloc[v])
        for arm in pred:
            fam,scale=arm.split("_")
            y=np.log(d.y[t]) if scale=="log" else d.y[t]
            p=estimator(fam).fit(a,y).predict(b)
            pred[arm][v]=np.exp(p) if scale=="log" else p
            result.append(dict(model=arm,fold=k,**scores(d,pred[arm][v],v)))
        print("Week 5 settings verified on new outer fold",k,flush=True)
    tab=[dict(model=name,**scores(d,p)) for name,p in pred.items()]
    save(result,"week5_appendix_folds")
    save(tab,"week5_appendix")
    save(dict(source_row_id=d.x.index.to_numpy(),fold=d.fold,**pred),"appendix_oof",True)
    print(pd.DataFrame(tab)[["model","mae_rm","bias_rm"]].to_string(index=False))

if __name__=="__main__":
    run()

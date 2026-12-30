"""Prepare a portable, labelled per-fold input contract for loading pilot models."""
import json
import numpy as np
import pandas as pd
from .core import OUT,REPORT,XCOL,EDU,NOM,KEYS,STAMP,GRID,getfold,features,check,dump,write,modelpath,metadata
from .core import rm,reload_model,reloaded_predict,pathhash,sha
from .controller import validate

def prepare(j):
    train,va,y,u=getfold(j)
    recipe={'version':STAMP,'outer':1,'inner':j,'columns':XCOL,'categorical':NOM,'ordinal':EDU,
            'levels':{q:sorted(train[q].unique().tolist()) for q in NOM}}
    directory=OUT/'encoders'
    file=directory/f'inner{j}.json'
    if file.exists():
        check(json.loads(file.read_text())==recipe,"Different fold encoder")
    else:
        dump(file,recipe)
    return va,u,file

def encode(frame,family,recipe):
    check(recipe['version']==STAMP and list(frame)==recipe['columns']==XCOL,"Wrong features")
    check(frame[EDU].isin([1,2,3,4]).all(),"Education is outside codes 1–4")
    if family=='CatBoost':
        b=frame.copy()
        for c in recipe['categorical']:b[c]=b[c].astype(str)
        b[EDU]=b[EDU].astype('int64')
        return b
    columns=[frame[c].eq(z).to_numpy(dtype=float) for c in NOM for z in recipe["levels"][c]]
    return np.column_stack(columns+[frame[EDU].to_numpy(float),frame.Age.to_numpy(float)])

def audit():
    verified=[]
    for j in [1,2,3]:
        va,u,file=prepare(j)
        recipe=json.loads(file.read_text())
        tr,_,_,_=getfold(j)
        for f in ['CatBoost','XGBoost','LightGBM']:
            _,expected,meta=features(tr,va,f)
            actual=encode(va,f,recipe)
            if f=='CatBoost':pd.testing.assert_frame_equal(expected,actual,check_exact=True)
            else:np.testing.assert_array_equal(expected,actual)
            verified.append(dict(inner=j,family=f,dense_columns=meta["width"],encoder_restored=True,
                                 validation_rows=len(va),source_columns=9))
    write(REPORT/"encoder_restore.csv",pd.DataFrame(verified).to_csv(index=False))
    print("Replayed all nine fold encodings, including exact values and order")

if __name__=='__main__':audit()

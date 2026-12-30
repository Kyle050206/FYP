"""Strict development-only import, original partitions, and aggregate checks."""
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from hashlib import sha256
import io, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results/week10_f0/v1"
PR = OUT / "private"
PUB = OUT / "public"
CFG = HERE / "protocol_config.json"
P = json.loads(CFG.read_text())
S = P["partitions"]
XCOL = ["State","Strata","Sex","Age","Ethnic_Group","Marital_Status",
        "Educational_Attainment","Occupation_Group","Industry_Section"]
EDU = XCOL[6]
NOM = [c for c in XCOL if c not in ("Age",EDU)]
TARGET = "G8_Total_salaries_and_wages"
G14 = "G14_Total_salaries_and_wages_includes_overtime"
ARMS = P["analysis"]["candidate_order"]
LIN, BOOST = ARMS[:4], ARMS[4:]
SCOPES = (1,2,3,4,5,0)

def check(ok, label):
    if not ok:
        raise ValueError(label)

def sha(x):
    return sha256(x).hexdigest()

def digest(xx):
    return sha(",".join(map(str,xx)).encode())

def write(path, body):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.part")
    temp.write_bytes(body if isinstance(body,bytes) else body.encode())
    temp.replace(path)

def dump(path, data):
    write(path,json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n")

def save(df, name, private=False):
    df = pd.DataFrame(df)
    if not private:
        check(not set(df) & {"source_row_id","actual_rm","prediction_rm",TARGET,G14,"Weight"},"Record data must stay private")
    write((PR if private else PUB) / (name+".csv"),df.to_csv(index=False))

def verify_columns(x):
    check(list(x)==XCOL==P["scope"]["raw_predictor_allowlist"],"Nine raw predictors required in approved order")
    check(NOM==P["scope"]["nominal"] and not set(x)&set(P["scope"]["exclude_from_X"]),"Blocked column")
    check(not x.isna().any().any() and x[EDU].isin([1,2,3,4]).all(),"Unexpected level or missing input")

@dataclass
class Sample:
    x: pd.DataFrame
    y: np.ndarray
    w: np.ndarray
    dec: np.ndarray
    fold: np.ndarray
    exact: np.ndarray
    nonpay: np.ndarray

def parts(d,k):
    return np.flatnonzero(d.fold!=k),np.flatnonzero(d.fold==k)

def inner(d,k):
    base,outer=parts(d,k)
    for j,(i,v) in enumerate(KFold(3,shuffle=True,random_state=S["seed_inner"]).split(base),1):
        yield j,base[i],base[v]

def splitting(ids):
    check(len(ids)==21940==S["development_n"] and digest(ids)==S["dev_id_order_sha256"],"Development order")
    fold=np.zeros(len(ids),dtype=int)
    for k,(t,v) in enumerate(KFold(5,shuffle=True,random_state=S["seed_outer"]).split(ids),1):
        m=S["outer_manifest"][str(k)]
        check(digest(ids[t])==m["train_sha256"] and digest(ids[v])==m["validation_sha256"],"Outer split changed")
        fold[v]=k
    return fold

def codes(name):
    return {i:lab for a,b,lab in P["crosswalk"][name] for i in range(a,b+1)}

def load(audit=False):
    check(P["holdout_access"] is False and P["status"]=="DEVELOPMENT_ONLY","No holdout path")
    check(all(version(key)==v for key,v in P["archive_dependencies_for_reproduction"].items()),"Package version mismatch")
    ids=np.random.RandomState(S["seed_split"]).permutation(S["source_rows"])[-S["development_n"]:]
    fold=splitting(ids)
    # The historical mixed CSV has one physical line per record. Filter by index
    # before parsing. Only permitted rows enter the immutable local extract.
    PR.mkdir(parents=True,exist_ok=True,mode=0o700)
    cache=PR/"development_only.csv"
    if audit or not cache.exists():
        use=set(ids)
        with (ROOT/"data/fulldata.csv").open("rb") as fh:
            block=b"\n".join([next(fh).rstrip(b"\r\n")]+[s.rstrip(b"\r\n") for i,s in enumerate(fh) if i in use])
        check(sha(block)==S["development_text_sha256"],"Source changed")
        if not cache.exists():
            write(cache,block)
    block=cache.read_bytes()
    check(sha(block)==S["development_text_sha256"],"Extract changed")
    r=pd.read_csv(io.BytesIO(block),float_precision="round_trip")
    check(r.shape==(21940,15),"Layout changed")
    r.index=pd.Index(sorted(ids),name="source_row_id")
    r=r.loc[ids]
    x=r[XCOL[:7]].copy()
    x["Occupation_Group"]=r.Occupation_2D.map(codes("occupation"))
    x["Industry_Section"]=r.Industry_2D.map(codes("industry"))
    verify_columns(x)
    y,w=r[TARGET].to_numpy(float),r.Weight.to_numpy(float)
    check(np.isfinite([y,w]).all() and min(y)>0 and min(w)>0,"Positive wages and survey weights required")
    dec=np.asarray(pd.qcut(y,10,labels=False)+1,dtype=np.uint8)
    check(sha(bytes(dec))==S["decile_sha256"],"Development deciles changed")
    def group(z):
        return z.groupby(list(z),dropna=False,sort=False).ngroup().to_numpy()
    d=Sample(x,y,w,dec,fold,group(r),group(r.drop(columns=[TARGET,G14])))
    if audit:
        sizes=[]; matches=[]; checks=[]
        for name,labels in (("all_15",d.exact),("nonpay_13",d.nonpay),("predictors_9",group(x))):
            g=pd.DataFrame(dict(g=labels,y=y,f=fold)).groupby("g")
            freq=g.size()
            cross=g.f.nunique()>1
            for sz,n in freq.value_counts().sort_index().items():
                sizes.append(dict(key=name,size=sz,groups=n,rows=sz*n))
            matches.append(dict(key=name,distinct=len(freq),repeated_groups=(freq>1).sum(),
                rows_in_groups=freq[freq>1].sum(),excess=len(y)-len(freq),largest=freq.max(),
                cross_groups=cross.sum(),cross_rows=freq[cross].sum(),different_wages=(g.y.nunique()>1).sum()))
        for k in SCOPES:
            t,o=parts(d,k)
            count=np.zeros(len(y),int)
            for j,a,b in inner(d,k):
                m=next(q for q in S["inner_splits"] if q["scope"]==k and q["inner"]==j)
                check(all(digest(ids[pos])==m[tag+"_hash"] for tag,pos in (("train",a),("validation",b),("outer",o))),"Split hash")
                check(len(np.unique(np.r_[a,b,o]))==len(y)==len(a)+len(b)+len(o),"Overlap")
                count[b]+=1
                checks.append(dict(scope=k,inner=j,fit=len(a),validation=len(b),outer=len(o),ids_verified=True))
            check(np.all(count[t]==1) and not count[o].any(),"Coverage")
        save(checks,"partitions")
        save(matches,"duplicates")
        save(sizes,"group_sizes")
        save([dict(input=c,levels=x[c].nunique(),missing=x[c].isna().sum(),kind="ordinal" if c==EDU else
                   "numeric" if c=="Age" else "nominal") for c in XCOL],"inputs")
        save([dict(source=s,code=z,group=m[z],n=n) for s,part in
              [("Occupation_2D","occupation"),("Industry_2D","industry")] for m in [codes(part)]
              for z,n in r[s].value_counts().sort_index().items()],"crosswalk")
        print(pd.DataFrame(matches).to_string(index=False))
        print("Verified nine columns, 21940 eligible IDs, five outer folds and 18 inner partitions.")
    return d

def scores(d,p,idx=None):
    if idx is None: idx=np.arange(len(d.y))
    y=d.y[idx]; w=d.w[idx]; dec=d.dec[idx]
    p=np.asarray(p,dtype=float)
    check(p.shape==y.shape and np.isfinite(p).all(),"Invalid prediction")
    e=p-y
    top=dec==10
    return dict(rows=len(y),mae_rm=np.mean(abs(e)),rmse_rm=np.sqrt(np.mean(e**2)),
        r2=1-np.sum(e**2)/np.sum((y-y.mean())**2),bias_rm=e.mean(),
        weighted_mae_rm=np.average(abs(e),weights=w),weighted_bias_rm=np.average(e,weights=w),
        d10_rows=top.sum(),d10_mae_rm=np.mean(abs(e[top])),d10_bias_rm=e[top].mean(),
        d10_severe_pct=100*np.mean(p[top]<=.70*y[top]),negative_count=(p<0).sum(),
        zero_floor_mae_rm=np.mean(abs(np.maximum(0,p)-y)))

if __name__=="__main__":
    load(audit=True)

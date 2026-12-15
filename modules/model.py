import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,brier_score_loss
from sklearn.inspection import permutation_importance
from .data import prepare,excellence,FEATURES

def pipeline(name,balanced=False):
    weight='balanced' if balanced else None
    if name=='Logistic': m=LogisticRegression(max_iter=2000,class_weight=weight,random_state=42)
    elif name=='Random forest': m=RandomForestClassifier(n_estimators=250,min_samples_leaf=4,random_state=42,n_jobs=2,class_weight=weight)
    else:
        from catboost import CatBoostClassifier
        m=CatBoostClassifier(iterations=200,depth=4,verbose=False,random_seed=42,thread_count=2,allow_writing_files=False,auto_class_weights='Balanced' if balanced else None)
    return Pipeline([('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False)),('model',m)])
def metrics(y,p,t=.5):
    h=p>=t
    return dict(Accuracy=accuracy_score(y,h),Precision=precision_score(y,h,zero_division=0),Recall=recall_score(y,h,zero_division=0),F1=f1_score(y,h,zero_division=0),ROC_AUC=roc_auc_score(y,p),PR_AUC=average_precision_score(y,p),Brier=brier_score_loss(y,p))
def train(d,names,folds,variants,repeats):
    X=prepare(d); rows=[]; foldrows=[]; im=[]; preds=[]; fitted={}; warnings=[]
    for task,target in [('Stop',d.Outcome.map({'Stopped':1,'Graduated':0})),('Excellent GWA',d.First_year_GWA.map(excellence))]:
        a=X.loc[target.notna()]; b=target.dropna().astype(int)
        k=min(folds,int(b.value_counts().min())) if b.nunique()==2 else 0
        if k<2: warnings.append(task+' insufficient labels'); continue
        for name in names:
            for variant in variants:
                p=np.zeros(len(b)); fids=np.zeros(len(b),int)
                for f,(tr,te) in enumerate(StratifiedKFold(k,shuffle=True,random_state=42).split(a,b),1):
                    at,bt=a.iloc[tr],b.iloc[tr]
                    if variant=='Bootstrap':
                        ix=np.random.default_rng(42+f).choice(len(tr),2*len(tr)); at=pd.concat([at,at.iloc[ix]]); bt=pd.concat([bt,bt.iloc[ix]])
                    m=pipeline(name,variant=='Balanced').fit(at,bt); q=m.predict_proba(a.iloc[te])[:,1]; p[te]=q; fids[te]=f
                    key=dict(Task=task,Model=name,Variant=variant)
                    foldrows.append(dict(**key,Fold=f,Train=len(tr),Test=len(te),Train_positive=int(b.iloc[tr].sum()),Test_positive=int(b.iloc[te].sum()),**metrics(b.iloc[te],q)))
                    if repeats:
                        v=permutation_importance(m,a.iloc[te],b.iloc[te],scoring='neg_brier_score',n_repeats=repeats,random_state=42,n_jobs=1).importances_mean
                        im.extend(dict(**key,Fold=f,Feature=feat,Importance=val) for feat,val in zip(FEATURES,v))
                rows.append(dict(**key,**metrics(b,p)))
                preds.append(pd.DataFrame(dict(**key,Record_ID=d.loc[b.index,'Record_ID'].values,Actual=b.values,Probability=p,Fold=fids)))
        fitted[task]=pipeline('Logistic').fit(a,b)
    return dict(metrics=pd.DataFrame(rows),folds=pd.DataFrame(foldrows),importance=pd.DataFrame(im),predictions=pd.concat(preds,ignore_index=True) if preds else pd.DataFrame(),fitted=fitted,warnings=warnings)
def score(d,result,historical=False):
    a=prepare(d); s=d[['Record_ID','Course']].copy()
    if s.Record_ID.isna().any() or not s.Record_ID.is_unique: raise ValueError('Unique Record_ID required')
    for task,col in [('Stop','Stop'),('Excellent GWA','Excellent GWA')]:
        s[col]=np.nan; s[col+' source']='Unavailable'
        if task not in result['fitted']: continue
        s[col]=result['fitted'][task].predict_proba(a)[:,1]; s[col+' source']='Full-data estimate'
        if historical:
            p=result['predictions']; p=p[(p.Task==task)&(p.Model=='Logistic')&(p.Variant=='Standard')].set_index('Record_ID').Probability
            q=s.Record_ID.map(p);
            if isinstance(historical, (list, set, tuple)): q=q.where(s.Record_ID.isin(historical))
            s.loc[q.notna(),col]=q.dropna(); s.loc[q.notna(),col+' source']='Out-of-fold'
    s['Completion']=1-s.Stop; s['Shift']=np.nan
    return s

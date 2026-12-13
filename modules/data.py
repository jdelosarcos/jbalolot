import pandas as pd
import numpy as np
from io import BytesIO
from scipy.stats import chi2_contingency
FEATURES=['High_school_average','Living_arrangement','Family_income','SHS_strand','Scholarship','Course']
def prepare(d):
    missing=set(FEATURES)-set(d.columns)
    if missing: raise ValueError(f'Missing predictors: {missing}')
    return d[FEATURES].fillna('Missing').astype(str).apply(lambda s:s.str.strip().str.lower())
def load(raw):
    d=pd.read_excel(BytesIO(raw),sheet_name='Original_164'); e=pd.read_excel(BytesIO(raw),sheet_name='Expanded_492')
    prepare(d)
    if d.Record_ID.isna().any() or not d.Record_ID.is_unique: raise ValueError('Record IDs must be unique and nonmissing')
    return d,e

def excellence(v):
    s=str(v).strip()
    if s=='1.0 to 1.75': return 1
    if s in ['2.0 to 2.5','2.75 to 3.0']: return 0
    try:
        a=float(s); return int(a<=1.75) if 1<=a<=5 else np.nan
    except ValueError: return np.nan

def association(x,y):
    t=pd.crosstab(x,y); n=t.values.sum(); r,k=t.shape
    if n<=1 or min(r,k)<2: return np.nan
    den=min(r-1-(r-1)**2/(n-1),k-1-(k-1)**2/(n-1))
    return np.sqrt(max(0,chi2_contingency(t,correction=False)[0]/n-(r-1)*(k-1)/(n-1))/den) if den>0 else np.nan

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
    book=pd.ExcelFile(BytesIO(raw))
    if 'Original_164' in book.sheet_names:
        d=pd.read_excel(book,'Original_164')
        view=pd.read_excel(book,'Expanded_492') if 'Expanded_492' in book.sheet_names else d.copy()
    else:
        view=pd.read_excel(book,book.sheet_names[0])
        if 'Origin' in view:
            d=view[view.Origin.astype(str).str.lower().eq('original')].copy()
        elif view.Record_ID.astype(str).str.match(r'^S\d',case=False).any():
            d=view[view.Record_ID.astype(str).str.match(r'^O\d',case=False)].copy()
        else:
            d=view.copy()
    for frame in (d,view):
        prepare(frame)
        if not {'Outcome','First_year_GWA','Record_ID'}.issubset(frame): raise ValueError('Missing required outcome or ID columns')
        if frame.Record_ID.isna().any() or not frame.Record_ID.is_unique: raise ValueError('Record IDs must be unique and nonmissing')
    if d.empty or not set(d.Record_ID).issubset(view.Record_ID): raise ValueError('Independent records missing or inconsistent')
    return d.reset_index(drop=True),view.reset_index(drop=True)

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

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
    book = pd.ExcelFile(BytesIO(raw))
    sheets = {name.strip().lower(): name for name in book.sheet_names}
    def read(name):
        frame = pd.read_excel(book, name)
        frame.columns = frame.columns.astype(str).str.strip()
        prepare(frame)
        if not {'Outcome','First_year_GWA','Record_ID'}.issubset(frame):
            raise ValueError('Required columns: Record_ID, Outcome, First_year_GWA and enrollment predictors.')
        frame['Record_ID'] = frame.Record_ID.astype('string').str.strip().str.upper()
        if frame.Record_ID.isna().any() or frame.Record_ID.eq('').any() or not frame.Record_ID.is_unique:
            raise ValueError('Record_ID must be nonblank and unique in each worksheet.')
        return frame
    original = sheets.get('original_164')
    main = sheets.get('expanded_492') or next((n for n in book.sheet_names if set(FEATURES+['Record_ID','Outcome','First_year_GWA']).issubset(pd.read_excel(book,n,nrows=0).columns.astype(str).str.strip())), None)
    if main is None:
        raise ValueError('No student worksheet with the required columns was found.')
    view = read(main)
    ids = view.Record_ID
    o = ids.str.fullmatch(r'O[0-9]+',na=False)
    synthetic = ids.str.fullmatch(r'S[0-9]+',na=False)
    if 'Origin' in view:
        labels = view.Origin.astype('string').str.strip().str.lower()
        synthetic = synthetic | labels.isin(['synthetic','generated','expanded','augmented'])
        o = (o | labels.eq('original').fillna(False)) & ~synthetic
    note = ''
    if original:
        d = read(original)
        if d.Record_ID.str.fullmatch(r'S[0-9]+',na=False).any():
            raise ValueError('The independent worksheet contains synthetic IDs. Correct the workbook before validation.')
        # Match only records with identical IDs, predictors and observed targets.
        cols = FEATURES + ['Outcome', 'First_year_GWA']
        left = d.set_index('Record_ID')[cols].fillna('Missing').astype(str).apply(lambda c: c.str.strip().str.lower())
        right = view.set_index('Record_ID')[cols].fillna('Missing').astype(str).apply(lambda c: c.str.strip().str.lower())
        common = left.index.intersection(right.index)
        matched = common[(left.loc[common] == right.loc[common]).all(axis=1)]
        matched = matched.intersection(view.loc[~synthetic, 'Record_ID'])
        view.attrs['matched_ids'] = matched.tolist()
        if len(matched) != len(d):
            note = f'{len(matched)} of {len(d)} independent records match the displayed dataset. Other profiles receive full-data research estimates only.'
    elif o.any():
        d = view.loc[o].copy()
    else:
        d = view.iloc[:0].copy()
        note = 'Independent records could not be verified. EDA remains available; upload the independent worksheet or preserve original O-prefixed IDs to enable training.'
    if d.empty and not note:
        note = 'No independent records found. Training is disabled until independent records are supplied.'
    d = d.reset_index(drop=True)
    matched_ids = view.attrs.get('matched_ids', d.Record_ID.tolist())
    view = view.reset_index(drop=True)
    view.attrs['matched_ids'] = matched_ids
    view.attrs['validation_note'] = note
    return d, view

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

import pandas as pd
import streamlit as st
import numpy as np

def table(data):
    if isinstance(data,dict): data=pd.DataFrame([data])
    if isinstance(data,pd.Series): data=data.rename('Value').reset_index()
    if not isinstance(data,pd.DataFrame): data=pd.DataFrame(data)
    t=data.copy()
    if not isinstance(t.index,pd.RangeIndex): t=t.reset_index()
    config={}
    for c in t.columns:
        if c in ['Accuracy','Precision','Recall','F1','ROC_AUC','PR_AUC','Probability','Stop','Completion','Excellent GWA','Shift','Proportion'] and pd.api.types.is_numeric_dtype(t[c]):
            t[c]=t[c]*100
            config[c]=st.column_config.NumberColumn(str(c).replace('_',' '),format='%.2f%%')
        elif pd.api.types.is_float_dtype(t[c]): config[c]=st.column_config.NumberColumn(str(c).replace('_',' '),format='%.3f')
        else: config[c]=st.column_config.Column(str(c).replace('_',' '))
    st.dataframe(t,hide_index=True,use_container_width=True,column_config=config,height=min(490,38+35*max(1,len(t))))

EXPLANATIONS={
'Student outcome distribution':'Counts describe the supplied dataset, including generated profiles; they are not independent institutional student counts.',
'Observed patterns':'Compare outcome counts or within-feature proportions. Small groups can have unstable proportions; associations are not causal.',
'Missing data':'Higher percentages indicate less complete features. Missing values are encoded as a separate category in the models.',
'Outcome associations':'Cramér’s V ranges from zero (weak association) to one (strong association). Sparse categories and generated records limit inference.',
'Pairwise associations':'Higher values indicate stronger categorical relationships. The diagonal is one by definition; this is not a causal or numerical correlation matrix.',
'Held-out permutation importance':'Positive values indicate increased Brier loss after shuffling a feature. Negative values can occur through sampling variability.',
'Pooled out-of-fold performance':'Compare held-out predictions across configurations. Higher scores are generally better except Brier loss, where lower is better.',
'Fold-level performance':'Variation across folds indicates sensitivity to the validation sample. Standard deviations are descriptive, not confidence intervals.',
'Confusion matrix':'Rows are actual labels and columns are predictions. 1 is the positive target; off-diagonal cells are errors.',
'ROC curve':'Shows sensitivity versus false-positive rate across thresholds. The diagonal is chance discrimination.',
'Precision–recall':'Shows the trade-off between identifying positive cases and avoiding false alerts. Interpret relative to positive-class prevalence.',
'Calibration diagnostic':'Points near the diagonal indicate agreement between predicted and observed probabilities. Small validation samples make this diagnostic unstable.',
'Probability distribution':'Shows the distribution of exploratory model scores by course. Scores are not validated individual risks.'}

def explain(title,t=None,x=None,z=None):
    with st.expander('Figure interpretation',expanded=False):
        st.write(EXPLANATIONS.get(title,'Compare the displayed values using the axis labels.'))
        if t is not None and z in t and title not in ['Pairwise associations','Confusion matrix']:
            v=pd.to_numeric(t[z],errors='coerce').dropna()
            if not v.empty:
                idx=v.idxmin() if z=='Brier' else v.idxmax()
                st.write(f"{'Lowest' if z=='Brier' else 'Highest'} displayed value: {t.loc[idx,x]} — {v.loc[idx]:.3g}.")

def plot(fig,title):
    st.plotly_chart(fig,use_container_width=True)
    explain(title)

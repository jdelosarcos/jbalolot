import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from sklearn.metrics import confusion_matrix,roc_curve,precision_recall_curve
from sklearn.calibration import calibration_curve
from modules.data import load,prepare,association,FEATURES
from modules.model import train,score,metrics
from modules.charts import bars,curves
from modules.ui import table, explain, plot
from modules.predict import prediction_form
st.set_page_config(page_title='Student Success Analytics',page_icon='🎓',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>[data-testid="stMetric"] {border:1px solid #dce5ed;border-radius:12px;padding:16px;background:#fff} .block-container{padding-top:2rem;max-width:1450px} </style>''',unsafe_allow_html=True)
def chart(t,x,y,z,title):
    st.plotly_chart(bars(t,x,y,z,title),use_container_width=True)
    explain(title,t.reset_index(drop=True),x,z)
# Native grouped navigation remains visible before any upload or training.
def render_page(page):
    render_content(page)
def page_callable(title):
    def view():
        render_page(title)
    return view
sections={
    'MANAGEMENT':['Executive overview','Student monitoring','Predictive analytics'],
    'RESEARCH ANALYTICS':['Dataset management','Exploratory analysis','Feature analysis','Model training','Model evaluation','Cross-validation'],
    'ADMINISTRATION':['Reports and exports','Methodology']}
icons=[':material/dashboard:',':material/groups:',':material/query_stats:',':material/database:',':material/analytics:',':material/hub:',':material/model_training:',':material/assessment:',':material/repeat:',':material/download:',':material/info:']
def render_content(page):
    st.title(page)
    st.caption("Student retention • degree completion • academic excellence")
    if page == "Methodology":
        st.markdown("**Scope:** Stopping versus graduation among resolved cases; academic excellence is first-year GWA ≤1.75, not class rank. Shifting is descriptive only. **Validation:** Real-record stratified folds; training-only bootstrap. Scores are exploratory and uncalibrated. **Governance:** Private access and supportive human review only.")
        return
    if raw is None:
        st.info("Upload the research workbook in the sidebar to begin.")
        return
    import hashlib
    key=hashlib.sha256(raw.getvalue()).hexdigest()
    if st.session_state.get('dataset_key')!=key:
        st.session_state.pop('result',None); st.session_state.dataset_key=key
    try: d,e=st.session_state["loaded_data"] if st.session_state.get("loaded_key")==key else load(raw.getvalue()); st.session_state["loaded_data"]=(d,e); st.session_state["loaded_key"]=key
    except Exception as exc: st.error(str(exc)); st.stop()
    r=st.session_state.get('result')
    view=e
    note=view.attrs.get("validation_note", "")
    if note and page in ["Dataset management", "Model training", "Student monitoring", "Reports and exports"]: st.info(note)
    st.caption(f'{len(view)} dataset records • {len(d)} independent records eligible for validation')
    if page=='Executive overview':
        cols=st.columns(4)
        for c,label,v in zip(cols,['Dataset records','Completed','Stopped','Shifted'],[len(view),sum(view.Outcome=='Graduated'),sum(view.Outcome=='Stopped'),sum(view.Outcome=='Shifted')]): c.metric(label,v)
        t=view.Outcome.fillna('Unknown').value_counts().rename('Count').rename_axis('Outcome').reset_index()
        chart(t,'Outcome','Outcome','Count','Student outcome distribution')
        st.info('Dataset counts are descriptive. Validation uses independent observations only. Shifting cannot be reliably predicted from one independent case.')
    elif page=='Dataset management':
        table(view[['Record_ID','Course','Outcome']+FEATURES[:-1]]); table(pd.DataFrame({"Feature":view.columns,"Missing count":view.isna().sum().values,"Missing percent":view.isna().mean().mul(100).values})); st.caption('Dataset includes generated records where supplied; counts are not independent student counts.')
    elif page=='Exploratory analysis':
        f=st.selectbox('Feature',FEATURES+['Age_at_entry','First_year_GWA']); t=pd.crosstab(view[f].fillna('Missing').astype(str),view.Outcome).stack().rename('Count').reset_index(); t.columns=[f,'Outcome','Count']; t['Proportion']=t.Count/t.groupby(f).Count.transform('sum'); z=st.radio('Measure',['Count','Proportion'],horizontal=True); chart(t,f,'Outcome',z,'Observed patterns'); table(t)
        m=view.isna().mean().mul(100).rename('Percent').rename_axis('Feature').reset_index().assign(Measure='Missing'); chart(m,'Feature','Measure','Percent','Missing data'); table(view.describe(include='all').T)
    elif page=='Feature analysis':
        X=prepare(view); a=pd.DataFrame([(f,association(X[f],view.Outcome)) for f in FEATURES],columns=['Feature','Cramers V']).assign(Target='Outcome'); chart(a,'Feature','Target','Cramers V','Outcome associations'); table(a)
        m=pd.DataFrame([(f,g,association(X[f],X[g]) if f!=g else 1.) for f in FEATURES for g in FEATURES],columns=['Feature','Other feature','Cramers V']); chart(m,'Feature','Other feature','Cramers V','Pairwise associations')
        if r is not None and not r['importance'].empty:
            a=r['importance']; task=st.selectbox('Task',a.Task.unique()); variant=st.selectbox('Configuration',a.Variant.unique()); a=a[(a.Task==task)&(a.Variant==variant)].groupby(['Feature','Model'],as_index=False).Importance.mean(); chart(a,'Feature','Model','Importance','Held-out permutation importance'); table(a)
        st.caption('Descriptive associations use the full dataset; held-out importance uses independent records. Neither establishes causality.')
    elif page=='Model training':
        if d.empty:
            st.info('Model training requires verified independent records. Other descriptive pages remain available.')
            return
        names=st.multiselect('Algorithms',['Logistic','Random forest','CatBoost'],default=['Logistic']); variants=st.multiselect('Configurations',['Standard','Bootstrap','Balanced'],default=['Standard']); folds=st.slider('Stratified folds',2,10,5); repeats=st.slider('Permutation repeats (0 disables)',0,10,1)
        if st.button('Train and validate',type='primary'):
            if 'Logistic' not in names or 'Standard' not in variants: st.error('Include standard Logistic for the prespecified dashboard model.')
            else:
                try:
                    with st.spinner('Training fold models once; storing results in this session...'): st.session_state.result=train(d,names,folds,variants,repeats)
                    st.success('Training complete.'); st.write(st.session_state.result['warnings']); r=st.session_state.result
                except Exception as exc: st.error(f'Training failed: {exc}')
        if r is not None: table(r['metrics'])
    elif page=='Methodology':
        st.markdown('''**Prediction scope:** Stopping versus graduation among resolved cases only. Completion is the complement of stopping within those two outcomes. Excellent GWA means first-year GWA ≤1.75, not class rank. Shift is descriptive only.\n\n**Validation:** Stratified folds of real records, fold-local encoding and optional bootstrap duplication or class weighting. Pooled out-of-fold metrics are exploratory, not independent external validation. Scores are uncalibrated.\n\n**Governance:** Verify enrollment-time availability, validate on a later cohort, review fairness and restrict access. Use only for supportive human review, never automatic adverse decisions. No public deployment of student data.''')
    else:
        if r is None or r['metrics'].empty:
            st.info('Train models in Model training first.')
            if page == 'Predictive analytics' and not d.empty:
                if st.button('Train baseline and enable predictions', type='primary'):
                    try:
                        with st.spinner('Training Logistic Regression with five-fold validation...'):
                            st.session_state.result = train(d,['Logistic'],5,['Standard'],0)
                        st.rerun()
                    except Exception as exc: st.error(f'Training failed: {exc}')
            return
        if page in ['Model evaluation','Cross-validation']:
            task=st.selectbox('Task',r['metrics'].Task.unique()); a=r['metrics'].query('Task == @task'); metric=st.selectbox('Metric',['Accuracy','Precision','Recall','F1','ROC_AUC','PR_AUC','Brier']); chart(a,'Model','Variant',metric,'Pooled out-of-fold performance'); table(a)
            f=r['folds'].query('Task == @task'); name=st.selectbox('Model',a.Model.unique()); variant=st.selectbox('Configuration',a.Variant.unique()); f=f[(f.Model==name)&(f.Variant==variant)]
            if page=='Cross-validation':
                chart(f.assign(Configuration=variant),'Fold','Configuration',metric,'Fold-level performance'); table(f); table(f.select_dtypes('number').agg(['mean','std'])); st.caption('Fold standard deviations are descriptive, not confidence intervals.')
            else:
                p=r['predictions']; p=p[(p.Task==task)&(p.Model==name)&(p.Variant==variant)]; y=p.Actual; q=p.Probability; threshold=st.slider('Decision threshold',0.,1.,.5,.05); table(metrics(y,q,threshold)); cm=confusion_matrix(y,q>=threshold,labels=[0,1]); t=pd.DataFrame([(i,j,cm[i,j]) for i in range(2) for j in range(2)],columns=['Actual','Predicted','Count']); chart(t,'Predicted','Actual','Count','Confusion matrix'); table(pd.DataFrame(cm,index=pd.Index(["Actual 0","Actual 1"],name="Actual"),columns=["Predicted 0","Predicted 1"]))
                x,z,_=roc_curve(y,q); plot(curves([('Model',x,z),('Chance',[0,1],[0,1])],'ROC curve','False positive rate','True positive rate'),'ROC curve')
                z,x,_=precision_recall_curve(y,q); plot(curves([('Model',x,z)],'Precision–recall','Recall','Precision'),'Precision–recall')
                z,x=calibration_curve(y,q,n_bins=5,strategy='quantile'); plot(curves([('Model',x,z),('Ideal',[0,1],[0,1])],'Calibration diagnostic','Estimated probability','Observed fraction'),'Calibration diagnostic')
        elif page in ['Student monitoring','Predictive analytics']:
            if page=='Predictive analytics':
                mode=st.radio('Prediction method',['Individual profile','Current dataset','Upload new roster'],horizontal=True)
                if mode=='Individual profile':
                    prediction_form(d,r)
                    return
                if mode=='Current dataset':
                    s=score(view,r,view.attrs.get("matched_ids", []))
                    st.info('Research scores only; generated profiles are not actual students.')
                else:
                    roster=st.file_uploader('New enrollment roster (.xlsx)',type=['xlsx'],key='roster')
                    st.caption('Required columns: Record_ID and '+', '.join(FEATURES))
                    if roster is None: st.stop()
                    try: s=score(pd.read_excel(roster),r)
                    except Exception as exc: st.error(str(exc)); st.stop()
            else: s=score(view,r,view.attrs.get("matched_ids", [])); st.caption('Dataset research scores, including generated profiles where supplied; not a current roster. Generated profiles must not be used for individual interventions.')
            c=st.selectbox('Course',['All']+sorted(s.Course.dropna().astype(str).unique().tolist())); s=s if c=='All' else s[s.Course.astype(str)==c]; col=st.selectbox('Outcome',['Stop','Completion','Excellent GWA','Shift']); threshold=st.slider('Review threshold',0.,1.,.5,.05)
            if col=='Shift': st.warning('Insufficient independent shift cases.'); st.stop()
            selected=s[s[col]>=threshold].sort_values(col,ascending=False); st.metric('Records above review threshold',len(selected)); t=s.assign(Band=pd.cut(s[col],np.linspace(0,1,11),include_lowest=True).astype(str)).groupby(['Band','Course'],as_index=False).size(); chart(t,'Band','Course','size','Probability distribution'); table(selected); st.download_button('Export review list',selected.to_csv(index=False),'review.csv'); st.caption('Exploratory scores, not validated individual risk estimates. Completion is conditional; excellent GWA is a proxy.')
        elif page=='Reports and exports':
            b=BytesIO()
            with pd.ExcelWriter(b,engine='openpyxl') as w:
                for k in ['metrics','folds','importance','predictions']: r[k].to_excel(w,sheet_name=k,index=False)
                score(view,r,view.attrs.get("matched_ids", [])).to_excel(w,sheet_name='Historical_scores',index=False)
            st.download_button('Download research results',b.getvalue(),'research_results.xlsx'); st.warning('Restrict access to exported student-level scores.')

# Register every page before handling the workbook.
with st.sidebar:
    st.title('Student Success')
    st.caption('EXECUTIVE DECISION SUPPORT')
pages={}
i=0
for section, titles in sections.items():
    pages[section]=[]
    for title in titles:
        pages[section].append(st.Page(page_callable(title),title=title,icon=icons[i],url_path=title.lower().replace(' ','-'),default=(i==0)))
        i+=1
nav=st.navigation(pages,position='sidebar',expanded=True)
with st.sidebar:
    st.divider()
    raw=st.file_uploader('Research workbook',type=['xlsx'],key='research_workbook')
    st.caption('Research prototype • private student data')
    st.caption('For single-sheet uploads without provenance, use only independently collected records.')
nav.run()

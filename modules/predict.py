import streamlit as st
import pandas as pd
from .data import FEATURES
from .model import score
from .ui import table, explain
from .charts import bars

def prediction_form(d,r):
    st.subheader('Individual student profile')
    st.caption('Choose enrollment-time values observed in the independent training records. Missing is allowed. No names are required.')
    with st.form('individual_profile'):
        values={}
        cols=st.columns(2)
        for i,f in enumerate(FEATURES):
            options=['Missing']+sorted(set(d[f].dropna().astype(str).str.strip())-{'Missing'})
            with cols[i%2]: values[f]=st.selectbox(f.replace('_',' '),options)
        submitted=st.form_submit_button('Generate prediction',type='primary')
    if submitted:
        frame=pd.DataFrame([dict(Record_ID='PROFILE',**values)])
        s=score(frame,r)
        t=pd.DataFrame({'Outcome':['Stopping (conditional)','Completion (conditional)','Excellent GWA','Shifting'],'Probability':[s.Stop.iloc[0],s.Completion.iloc[0],s['Excellent GWA'].iloc[0],float('nan')]})
        table(t)
        st.plotly_chart(bars(t.dropna().assign(Group='Model estimate'),'Outcome','Group','Probability','Profile probability estimates'),use_container_width=True)
        with st.expander('Figure interpretation'):
            st.write('Stopping and completion sum to one only among those two resolved outcomes. Excellent GWA is a separate model and is not class rank. Shifting is unavailable. Scores are uncalibrated research estimates, not validated risks.')
        st.info('Use for supportive human review only. Do not make automatic eligibility or adverse decisions.')

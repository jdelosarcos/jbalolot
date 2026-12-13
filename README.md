# Student Success Analytics — Cloud edition

## GitHub / Streamlit Community Cloud
1. Extract the ZIP. Upload its contents to the root of a GitHub repository, including the hidden `.streamlit/config.toml` and `.gitignore` files. Do not upload student workbooks or secrets.
2. In https://share.streamlit.io/ choose Create app, select your repository and branch, and set main file path to `app.py`. Choose Python 3.11 in advanced settings.
3. Deploy. Open the app and upload the research workbook using the sidebar. Use Model training > Train and validate. The default is standard Logistic Regression, five folds, one permutation repeat. Add Random Forest, CatBoost and experimental configurations as needed.
4. Keep the app private and restrict access. This prototype has no application-level authentication; use platform access controls or an authenticated institutional server. Do not use real student records on a public app.

## Local development
`python -m pip install -r requirements.txt`

`python -m streamlit run app.py`

## Design
Native grouped sidebar navigation (11 pages), responsive 2D Plotly charts, heatmaps for matrices, session-local data and fitted models, explicit training only. Session results reset on disconnect or dataset change. No student data is bundled. All evaluation uses real records; bootstrap only within training folds. Shift scores unavailable; academic excellence is a GWA proxy. Scores are exploratory and not validated for individual decisions.

Workbook sheets: Original_164 and Expanded_492. New roster: Record_ID plus six enrollment predictors listed in the app.

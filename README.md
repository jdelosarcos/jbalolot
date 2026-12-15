# Student Success Analytics — V3 unified dataset

Upload the contents of this folder to a private GitHub repository, including `.streamlit/config.toml`. Deploy `app.py` from branch `main` on Streamlit Community Cloud with Python 3.11. Upload the workbook through the sidebar; no student data is bundled. Start with Logistic / Standard / five folds and click Train and validate. All charts are 2D and navigation is grouped. Results remain in session until reset.

The supplied workbook displays all 492 profiles as a single dataset for descriptive analytics and scoring. The 164 independent records are used for training and cross-validation; bootstrap is optional and training-fold only. Generated profiles are not real students. Single-sheet files with no provenance must contain independently collected observations; provenance cannot be inferred reliably from arbitrary IDs. Do not remove provenance to bypass validation. Shifting is descriptive only for this workbook; completion is conditional on stopping versus graduating; excellent GWA is a proxy, not rank. Scores are exploratory, not calibrated for operational use. Do not deploy identifiable records publicly. No application authentication is included.

Local: `pip install -r requirements.txt` then `streamlit run app.py`.

## V6
Partial worksheet matching uses ID, predictors and targets. Predictive analytics offers baseline training directly. Matching diagnostics appear on relevant data and monitoring pages.

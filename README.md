# Student Success Analytics
Python 3.11 recommended. Extract the ZIP, open a terminal in this folder, then run:

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

On macOS/Linux activate with `source .venv/bin/activate`. Upload the supplied workbook through the sidebar. Go to Model training and click Train and validate. Start with standard Logistic and 5 folds for a fast check. Results are retained in session state, not shared across users; changing the workbook invalidates them. Only workbook parsing is cached (in memory). For sensitive data use a restricted local instance or an authenticated private server; do not upload real student data to public Streamlit Community Cloud. For cloud deployment of anonymized demo data, use app.py as entry point and requirements.txt. No workbook is bundled. No authentication is implemented. No model is retrained by filters. 3D bars use mesh geometry; curves use 3D series planes. Tables remain readable 2D. Model training is synchronous and can take time; reduce configurations or permutation repeats. Historical predictions use OOF where labels exist, full-data estimates otherwise. The original code's repeated fitting and reused-mask bug are removed. Bootstrap is duplication, not independent evidence. No shift model or actual class rank prediction is supported by current labels. Standard Logistic is prespecified for scoring. Validate on an independent cohort before operational use.

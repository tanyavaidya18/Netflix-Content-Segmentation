# Netflix Content Segmentation — Auspify Task 4
Unsupervised learning project using the supplied Netflix catalog CSV (8,790 rows, 10 columns). The original CSV is included unchanged. K-Means compares k=2–8 using sampled silhouette and inertia; highest sampled silhouette selects k. Numeric features are median-imputed and standardized, categorical features one-hot encoded, genres multi-hot encoded. Movie minutes and TV seasons are separate features. Numeric block weight 0.65 is a modeling choice, not an optimized parameter. Country uses the first listed country. Title, director and ID are not clustering inputs. SVD is used only for visualization. Cluster profiles describe metadata, not viewing preferences or popularity. Internal metrics are descriptive, not supervised accuracy or independent validation.

## Windows CMD
```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python -m pytest -q
streamlit run app.py
```
Retrain locally to ensure model compatibility with your installed scikit-learn version. Reports include actual metrics, clustered titles and profiles. Capture screenshots of Overview, Cluster Explorer, Model Evaluation and Assign New Content for submission. Upload source and screenshots; GitHub link optional per task sheet. Do not publish the dataset unless you have redistribution rights.

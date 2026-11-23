# Campus Meal Demand ML

Predicting campus meal demand using machine learning. Group 1 project.

## Setup


## Team Roles

| No. | Name | Matric No. | Role | Files |
|-----|------|-----------|------|-------|
| 1 | Aghedo Eric | 24/0809 | Project Lead & Data Sourcer | data/raw/ |
| 2 | Adojor Gift | 24/1191 | Data Cleaning & Preprocessing Engineer | notebooks/01_data_cleaning.ipynb |
| 3 | Aliemeke Joseph | 23/0073 | EDA & Data Visualization Specialist | notebooks/02_eda_visuals.ipynb |
| 4 | Alli Farhan | 24/1264 | Feature Engineer | notebooks/03_feature_engineering.ipynb |
| 5 | Agunbiade Nelson | 24/1194 | ML Modeler A (Baseline & Tree Models) | notebooks/04_baseline_models.ipynb |
| 6 | Akinyose Oladiran | 24/1375 | ML Modeler B (Gradient Boosting & Optimization) | notebooks/05_boosting_models.ipynb, models/ |
| 7 | Abidoye Itunu | 24/1139 | App Developer & QA Tester | app/ |
| 8 | Agbara Franklin | 24/1316 | Slide Deck Designer | docs/presentation.pptx, docs/speaker_notes.md |
| 9 | Afolabi Nifemi | 24/0231 | Lead Presenter | docs/speaker_notes.md |

## Role Descriptions

- **Project Lead & Data Sourcer (1):** Finds and downloads the dataset (Kaggle or simulated campus records), sets up the shared GitHub repo/Google Colab, and keeps everyone on deadline.
- **Data Cleaning & Preprocessing (2):** Handles missing values, removes outliers/duplicates, encodes categorical variables (e.g. Monday or Lunch into numbers), and prepares the clean dataset.
- **EDA & Visualization (3):** Matplotlib/Seaborn charts showing demand patterns (peak days, exam week spikes, weather impact) for the final slides.
- **Feature Engineer (4):** Rolling averages, lag features from previous weeks, campus holiday flags.
- **ML Modeler A (5):** Trains and tunes Linear Regression and Random Forest, logging MAE/RMSE.
- **ML Modeler B (6):** Trains and tunes XGBoost/LightGBM, compares with Modeler A, exports the winning .joblib model.
- **App Developer & QA (7):** Wraps the model in a Streamlit app and tests edge cases so it doesn't crash on weird inputs.
- **Slide Deck Designer (8):** Turns code, EDA charts and model metrics into the presentation and speaker script.
- **Lead Presenter (9):** Helps create the slides and leads the final defense.

## Workflow

- Run `git pull` before you start working.
- Work on your own file only, ideally on your own branch (`git checkout -b yourname-task`).
- Never overwrite raw data in `data/raw/`.

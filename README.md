# Scholar

### Student Performance KNN

Explore student performance, uncover patterns in the data, and estimate GPA
with a standardized K-nearest-neighbors (KNN) regression model.

<p align="center">
  <img src="assets/Dashboard.png" alt="Scholar dashboard overview with performance metrics and analysis charts" width="100%">
</p>

<p align="center"><em>An interactive dashboard for exploring academic data and making informed estimates.</em></p>

---

## At a glance

| Explore | Predict | Understand |
| --- | --- | --- |
| Review GPA and absence patterns, correlations, and source records. | Enter a student profile and get a GPA estimate on a 0–4 scale. | See cross-validation results and held-out model metrics. |

### GPA prediction

The form uses human-readable choices for gender, ethnicity, and parent
education, then maps them to the dataset's original numeric values for
prediction.

<p align="center">
  <img src="assets/Student-Performance-Predictor.png" alt="Student profile form for estimating GPA" width="100%">
</p>

## Explore the data

The overview includes these visual summaries from the supplied dataset:

| GPA distribution | Absences vs. GPA |
| --- | --- |
| ![Distribution of student GPA values](assets/gpa-distribution.png) | ![Student GPA compared with number of absences](assets/absences-vs-gpa.png) |

### Feature correlation

![Correlation heatmap for student profile and academic features](assets/correlation-heatmap.png)

The heatmap is useful for exploration, but correlation alone does not establish
cause and effect. `GradeClass` is derived from GPA, so it is excluded from
prediction inputs to prevent target leakage.

## How it works

### Training and evaluation flow

```mermaid
flowchart TD
    A["Student performance CSV"] --> B["Validate required fields and missing values"]
    B --> C["Select 12 predictors<br/>Drop StudentID and exclude GradeClass"]
    C --> D["Split data<br/>67% train · 33% holdout"]
    D --> E["Training portion"]
    D --> F["Held-out test portion"]
    E --> G["5-fold cross-validation<br/>Try k = 1 to 15"]
    G --> H["StandardScaler + KNN pipeline<br/>Select best mean CV R²"]
    H --> I["Evaluate once on held-out data"]
    F --> I
    I --> J["Refit best pipeline on all rows"]
    J --> K["Save student_gpa_model.pkl"]
    K --> L["Load model in Streamlit"]
```

### App data flow

```mermaid
flowchart LR
    U["User"] --> UI["Streamlit dashboard"]
    UI --> EXPLORE["Overview and data explorer"]
    CSV["Student_performance_data.csv"] --> EXPLORE
    U --> FORM["Student profile form"]
    FORM --> FEATURES["Feature row using original dataset codes"]
    FEATURES --> MODEL["Saved scaler + KNN pipeline"]
    PKL["student_gpa_model.pkl"] --> MODEL
    MODEL --> RESULT["Estimated GPA"]
    PKL --> INSIGHTS["Model insights"]
    INSIGHTS --> UI
```

## Model details

The dataset contains **2,392 rows** and **15 columns**. The model predicts
`GPA` from age, gender, ethnicity, parental education, weekly study time,
absences, tutoring, parental support, extracurricular activities, sports,
music, and volunteering.

`train_model.py` compares neighbor counts from 1 to 15 with shuffled 5-fold
cross-validation on the training split. Feature scaling is part of the KNN
pipeline. After selecting `k`, the script evaluates on the held-out split,
then refits the selected pipeline on the full dataset for the app.

Current saved model results:

| Metric | Result |
| --- | ---: |
| Selected neighbors (`k`) | 11 |
| App holdout R² (`GradeClass` excluded) | 0.756 |
| Original notebook R² (`GradeClass` included) | 0.806 (~0.80) |
| Mean absolute error | 0.374 GPA |
| Root mean squared error | 0.453 GPA |

These metrics describe one reproducible train/holdout split; individual
predictions can still be inaccurate. The original notebook's recorded score
was `0.805984` (about `0.80`); it includes `GradeClass`, a value derived from
GPA, as an input. That score is not directly comparable to the app's
leakage-aware holdout score.

### Category labels

The prediction form displays friendly labels and passes the original integer
codes to the model:

| Field | Dataset code → label |
| --- | --- |
| Gender | `0` Male · `1` Female |
| Ethnicity | `0` Caucasian · `1` African American · `2` Asian · `3` Other |
| Parent education | `0` None · `1` High school · `2` Some college · `3` Bachelor's degree · `4` Higher education |
| Binary activity fields | `0` No · `1` Yes |

## Run locally

Use **Python 3.10 or later**. From the project directory, create an
environment, install dependencies, train the model, and start the dashboard:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Streamlit prints the local URL when the app is ready (typically
`http://localhost:8501`). Rerun `python train_model.py` after changing the
dataset or training workflow.

## Project structure

```text
Student_Performance/
├── app.py
├── train_model.py
├── requirements.txt
├── Student_performance_data.csv
├── student_gpa_model.pkl
├── KNN Reg Sol.ipynb
├── .streamlit/
│   └── config.toml
└── assets/
    ├── Dashboard.png
    ├── Student-Performance-Predictor.png
    ├── gpa-distribution.png
    ├── absences-vs-gpa.png
    ├── correlation-heatmap.png
    └── student-success-illustration.svg
```

## Safety and responsible use

The model artifact is a Python pickle and should only be loaded from a trusted
source. GPA estimates are informational—not guarantees or judgments of a
student—and should not be used as the sole basis for educational decisions.

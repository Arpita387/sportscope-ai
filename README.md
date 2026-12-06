# SPORTSCOPE AI – District-Level Sports Talent-Density Intelligence

**Project ID:** `SIH26067`  
**Tagline:** *"Discovering India's Sporting Potential Through Data Intelligence."*

---

## 1. Project Overview

**SPORTSCOPE AI** is an interactive, machine-learning-powered analytics platform built with Python and Streamlit to identify potential sports talent hubs across Indian districts. It analyzes district-level youth fitness-test score distributions, demographic indicators, and historical state-level sports selection records using **K-Means Clustering**, **StandardScaler**, **PCA**, **Elbow & Silhouette diagnostics**, and **statistical validation**.

> **Demo Data Notice:** The bundled `data/demo_fitness_data.csv` dataset is **synthetic demonstration data** created solely for evaluation and showcase purposes. It does **not** represent official government fitness records or real state sports authority selection logs. Users can upload real CSV datasets at any time in **Data Management**.

---

## 2. Problem Statement & Objectives

Identifying promising sporting regions across a country as large and diverse as India requires moving beyond anecdotal scouting. SPORTSCOPE AI addresses this by:

1. Compiling and auditing district-level fitness-test score distributions and demographic features.
2. Applying **K-Means Clustering** to segment Indian districts into fitness-based talent-density tiers.
3. Identifying districts with **High**, **Moderate**, **Emerging**, and **Development Priority** fitness profiles.
4. Highlighting districts that exhibit strong fitness indicators yet record limited historical selections.
5. Validating cluster assignments against historical state-level selection counts and selection rates.
6. Generating actionable district benchmarks and downloadable PDF/CSV reports for sports authorities.

---

## 3. Technology Stack

- **Frontend & UI:** Python Streamlit (`st.navigation`), Custom CSS (`assets/style.css`), HTML cards
- **Data Processing & Storage:** Pandas, NumPy, SQLite (`data/sportscope.db`)
- **Machine Learning:** Scikit-learn (`KMeans`, `StandardScaler`, `PCA`, `silhouette_score`), SciPy (`pearsonr`, `spearmanr`)
- **Visualizations:** Plotly, Plotly Express, Matplotlib, Seaborn
- **Geographical Mapping:** Plotly Choropleth Maps with GeoJSON support + State/District hierarchical fallback explorer
- **Automated Reporting:** ReportLab (PDF) + CSV exports

---

## 4. Machine Learning Methodology

```
Data Collection → Data Cleaning & Validation → Feature Selection → StandardScaler Normalization
→ Elbow & Silhouette Evaluation → K-Means++ Clustering → Centroid-Based Cluster Labeling
→ PCA 2D Projection → Historical Selection Validation → District Insights & PDF Reporting
```

- **Why K-Means?** Predefined district "talent-density" labels do not exist nationwide. Unsupervised clustering discovers natural groupings directly from standardized multi-dimensional fitness indicators.
- **StandardScaler:** Ensures features on different scales (e.g., participant counts vs. 0–100 test scores) contribute fairly to Euclidean distances.
- **Elbow Method & Silhouette Score:** Help select an appropriate cluster count $k$ balancing within-cluster compactness (inertia) and inter-cluster separation.
- **Centroid-Based Labeling:** Cluster labels (`High Talent-Density Potential`, `Moderate Talent-Density Potential`, `Emerging Talent Potential`, `Development Priority`) are assigned dynamically from actual standardized centroid fitness profiles—never from arbitrary cluster IDs.
- **Responsible Framing:** Clusters represent *district-level fitness-based potential indicators*, not guaranteed proof of individual sporting talent.

---

## 5. Project Architecture

```text
project new/
├── .streamlit/
│   └── config.toml
├── app.py                          # Main Streamlit navigation entrypoint
├── requirements.txt
├── README.md
├── assets/
│   ├── logo.png                    # Generated SPORTSCOPE AI emblem
│   └── style.css                   # Navy & Emerald sports-tech theme
├── data/
│   ├── demo_fitness_data.csv       # Synthetic DEMO DATA (107 districts, 21 states)
│   └── README.md                   # Schema & real data source documentation
├── modules/
│   ├── clustering.py               # StandardScaler, Elbow, Silhouette, K-Means, PCA
│   ├── data_processing.py          # CSV validation, inspection, explicit preprocessing
│   ├── database.py                 # SQLite persistence (datasets, runs, reports)
│   ├── district_analysis.py        # District vs. State/National benchmarks & observations
│   ├── report_generator.py         # Multi-section ReportLab PDF + Matplotlib charts
│   ├── validation.py               # Historical correlation, concentration & scouting gaps
│   └── visualization.py            # Plotly charts & GeoJSON map builders
├── pages/
│   ├── 1_Home.py                   # Overview KPIs, workflow & AI explanation
│   ├── 2_Data_Management.py        # CSV upload, missing/duplicate audit, preprocessing
│   ├── 3_Fitness_Explorer.py       # Interactive distributions, box plots & correlations
│   ├── 4_AI_Clustering.py          # Full K-Means pipeline, PCA, radar & centroids
│   ├── 5_India_Map.py              # India map (GeoJSON) + searchable district explorer
│   ├── 6_Historical_Validation.py  # Pearson/Spearman validation & scouting opportunities
│   ├── 7_District_Insights.py      # Deep-dive district benchmarking & observations
│   └── 8_Report_Generation.py      # Automated PDF & CSV report exports
└── utils/
    ├── constants.py                # Paths, schemas, color maps & theme tokens
    └── helpers.py                  # Session state, CSS injection & sidebar branding
```

---

## 6. Expected Input CSV Format

Required columns: `State`, `District`  
Recommended fitness columns: `Speed_Test_Score`, `Endurance_Test_Score`, `Strength_Test_Score`, `Flexibility_Test_Score`, `Agility_Test_Score`, `Balance_Test_Score`  
Optional demographic & validation columns: `Total_Participants`, `Male_Participants`, `Female_Participants`, `Average_Age`, `Average_Height`, `Average_Weight`, `BMI_Average`, `Historical_Selections`, `Selection_Rate`

Missing values and invalid entries are explicitly flagged in **Data Management** and are never silently replaced. A downloadable template (`sportscope_template.csv`) is available inside the app.

---

## 7. Installation & Running Locally (Windows / VS Code)

1. **Open the project folder** in VS Code or PowerShell:
   ```powershell
   cd "c:\Users\HP\OneDrive\Desktop\project new"
   ```
2. *(Optional)* Create and activate a virtual environment, then install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. **Launch the Streamlit application:**
   ```powershell
   streamlit run app.py
   ```
   *(If `streamlit` is not on PATH on Windows, run `python -m streamlit run app.py` using your Python 3 interpreter, e.g. `C:\Users\HP\AppData\Local\Python\pythoncore-3.14-64\python.exe -m streamlit run app.py`.)*

---

## 8. Limitations & Future Scope

- **District Aggregation:** District averages may conceal block-level or school-level talent clusters.
- **Fitness vs. Skill:** Physical fitness scores indicate athletic readiness rather than sport-specific technical skill.
- **Historical Bias:** Historical selection figures depend on trial access, coaching, and local infrastructure.
- **Future Scope:** Integration with live Khelo India / SAI APIs, longitudinal multi-year cohort tracking, sport-specific discipline matching, and official District GeoJSON boundaries.

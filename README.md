# Student Performance Analysis System

[![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](Student_Performance_Analysis.ipynb)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML_Baseline-F7931E?logo=scikitlearn&logoColor=white)](src/analysis.py)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](app.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Project Description

A Python-based exploratory data analysis, demographic investigation, interactive **Streamlit** dashboard, and **scikit-learn** predictive modeling project over **1,000 student examination records** across Mathematics, Reading, and Writing.

## Key Statistical & Demographic Findings

| Subject | Average Score | Highest | Lowest | Std. Deviation |
| :--- | :---: | :---: | :---: | :---: |
| **Mathematics** | 66.09 | 100 | 0 | 15.16 |
| **Reading** | 69.17 | 100 | 17 | 14.59 |
| **Writing** | 68.05 | 100 | 10 | 15.19 |

- **Performance Tiers:** `19.8%` Excellent (80+), `26.1%` Good (70–79.9), `43.8%` Average (50–69.9), and `10.3%` Needs Improvement (<50).
- **Test Preparation Impact:** Students who completed the test preparation course scored **72.67** overall on average vs. **65.04** for those who did not (**+7.63 points**).
- **Predictive Modeling (`src/analysis.py`):** Predicting Mathematics score from demographic features + Reading & Writing scores:
  - **Linear Regression:** **$R^2 = 0.8804$**, $\text{MAE} = 4.21$ points
  - **Random Forest Regressor:** **$R^2 = 0.8528$**, $\text{MAE} = 4.63$ points

## Visualisations

| Subject Averages | Score Distribution |
| :---: | :---: |
| ![Average Scores by Subject](images/subject_averages.png) | ![Score Histogram](images/score_histogram.png) |

| Demographic & Parental Education Impact | Subject Correlation Matrix |
| :---: | :---: |
| ![Demographic & Test Prep Impact](images/test_prep_impact.png) | ![Subject Correlation Heatmap](images/correlation_heatmap.png) |

<p align="center">
  <img src="images/performance_distribution.png" alt="Student Performance Category Distribution" width="420">
</p>

## Getting Started Locally

1. Clone and install dependencies:
   ```bash
   git clone https://github.com/nurudeenaishola-spec/student-performance-analysis.git
   cd student-performance-analysis
   pip install -r requirements.txt
   ```

2. Launch the interactive **Streamlit** analytics & prediction dashboard:
   ```bash
   streamlit run app.py
   ```

3. Or run the portable **Jupyter Notebook** locally (or on Google Colab):
   ```bash
   jupyter notebook Student_Performance_Analysis.ipynb
   ```

4. Regenerate charts or run the automated unit tests:
   ```bash
   python3 -m src.analysis
   python3 -m unittest discover -s tests -v
   ```

## Project Structure

```text
student-performance-analysis/
├── src/
│   ├── __init__.py
│   └── analysis.py                     # Reusable EDA, charts & scikit-learn pipelines
├── tests/
│   └── test_analysis.py                # Automated unittest suite
├── images/                             # Generated high-DPI Matplotlib visualisations
├── Student_Performance_Analysis.ipynb  # Portable notebook (local & Colab)
├── app.py                              # Interactive Streamlit dashboard + ML predictor
├── StudentsPerformance.csv             # Exam dataset (1,000 records)
├── requirements.txt                    # Python package dependencies
├── LICENSE                             # MIT License
└── README.md                           # Project documentation
```

## Author

**Nurudeen Ishola Adeola** — Computer Engineering, Obafemi Awolowo University

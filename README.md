# Student Performance Analysis System

[![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](Student_Performance_Analysis.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Project Description

A Python-based exploratory data analysis system using **NumPy**, **Pandas**, and **Matplotlib** to analyse 1,000 student examination records across Mathematics, Reading, and Writing, compute statistical metrics, classify student performance tiers, and visualise academic trends.

## Dataset

- **Source:** Students Performance in Exams dataset (Kaggle) — included locally as [`StudentsPerformance.csv`](StudentsPerformance.csv)
- **Size:** 1,000 student records across 8 attributes (demographics, test preparation, and 3 subject scores)

## Python Libraries Used

- **NumPy** — Array operations, mean, min/max, standard deviation, and conditional classification (`np.select`)
- **Pandas** — DataFrame exploration, missing-value checks, student-level averages, and category distributions
- **Matplotlib** — Subject comparison bar chart, performance tier pie chart, and score distribution histogram

## Key Statistical Findings

| Subject | Average Score | Highest | Lowest | Std. Deviation |
| :--- | :---: | :---: | :---: | :---: |
| **Mathematics** | 66.09 | 100 | 0 | 15.16 |
| **Reading** | 69.17 | 100 | 17 | 14.59 |
| **Writing** | 68.05 | 100 | 10 | 15.19 |

### Performance Category Breakdown

| Category | Criteria (Average Score) | Students | Share |
| :--- | :---: | :---: | :---: |
| **Excellent** | 80 – 100 | 198 | 19.8% |
| **Good** | 70 – 79.99 | 261 | 26.1% |
| **Average** | 50 – 69.99 | 438 | 43.8% |
| **Needs Improvement** | Below 50 | 103 | 10.3% |

## Visualisations

| Subject Averages | Score Distribution |
| :---: | :---: |
| ![Average Scores by Subject](images/subject_averages.png) | ![Score Histogram](images/score_histogram.png) |

<p align="center">
  <img src="images/performance_distribution.png" alt="Student Performance Category Distribution" width="480">
</p>

## Getting Started Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/nurudeenaishola-spec/student-performance-analysis.git
   cd student-performance-analysis
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook Student_Performance_Analysis.ipynb
   ```
   *(Note: Cell 1 includes an optional Google Colab `files.upload()` helper—skip Cell 1 when running locally since `StudentsPerformance.csv` is already in the project root.)*

## Project Structure

```text
student-performance-analysis/
├── Student_Performance_Analysis.ipynb  # Analysis & visualisation notebook
├── StudentsPerformance.csv             # Exam dataset (1,000 records)
├── images/                             # Exported Matplotlib visualisations
├── requirements.txt                    # Python package dependencies
├── LICENSE                             # MIT License
└── README.md                           # Project documentation
```

## Author

**Nurudeen Ishola Adeola**  
Computer Engineering — Obafemi Awolowo University

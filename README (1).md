# Employee Attrition Prediction

## Project Overview
Employee attrition — the rate at which employees leave an organization — is a critical concern for HR departments, as losing skilled employees is costly in terms of recruitment, training, and lost productivity. This project applies machine learning techniques to predict whether an employee is likely to leave the company, using the **IBM HR Analytics Employee Attrition** dataset.

The goal is to build a classification model that identifies employees at risk of attrition based on demographic, job-related, and satisfaction-related features, enabling HR teams to take proactive retention measures.

This project was developed as part of a data science internship to demonstrate the end-to-end machine learning workflow: data cleaning, exploratory data analysis (EDA), feature engineering, model building, evaluation, and visualization.

## Dataset Information
- **Name:** IBM HR Analytics Employee Attrition & Performance
- **File:** `WA_Fn-UseC_-HR-Employee-Attrition.csv`
- **Source:** IBM Watson Analytics sample dataset (publicly available on Kaggle)
- **Records:** 1,470 employees
- **Features:** 35 columns, including:
  - Demographic attributes: `Age`, `Gender`, `MaritalStatus`, `EducationField`
  - Job-related attributes: `JobRole`, `Department`, `JobLevel`, `BusinessTravel`
  - Compensation attributes: `MonthlyIncome`, `PercentSalaryHike`, `StockOptionLevel`
  - Satisfaction and engagement metrics: `JobSatisfaction`, `EnvironmentSatisfaction`, `WorkLifeBalance`
  - Tenure metrics: `YearsAtCompany`, `YearsInCurrentRole`, `YearsSinceLastPromotion`
  - **Target variable:** `Attrition` (Yes/No)

## Folder Structure
```
employee-attrition-prediction/
│
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── notebooks/
│   └── employee_attrition_analysis.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── evaluate_model.py
│
├── models/
│   └── best_model.pkl
│
├── reports/
│   ├── figures/
│   └── attrition_summary_report.docx
│
├── requirements.txt
└── README.md
```

## Installation Instructions
1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/employee-attrition-prediction.git
   cd employee-attrition-prediction
   ```
2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Place the dataset `WA_Fn-UseC_-HR-Employee-Attrition.csv` inside the `data/` folder.

## Running Instructions
1. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
2. Open `notebooks/employee_attrition_analysis.ipynb` and run the cells sequentially to perform EDA, preprocessing, model training, and evaluation.
3. Alternatively, run the modular scripts from the command line:
   ```bash
   python src/data_preprocessing.py
   python src/train_model.py
   python src/evaluate_model.py
   ```
4. Trained models are saved in the `models/` directory, and generated plots are saved in `reports/figures/`.

## Machine Learning Workflow
1. **Data Loading** – Import the raw CSV dataset.
2. **Data Cleaning** – Handle missing values, drop redundant/constant columns (e.g., `EmployeeCount`, `Over18`, `StandardHours`), and check for duplicates.
3. **Exploratory Data Analysis (EDA)** – Analyze attrition trends across departments, job roles, income levels, and satisfaction scores.
4. **Feature Engineering** – Encode categorical variables, scale numerical features, and handle class imbalance (e.g., using SMOTE).
5. **Train-Test Split** – Split data into training and testing sets (typically 80/20).
6. **Model Building** – Train multiple classification algorithms.
7. **Hyperparameter Tuning** – Optimize models using GridSearchCV/RandomizedSearchCV.
8. **Model Evaluation** – Compare models using key classification metrics.
9. **Interpretation** – Identify key drivers of attrition using feature importance.
10. **Reporting** – Summarize findings and visualizations in a final report.

## Models Used
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier (e.g., XGBoost)
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

The best-performing model is selected based on evaluation metrics and saved for deployment/inference.

## Evaluation Metrics
Given the class imbalance in the target variable, the following metrics are used to evaluate model performance:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

## Visualizations
- Attrition distribution (overall and by department/job role)
- Correlation heatmap of numerical features
- Age, income, and tenure distributions by attrition status
- Job satisfaction and work-life balance vs. attrition
- Feature importance plot from tree-based models
- ROC curve and confusion matrix for the final model

## Expected Results
- A trained classification model capable of predicting employee attrition with strong recall and a reasonable balance between precision and recall.
- Identification of the top factors contributing to attrition, such as overtime, low job satisfaction, limited career growth, and lower monthly income.
- Actionable insights that HR teams can use to design targeted retention strategies.

## Future Improvements
- Incorporate advanced ensemble techniques (e.g., stacking, LightGBM, CatBoost) for improved performance.
- Apply SHAP/LIME for more detailed model interpretability.
- Build a web-based dashboard (Streamlit/Flask) for real-time attrition risk prediction.
- Perform hyperparameter optimization using Bayesian search methods.
- Integrate the model into an HR information system for continuous monitoring.
- Expand the dataset with additional features (e.g., performance reviews, engagement survey data) for richer analysis.

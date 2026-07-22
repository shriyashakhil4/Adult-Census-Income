# Adult Census Income Classification

## Project Overview
This machine learning project predicts whether an individual earns more than $50,000 per year based on census data. It involves a complete data science pipeline, including data exploration, cleaning, feature engineering, and evaluating multiple classification algorithms to find the optimal model.

## Dataset Details
* **Dataset:** Adult Census Income (UCI/Kaggle)
* **Target Variable:** Income > $50K per year (Binary Classification)
* **Records:** 32,561 rows x 15 features

## Tasks Completed
1. **Dataset Understanding:** Shape inspection, missing-value counts, and target distribution analysis.
2. **Data Cleaning:** Mode imputation for missing categorical values, duplicate removal, and outlier capping using the IQR method.
3. **Feature Engineering:** Created new features (e.g., `capital_net`, `is_married`, `high_edu`) and applied label encoding to categorical variables.
4. **Model Building:** Trained 5 algorithms (Logistic Regression, Decision Tree, Random Forest, KNN, SVM) on an 80/20 train-test split.
5. **Performance Evaluation:** Evaluated models using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

## Results
The **Logistic Regression** model performed the best overall, achieving the highest F1-Score (0.7262) and ROC-AUC (0.7525).

## How to Run
1. Ensure you have Python installed.
2. Install the required libraries: `pip install -r requirements.txt`
3. Run the main script: `python main.py`
4. The script will output the performance metrics in the console and automatically save the evaluation graphs as `.png` files in the root directory.
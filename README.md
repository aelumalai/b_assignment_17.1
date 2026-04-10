## README: Comparing Classifiers for Bank Marketing Prediction

### Overview

This notebook addresses a practical application of machine learning: comparing the performance of various classifiers to predict customer subscription to a term deposit. The dataset is sourced from a Portuguese banking institution, detailing marketing campaign results. The primary goal is to leverage predictive modeling to optimize future marketing efforts by identifying potential subscribers more effectively.

### Data Source

The dataset `bank-additional-full.csv` is obtained from the UCI Machine Learning repository: [Bank Marketing Data Set](https://archive.ics.uci.edu/ml/datasets/bank+marketing).

### Problem Statements & Objectives

1.  **Understanding the Data:** Analyze the dataset to understand its structure, features, and the context of the marketing campaigns.
2.  **Read in the Data:** Load the `bank-additional-full.csv` dataset into a pandas DataFrame.
3.  **Understanding the Features:** Examine data types, missing values (including 'unknown' entries), and identify potential areas for data cleaning and preprocessing. (Identified 12 duplicate rows and several 'unknown' values in categorical features like 'job', 'marital', 'education', 'default', 'housing', and 'loan').
4.  **Understanding the Task (Business Objective):** Predict whether a client will subscribe to a term deposit to help the bank optimize marketing campaigns by targeting potential subscribers.
5.  **Engineering Features:** Prepare features and the target column for modeling through appropriate encoding (One-Hot Encoding for categorical, StandardScaler for numerical) and transformations. The 'duration' column was dropped as advised by the dataset creators for realistic predictive models.
6.  **Train/Test Split:** Split the preprocessed data into training and testing sets (70/30 split, stratified by the target variable).
7.  **A Baseline Model:** Establish a baseline accuracy by predicting the majority class (approximately 88.73% for 'no' subscription).
8.  **A Simple Model:** Build and train a basic Logistic Regression model.
9.  **Score the Model:** Evaluate the initial Logistic Regression model's accuracy on training and test sets.
10. **Model Comparisons (Default Settings):** Compare Logistic Regression, K-Nearest Neighbors, Decision Tree, and Support Vector Machine models using their default parameters, focusing on train time, train accuracy, and test accuracy.
11. **Improving the Model (Hyperparameter Tuning & Performance Metrics):** Enhance model performance through hyperparameter tuning using `GridSearchCV` and evaluating models based on metrics suitable for imbalanced datasets (F1-score, Precision, Recall, ROC AUC, AUPRC).

### Approach

The project followed a structured machine learning workflow:

*   **Data Loading and Initial Exploration:** Loaded the dataset, performed `df.info()`, `df.isnull().sum()`, `df.isin(['unknown']).sum()`, and `df.duplicated().sum()` to understand data completeness and identify problematic entries. Duplicates were removed.
*   **Target Variable Analysis:** Examined the distribution of the target variable `y` (subscription), revealing a significant class imbalance (approx. 88.73% 'no', 11.27% 'yes').
*   **Feature Engineering:**
    *   Dropped the `duration` column.
    *   Converted the target variable `y` to numerical (0 or 1).
    *   Used `ColumnTransformer` with `StandardScaler` for numerical features and `OneHotEncoder` for categorical features.
*   **Data Splitting:** `train_test_split` was used to create training and testing sets, with `stratify=y` to maintain the class distribution.
*   **Baseline Model:** Calculated baseline accuracy by predicting the majority class.
*   **Model Training and Evaluation (Default):** Trained Logistic Regression, K-Nearest Neighbors, Decision Tree, and Support Vector Machine models with default parameters and compared their train/test accuracies and training times.
*   **Hyperparameter Tuning:**
    *   `GridSearchCV` was employed for each model.
    *   **Logistic Regression:** Tuned `C` and `solver`.
    *   **K-Nearest Neighbors:** Tuned `n_neighbors`.
    *   **Decision Tree:** Tuned `max_depth` and `min_samples_leaf`.
    *   **Support Vector Machine:** Tuned `C` and `kernel` (with `probability=True`).
    *   The `scoring` metric for `GridSearchCV` was set to `'f1'` to account for the imbalanced dataset.
*   **Detailed Model Evaluation (Tuned Models):** Generated classification reports, confusion matrices, and ROC/Precision-Recall curves for all tuned models to provide a comprehensive understanding of their performance, especially concerning the minority class.

### Model Comparison Summary (Tuned Models)

| Model                  | F1-score (Class 'yes') | Recall (Class 'yes') | Precision (Class 'yes') | ROC AUC | AUPRC |
| :--------------------- | :--------------------- | :------------------- | :---------------------- | :------ | :---- |
| Logistic Regression    | 0.32                   | 0.21                 | 0.66                    | 0.80    | 0.40  |
| K-Nearest Neighbors    | 0.37                   | 0.28                 | 0.58                    | 0.75    | 0.38  |
| Decision Tree          | 0.36                   | 0.25                 | 0.66                    | 0.79    | 0.41  |
| Support Vector Machine | 0.35                   | 0.23                 | 0.67                    | 0.69    | 0.40  |

**Key Observations:**

*   All models demonstrated relatively low **Recall** for the 'yes' class (0.21 - 0.28), indicating a challenge in identifying a large portion of actual subscribers.
*   **Precision** values were generally higher (0.58 - 0.67), suggesting that when a model predicted a subscription, it was often correct.
*   **F1-scores** for the positive class remained modest (0.32 - 0.37) across all models, reflecting the class imbalance and the trade-off between precision and recall.
*   **ROC AUC** values were highest for Logistic Regression (0.80) and Decision Tree (0.79), indicating better discriminative power overall.
*   **AUPRC** (Area Under the Precision-Recall Curve), which is more informative for imbalanced datasets, showed the Decision Tree with a slight edge (0.41).

### Recommendation for Improving the Bank's Campaign

Given the business objective of optimizing marketing campaigns by identifying potential subscribers, a balance between maximizing identified subscribers (high recall) and minimizing wasted efforts on non-subscribers (high precision) is crucial.

The **Tuned Decision Tree model** (with `max_depth=5`, `min_samples_leaf=20`) is recommended as the most promising starting point among the evaluated models.

**Reasons for Recommendation:**

*   **Balanced Performance:** It offers a competitive F1-score (0.36), relatively high precision (0.66), and a decent recall (0.25). Critically, it achieved the highest AUPRC (0.41), indicating better overall performance in identifying the minority class in an imbalanced setting.
*   **Interpretability:** Decision Trees are inherently more interpretable than many other models. This interpretability can provide valuable insights into the characteristics of clients likely to subscribe, which can directly inform and refine future marketing strategies and messaging.

**Further Considerations for Improvement:**

While the Decision Tree is a good starting point, the overall low recall for the 'yes' class suggests that further strategies for handling class imbalance (e.g., using techniques like SMOTE for oversampling the minority class, or exploring more advanced ensemble methods like Gradient Boosting or XGBoost) should be investigated to significantly improve the identification of potential subscribers.
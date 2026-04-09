Bank Marketing Campaign Classifier Comparison

Business Problem Statement : 

Portuguese banking institution campaigns with direct marketing based on phone calls and need to predict if the client will subscribe for a term deposit or not. The direct marketing campaigns has contacted the same client more than once in order to access if the client will subscribe to bank term deposit 
This project aims to compare the performance of various classification algorithms (K-Nearest Neighbors, Logistic Regression, Decision Trees, and Support Vector Machines) on a bank marketing dataset. The primary goal is to predict whether a client will subscribe to a term deposit, thereby optimizing future marketing campaigns for a Portuguese banking institution.

Dataset
The dataset is sourced from the UCI Machine Learning repository link and details the results of multiple marketing campaigns. The data contains both client demographics and attributes related to marketing contact and socio-economic factors.

Key Data Characteristics:
Target Variable (y): Whether the client subscribed to a term deposit ('yes' or 'no').
Class Imbalance: The dataset is highly imbalanced, with approximately 88.73% of clients not subscribing ('no') and 11.27% subscribing ('yes').
Features: Includes numerical (e.g., age, campaign, emp.var.rate) and categorical (e.g., job, marital, education) attributes.
Business Objective
To predict whether a client will subscribe to a term deposit. This predictive model can help the banking institution optimize its marketing campaigns by identifying potential customers more likely to subscribe, increasing efficiency, and reducing costs.

Data Preparation and Preprocessing
Data Loading: The bank-additional-full.csv file was loaded into a pandas DataFrame.
Duplicate Removal: 12 duplicate rows were identified and removed.
Feature Engineering:
The 'duration' column was dropped as it is not known before a call and would lead to data leakage.
The target variable 'y' was converted to numerical format (0 for 'no', 1 for 'yes').
Feature Scaling & Encoding:
Numerical features were scaled using StandardScaler.
Categorical features were one-hot encoded using OneHotEncoder (handling 'unknown' categories).
Train/Test Split: The processed data was split into 70% training and 30% testing sets, stratified by the target variable (y) to maintain class distribution.
Model Development and Evaluation
Baseline Model
A baseline accuracy of 0.8873 was established by always predicting the majority class ('no' subscription).

Initial Model Comparison (Default Settings)
Four classification models were trained and evaluated using their default parameters:

Model	Train Time	Train Accuracy	Test Accuracy
Logistic Regression	0.3061s	0.9006	0.8990
K-Nearest Neighbors	0.0033s	0.9134	0.8930
Decision Tree	0.3030s	0.9962	0.8415
Support Vector Machine	135.5017s	0.9054	0.9007
All models outperformed the baseline.
The Decision Tree showed significant overfitting (high training, low testing accuracy).
SVM achieved the highest test accuracy but was significantly slower to train.
Hyperparameter Tuning (Optimizing for F1-score)
Given the class imbalance, hyperparameter tuning focused on optimizing the F1-score for each model using GridSearchCV.

Logistic Regression:

Best Parameters: {'C': 1, 'solver': 'liblinear'}
Cross-validation F1-score: 0.3420
Test F1-score (positive class): 0.32
K-Nearest Neighbors:

Best Parameters: {'n_neighbors': 7}
Cross-validation F1-score: 0.3727
Test F1-score (positive class): 0.37
Decision Tree:

Best Parameters: {'max_depth': 5, 'min_samples_leaf': 20}
Cross-validation F1-score: 0.3765
Test F1-score (positive class): 0.36
Support Vector Machine (Optimized):

To reduce training time, the parameter grid was reduced to {'C': [1, 10], 'kernel': ['linear']}.
Best Parameters: {'C': 1, 'kernel': 'linear'}
Cross-validation F1-score: 0.3540
Test F1-score (positive class): 0.31
Visualizations
Confusion Matrices: Generated for all tuned models to provide a detailed view of true positives, true negatives, false positives, and false negatives.
Receiver Operating Characteristic (ROC) Curves: A combined ROC plot was generated for all tuned models, allowing for a visual comparison of their performance across different classification thresholds.
Conclusion and Future Work
While hyperparameter tuning improved model performance compared to default settings, the F1-scores for the minority class ('yes' subscription) remain relatively low across all models (ranging from 0.31 to 0.37). This indicates that the models still struggle to effectively identify potential subscribers due to the inherent class imbalance.

Potential Future Improvements:
Advanced Imbalance Handling: Implement techniques like SMOTE (Synthetic Minority Over-sampling Technique) to generate synthetic samples of the minority class, or adjust class weights within the models to give more importance to the minority class during training.
Feature Engineering: Explore creating new features or transforming existing ones to better capture predictive patterns.
More Complex Models: Investigate ensemble methods (e.g., Random Forest, Gradient Boosting) or neural networks, which might be better suited for complex patterns in imbalanced data.
Further Hyperparameter Tuning: Expand the search space for hyperparameter tuning or use more advanced optimization techniques like Bayesian Optimization.
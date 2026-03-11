# Bank-Marketing-Subscription-Prediction
## 1. Project Overview
This project focuses on predicting if a client will subscribe to a term deposit based on the Bank Marketing Dataset from the UCI Machine Learning Repository .

Objective: Perform exhaustive Feature Selection analysis to identify the most predictive variables, optimize model performance, and reduce dimensionality. 

By comparing Filter and Wrapper approaches, a Test F1-Score of 89.04% was achieved using only 8 features.



## 2. Experiment Setup & Methodology
Three distinct feature selection approaches were evaluated to handle the mix of categorical and continuous variables in the dataset:

A. Filter Methods (Statistical Strength)
Since the dataset contains both types of data, I bifurcated the analysis:

Categorical Features: Evaluated using Information Gain (Mutual Information) and Chi-Squared tests.

Continuous Features: Evaluated using ANOVA (F-test).

Results: Combining Information Gain and ANOVA yielded a streamlined 5-feature model with an 88.93% F1-score.

B. Wrapper Methods (Model-Based)
Sequential Feature Selection (SFS) was used to find the optimal feature subset by training the model iteratively.

Forward Selection: Identified the top 8 features, resulting in the highest overall performance.

Backward Elimination: Slightly less efficient but confirmed the importance of the core features.

C. Dimensionality Reduction (Excluded)
Note: PCA and Factor Analysis were intentionally excluded as they are mathematically unsuitable for categorical features without specific encoding transformations that preserve variance structure.


## 3. Key Insights
Duration is King: Across all methods, duration (length of the last contact) remained the most significant predictor.

Success of SFS: The Forward Selection method found that including age, job, and marital status alongside contact data provided the best generalization on unseen data.

Efficiency: Near-peak performance was achieved using only 5 features (Info Gain + ANOVA), which would significantly reduce computational overhead in a production environment.


## 4. Technical Stack
Language: Python

Libraries: Pandas, Scikit-learn, MLxtend (for SFS)

Model: Decision Tree Classifier (Entropy-based, tuned for depth and leaf samples)

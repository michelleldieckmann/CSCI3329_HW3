CSCI 3329 - Homework 3.
Name: MichelLe Lopez Dieckmann
SID: 20410585

1. DATASET 
The dataset was: 
Breast Cancer Wisconsin (Diagnostic) 
Samples : 569 
Features: 30
Classes: 2 (Malignant and Benign)

2. PREPROCESSING

Used the StandardScaler
Target variable: Diagnosis (Malignant = 1, Benign = 0)

3. PART 2. 

Algorithm       Mean Accuracy       STD
Linear Classifier   0.9646          0.0249
Logistic Regression 0.9782          0.0198
KNN                 0.9680          0.0237
Gaussian NB         0.9332          0.0333
Neural Network      0.9726          0.0207

Discussion:
The part that best performed was Logistic regression and the one which performed the worst was Gaussian Naive Bayes, this is likely due to not having independent features. KNN and Neural Network both had similar results and were stable. 

4. PART 3

I used the forward selection, with each model having 5 features. 

Algorithm           Mean Accuracy            STD
Linear Classifier          0.9666            0.0130
Logistic Regression        0.9754            0.0102
KNN                        0.9737            0.0111
Gaussian NB                0.9648            0.0057
Neural Network             0.9789            0.0089

Discussion:
Feature selection improved most models and also reduced the variables. The one that improved the most was Gaussian NB, this shows that removing irrelevant features helps with the its independence assumption. Meanwhile Neural Network had the best accuracy after feature selection.

5. COMPARISON BETWEEN THE TWO [PART 2 VS PART 3]
Gaussian NB had the biggest impovement due to removing correlated features such as perimeter and area.
Neural Network also had a slight improvement, this is due to having fewer features which converged more reliably.
Logistic Regression on the other hand, had a slight decrease, this is because LR handles redundant features well through regularization, so removing features slightly reduced available information.
KNN also improved due to reducing from 30 to 5 features.
Linear Classifier had minimal change.

6. REPRODUCIBILITY
Python version: 3.14
Libraries: scikit-learn, pandas, numpy
random_state = 42 used for all models

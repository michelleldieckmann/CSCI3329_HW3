from sklearn.feature_selection import SequentialFeatureSelector
import numpy as np
from ucimlrepo import fetch_ucirepo
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RepeatedKFold
from sklearn.model_selection import cross_val_score

breast_cancer_wisconsin_diagnostic = fetch_ucirepo(id=17)

X = breast_cancer_wisconsin_diagnostic.data.features

y = breast_cancer_wisconsin_diagnostic.data.targets

print("Metadata")

print(breast_cancer_wisconsin_diagnostic.metadata)

print("Variables")

print(breast_cancer_wisconsin_diagnostic.variables)

X = X.dropna()
y = y.loc[X.index]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

models = {
    "Linear dlassifier": Perceptron(max_iter=1000, random_state=42),
    "Logistic regression": LogisticRegression(max_iter=1000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Gaussian NB": GaussianNB(),
    "Neural network": MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=42)
}

rkf = RepeatedKFold(n_splits=10, n_repeats=100, random_state=42)

results = {}

for name, model in models.items():
    scores = cross_val_score(
        model,
        X_scaled,
        y.values.ravel(),
        cv=rkf,
        scoring="accuracy",
        n_jobs=-1
    )
    results[name] = (scores.mean(), scores.std())
    print(name)
    print("Mean Accu:", scores.mean())
    print("Std:", scores.std())
    print()
    
print("Feature selection results")

print()

feature_names = X.columns

for name, model in models.items():

    sfs = SequentialFeatureSelector(
        model,
        n_features_to_select=5,
        direction="forward",
        scoring="accuracy",
        cv=5,
        n_jobs=-1
    )

    sfs.fit(X_scaled, y.values.ravel())

    selected_features = feature_names[sfs.get_support()]

    X_selected = X_scaled[:, sfs.get_support()]

    scores = cross_val_score(
        model,
        X_selected,
        y.values.ravel(),
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    print(name)
    print("Selected features:")
    print(list(selected_features))
    print("Mean Acc:", scores.mean())
    print("Std:", scores.std())
    print()
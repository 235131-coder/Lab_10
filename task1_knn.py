import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance"]
categorical = ["job", "housing"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
])

knn = Pipeline(
    [("prepare", preprocessing), ("model", KNeighborsClassifier(n_neighbors=3))]
)

knn.fit(X_train, y_train)
pred = knn.predict(X_test)
prob = knn.predict_proba(X_test)[:, 1]

output = f"""Dataset rows: {len(df)}
Train/test rows: {len(X_train)} / {len(X_test)}
Confusion matrix:
{confusion_matrix(y_test, pred)}
Precision: {round(precision_score(y_test, pred, zero_division=0), 3)}
Recall: {round(recall_score(y_test, pred, zero_division=0), 3)}
F1-score: {round(f1_score(y_test, pred, zero_division=0), 3)}
ROC-AUC: {round(roc_auc_score(y_test, prob), 3)}

Explanation:
False Positive (FP): The model predicts a client will subscribe to a term deposit, but they actually do not (wasting marketing call resources).
False Negative (FN): The model predicts a client will not subscribe, but they actually would have (missing a potential customer).
"""

print(output)
with open("task1_results.txt", "w") as f:
  f.write(output)
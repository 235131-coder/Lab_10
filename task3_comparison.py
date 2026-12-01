import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
])

candidates = [
    ("KNN (n_neighbors=3)", KNeighborsClassifier(n_neighbors=3)),
    ("KNN (n_neighbors=5)", KNeighborsClassifier(n_neighbors=5)),
    ("KNN (n_neighbors=9)", KNeighborsClassifier(n_neighbors=9)),
    ("Decision Tree (max_depth=3)", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("Decision Tree (max_depth=5)", DecisionTreeClassifier(max_depth=5, random_state=42)),
    ("Decision Tree (max_depth=8)", DecisionTreeClassifier(max_depth=8, random_state=42)),
]

lines = ["Candidate Models Validation F1-Scores:"]
best_score = -1
best_name = ""
best_pipeline = None

for name, clf in candidates:
  pipe = Pipeline([("prepare", preprocessing), ("model", clf)])
  pipe.fit(X_train, y_train)
  val_pred = pipe.predict(X_val)
  val_f1 = round(f1_score(y_val, val_pred, zero_division=0), 3)
  lines.append(f"- {name}: {val_f1}")

  if val_f1 > best_score:
    best_score = val_f1
    best_name = name
    best_pipeline = pipe

test_pred = best_pipeline.predict(X_test)
test_prob = best_pipeline.predict_proba(X_test)[:, 1]

lines.append(f"\nChosen Classifier: {best_name} (Validation F1: {best_score})")
lines.append("\nFinal Test Evaluation:")
lines.append(f"Confusion matrix:\n{confusion_matrix(y_test, test_pred)}")
lines.append(
    f"Precision: {round(precision_score(y_test, test_pred, zero_division=0), 3)}"
)
lines.append(
    f"Recall: {round(recall_score(y_test, test_pred, zero_division=0), 3)}"
)
lines.append(f"F1-score: {round(f1_score(y_test, test_pred, zero_division=0), 3)}")
lines.append(f"ROC-AUC: {round(roc_auc_score(y_test, test_prob), 3)}")
lines.append(
    "\nConclusion:\nBecause the dataset is imbalanced with far fewer 'yes'"
    " cases, the model tends to have a high number of false negatives, resulting"
    " in low recall. This means many actual potential subscribers are missed by"
    " the classifier. Improving recall would require handling class imbalance or"
    " tuning decision thresholds."
)

output = "\n".join(lines)
print(output)
with open("task3_results.txt", "w") as f:
  f.write(output)
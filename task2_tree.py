import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("bank.csv", sep=";")
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
])

results = {}
lines = []

for depth in [4, 8]:
  tree = Pipeline([
      ("prepare", preprocessing),
      ("model", DecisionTreeClassifier(max_depth=depth, random_state=42)),
  ])
  tree.fit(X_train, y_train)
  pred = tree.predict(X_test)
  prob = tree.predict_proba(X_test)[:, 1]

  f1 = round(f1_score(y_test, pred, zero_division=0), 3)
  auc = round(roc_auc_score(y_test, prob), 3)
  results[depth] = (f1, auc)

  lines.append(f"--- Depth {depth} ---")
  lines.append(f"Confusion matrix:\n{confusion_matrix(y_test, pred)}")
  lines.append(
      f"Precision: {round(precision_score(y_test, pred, zero_division=0), 3)}"
  )
  lines.append(
      f"Recall: {round(recall_score(y_test, pred, zero_division=0), 3)}"
  )
  lines.append(f"F1-score: {f1}")
  lines.append(f"ROC-AUC: {auc}\n")

better_depth = 4 if results[4][0] >= results[8][0] else 8
lines.append("Comparison:")
lines.append("depth | F1-score | ROC-AUC")
lines.append(f"4     | {results[4][0]}    | {results[4][1]}")
lines.append(f"8     | {results[8][0]}    | {results[8][1]}")
lines.append(f"\nDepth {better_depth} has the better test F1-score.")

output = "\n".join(lines)
print(output)
with open("task2_results.txt", "w") as f:
  f.write(output)
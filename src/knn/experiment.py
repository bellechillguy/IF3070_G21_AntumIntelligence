import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from src.knn.knn import KNNClassifier

def evaluate(model, x, y):
    x_val = np.array(x)
    y_val = np.array(y)
    prediction = model.predict(x_val)
    probability = model.predict_prob(x_val)
    roc_auc = np.nan
    if len(np.unique(y_val)) == 2:
        roc_auc = roc_auc_score(y_val, probability)

    return {
        "accuracy":  accuracy_score(y_val, prediction),
        "precision": precision_score(y_val, prediction),
        "recall": recall_score(y_val, prediction),
        "f1": f1_score(y_val, prediction),
        "roc_auc": roc_auc
    }

def tuning(x_train, y_train, x_val, y_val, k_list=(1,3,5,7,9,11), metrics=("euclidean", "manhattan"), scoring="roc_auc"):
    result = []
    best_score = -999
    best_model = None
    best_parameter = None

    for k in k_list:
        for m in metrics:
            model = KNNClassifier(k=k, metric=m)
            model.fit(x_train, y_train)

            evals = evaluate(model, x_val, y_val)

            r = {"k": k, "metric": m}
            r.update(evals)
            result.append(r)

            score = evals[scoring]
            if score > best_score:
                best_score = score
                best_model = model
                best_parameter = {"k": k, "metric": m}

    result = pd.DataFrame(result).sort_values(by=scoring, ascending=False).reset_index(drop=True)

    return best_model, best_parameter, result

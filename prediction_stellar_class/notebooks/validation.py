import numpy as np, pandas as pd
import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, balanced_accuracy_score

def k_fold_split(y, k_fold=5, random_state=42):
    '''with stratification'''
    np.random.seed(random_state)
    unique_classes = np.unique(y)
    
    per_class_indices = []
    for cls in unique_classes:
        cls_indices = np.where(y == cls)[0]
        np.random.shuffle(cls_indices)

        per_class_indices.append(np.array_split(cls_indices, k_fold))

    return [
        np.concatenate([cls_folds[i] for cls_folds in per_class_indices]).tolist()
        for i in range(k_fold)
    ]

def cross_validation(model, X, y, k_folds=5, metric='balanced_accuracy'):
    folds = k_fold_split(y, k_fold=k_folds)
    mem = []

    for fold in tqdm.tqdm(folds):
        test_indices = fold
        train_indices = y.index.difference(test_indices)

        X_train, y_train = X.iloc[train_indices], y.iloc[train_indices]
        X_val, y_val = X.iloc[test_indices], y.iloc[test_indices]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        if metric == 'balanced_accuracy':
            mem.append(balanced_accuracy_score(y_true=y_val, y_pred=y_pred))
        elif metric == 'precision':
            mem.append(precision_score(y_true=y_val, y_pred=y_pred, average='macro'))
        elif metric == 'recall':
            mem.append(recall_score(y_true=y_val, y_pred=y_pred, average='macro'))
        elif metric == 'f1':
            mem.append(f1_score(y_true=y_val, y_pred=y_pred, average='macro'))
        else:
            raise ValueError("Unsupported metric")
        
    return np.mean(mem)
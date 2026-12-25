"""تکرار آزمایش روی ۱۰ تقسیم مختلف داده (جدول ۳ در README)"""
import contextlib
import io

import numpy as np

from aco_feature_selection import (ACOFeatureSelector, accuracy_score,
                                   load_breast_cancer, make_model, train_test_split)

X, y = load_breast_cancer(return_X_y=True)
results = []
for seed in range(10):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed)
    with contextlib.redirect_stdout(io.StringIO()):
        mask = ACOFeatureSelector(seed=seed).fit(X_tr, y_tr).best_mask_
    full = accuracy_score(y_te, make_model().fit(X_tr, y_tr).predict(X_te))
    sub = accuracy_score(y_te, make_model().fit(X_tr[:, mask], y_tr).predict(X_te[:, mask]))
    results.append((full, sub, mask.sum()))
    print(f"seed={seed} | all={full:.4f} | aco={sub:.4f} | features={mask.sum()}")

r = np.array(results)
print("mean:", r.mean(axis=0))
print("std :", r.std(axis=0, ddof=1))

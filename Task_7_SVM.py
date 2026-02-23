
# ==========================================================
# Task 7: Support Vector Machines (SVM)
# Objective:
# - Linear and Non-Linear Classification using SVM
# - Hyperparameter tuning
# - Cross-validation
# - Decision boundary visualization
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

# ============================
# LOAD DATASET
# ============================
data = datasets.load_breast_cancer()
X = data.data
y = data.target

# ============================
# TRAIN TEST SPLIT
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================
# FEATURE SCALING (IMPORTANT FOR SVM)
# ============================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================
# LINEAR SVM
# ============================
svm_linear = SVC(kernel='linear', C=1)
svm_linear.fit(X_train, y_train)

y_pred_linear = svm_linear.predict(X_test)
print("Linear SVM Accuracy:", accuracy_score(y_test, y_pred_linear))

# ============================
# RBF SVM
# ============================
svm_rbf = SVC(kernel='rbf', C=1, gamma='scale')
svm_rbf.fit(X_train, y_train)

y_pred_rbf = svm_rbf.predict(X_test)
print("RBF SVM Accuracy:", accuracy_score(y_test, y_pred_rbf))

# ============================
# HYPERPARAMETER TUNING
# ============================
param_grid = {
    'C': [0.1, 1, 10],
    'gamma': [0.01, 0.1, 1],
    'kernel': ['rbf']
}

grid = GridSearchCV(SVC(), param_grid, cv=5)
grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
print("Best Cross-Validation Score:", grid.best_score_)

# ============================
# CROSS VALIDATION
# ============================
cv_scores = cross_val_score(SVC(kernel='linear', C=1), X, y, cv=5)
print("Cross Validation Scores:", cv_scores)
print("Mean CV Score:", cv_scores.mean())

# ============================
# VISUALIZATION USING PCA (2D)
# ============================
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

svm_vis = SVC(kernel='rbf', C=1, gamma='scale')
svm_vis.fit(X_reduced, y)

x_min, x_max = X_reduced[:, 0].min() - 1, X_reduced[:, 0].max() + 1
y_min, y_max = X_reduced[:, 1].min() - 1, X_reduced[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

Z = svm_vis.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.8)
plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=y)
plt.title("SVM Decision Boundary (RBF Kernel)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.show()

# ============================
# INTERVIEW QUESTIONS (THEORY)
# ============================

# 1. What is a support vector?
#    Data points closest to the decision boundary that define the margin.

# 2. What does C do?
#    Controls trade-off between margin width and classification error.

# 3. What are kernels?
#    Functions that transform data into higher dimensions (Linear, RBF, Polynomial).

# 4. Linear vs RBF?
#    Linear: Straight decision boundary.
#    RBF: Non-linear curved boundary.

# 5. Advantages of SVM?
#    Works well in high dimensions and small datasets.

# 6. Can SVM be used for regression?
#    Yes, using SVR.

# 7. What if data is not linearly separable?
#    Use soft margin (C) or non-linear kernel.

# 8. How is overfitting handled?
#    By tuning C and gamma using cross-validation.

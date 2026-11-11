import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import random

def _compute_weighted_intervals(model, X_cal, Y_cal, X_test, alpha, w_cal, w_test):
    y_pred_cal = model.predict(X_cal)
    scores_cal = np.abs(Y_cal - y_pred_cal)
    y_pred_test = model.predict(X_test)
    
    lower_bounds = []
    upper_bounds = []
    avg_width = 0
    
    # Compute Weighted Quantile for EACH test point
    for i in range(len(X_test)):
        weight_new = w_test[i]
        
        # Probabilities p_i = w(X_i) / (sum(w_cal) + w(x_new))
        total_weight_sum = np.sum(w_cal) + weight_new
        probs = np.append(w_cal, weight_new) / total_weight_sum
        
        # Values: Calibration scores + Infinity
        values = np.append(scores_cal, np.inf)
        
        # Sort and find quantile
        sort_idx = np.argsort(values)
        sorted_probs = probs[sort_idx]
        cum_probs = np.cumsum(sorted_probs)
        
        q_idx = np.searchsorted(cum_probs, 1 - alpha)
        q_weighted = values[sort_idx][q_idx]
        
        lower_bounds.append(y_pred_test[i] - q_weighted)
        upper_bounds.append(y_pred_test[i] + q_weighted)
        avg_width += (2 * q_weighted)

    return np.array(lower_bounds), np.array(upper_bounds), avg_width / len(X_test)

# --- Method 2: Logistic Regression Weights ---
def weighted_split_conformal_inference_logistic(model, X_cal, Y_cal, X_test, alpha, clip_epsilon=0.01):
    X_combined = np.vstack([X_cal, X_test])
    y_combined = np.hstack([np.zeros(len(X_cal)), np.ones(len(X_test))])
    
    clf = LogisticRegression(solver='liblinear')
    clf.fit(X_combined, y_combined)
    
    probs_cal = clf.predict_proba(X_cal)[:, 1]
    probs_test = clf.predict_proba(X_test)[:, 1]
    
    probs_cal = np.clip(probs_cal, clip_epsilon, 1 - clip_epsilon)
    probs_test = np.clip(probs_test, clip_epsilon, 1 - clip_epsilon)
    
    w_cal = probs_cal / (1 - probs_cal)
    w_test = probs_test / (1 - probs_test)
    
    return _compute_weighted_intervals(model, X_cal, Y_cal, X_test, alpha, w_cal, w_test)

# --- Method 3: Random Forest Weights ---
def weighted_split_conformal_inference_random_forest(
    model,
    X_cal,
    Y_cal,
    X_test,
    alpha,
    clip_epsilon=0.01,
    random_state=42,
    n_estimators=100,
    min_samples_leaf=10,
):
    X_combined = np.vstack([X_cal, X_test])
    y_combined = np.hstack([np.zeros(len(X_cal)), np.ones(len(X_test))])
    
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    clf.fit(X_combined, y_combined)
    
    probs_cal = clf.predict_proba(X_cal)[:, 1]
    probs_test = clf.predict_proba(X_test)[:, 1]
    
    probs_cal = np.clip(probs_cal, clip_epsilon, 1 - clip_epsilon)
    probs_test = np.clip(probs_test, clip_epsilon, 1 - clip_epsilon)
    
    w_cal = probs_cal / (1 - probs_cal)
    w_test = probs_test / (1 - probs_test)
    
    return _compute_weighted_intervals(model, X_cal, Y_cal, X_test, alpha, w_cal, w_test)

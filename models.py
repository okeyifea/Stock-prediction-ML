import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
from features import FEATURE_COLS

STOP_ATR_MULTIPLIER = 1.5
TARGET_ATR_MULTIPLIER = 3.0
THRESHOLD_GRID = np.arange(0.35, 0.66, 0.01)
SIGNAL_BUFFER = 0.03


def get_models(n_est):
    return {
        "Logistic Regression": LogisticRegression(C=0.1, max_iter=1000, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=10, weights="distance"),
        "Random Forest": RandomForestClassifier(n_estimators=n_est, max_depth=6, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=n_est, learning_rate=0.05, max_depth=4, random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=n_est, learning_rate=0.5, random_state=42),
        "XGBoost": xgb.XGBClassifier(n_estimators=n_est, learning_rate=0.05, max_depth=4, subsample=0.8, eval_metric="logloss", verbosity=0, random_state=42),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
    }


def optimize_threshold(y_true, probas):
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in THRESHOLD_GRID:
        preds = (probas >= threshold).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold, best_f1


def train_models(df, n_splits, n_est, selected_models):
    X = df[FEATURE_COLS].values
    y = df["target"].astype(int).values
    tscv = TimeSeriesSplit(n_splits=n_splits)
    models = {k: v for k, v in get_models(n_est).items() if k in selected_models}

    all_true = []
    all_preds = {name: [] for name in models}
    all_probas = {name: [] for name in models}
    thresholds = {}

    progress = st.progress(0, text="Training models...")
    total_fits = len(models) * n_splits

    for fold_i, (tr_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)
        all_true.extend(y_val.tolist())

        for m_i, (name, model) in enumerate(models.items()):
            model.fit(X_tr_sc, y_tr)
            probas = model.predict_proba(X_val_sc)[:, 1]
            all_probas[name].extend(probas.tolist())
            done = fold_i * len(models) + m_i + 1
            progress.progress(done / total_fits, text=f"Fold {fold_i+1}/{n_splits} — {name}")

    progress.empty()

    y_true = np.array(all_true)
    records = []
    for name, probas in all_probas.items():
        prob_up = np.array(probas)
        best_threshold, tuned_f1 = optimize_threshold(y_true, prob_up)
        yp = (prob_up >= best_threshold).astype(int)
        thresholds[name] = best_threshold
        all_preds[name] = yp
        records.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_true, yp), 4),
            "Precision": round(precision_score(y_true, yp, zero_division=0), 4),
            "Recall": round(recall_score(y_true, yp, zero_division=0), 4),
            "F1 Score": round(tuned_f1, 4),
            "ROC-AUC": round(roc_auc_score(y_true, prob_up), 4),
            "Threshold": round(best_threshold, 2),
            "_preds": yp,
            "_probas": prob_up,
        })

    results = pd.DataFrame(records).sort_values("F1 Score", ascending=False).reset_index(drop=True)
    return results, y_true, all_preds, thresholds


def generate_swing_signal(df, model_name, n_est, decision_threshold):
    if len(df) < 2:
        return None

    train_df = df.iloc[:-1].copy()
    latest_row = df.iloc[[-1]].copy()

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df["target"].astype(int).values
    X_latest = latest_row[FEATURE_COLS].values

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_latest_sc = scaler.transform(X_latest)

    model = get_models(n_est)[model_name]
    model.fit(X_train_sc, y_train)

    prob_up = float(model.predict_proba(X_latest_sc)[0][1])
    prob_down = 1.0 - prob_up
    predicted_class = int(prob_up >= decision_threshold)
    last_close = float(latest_row["close"].iloc[0])
    atr_value = float(latest_row["atr"].iloc[0])

    buy_threshold = min(decision_threshold + SIGNAL_BUFFER, 0.95)
    sell_threshold = max(decision_threshold - SIGNAL_BUFFER, 0.05)

    if prob_up >= buy_threshold:
        signal = "BUY"
    elif prob_up <= sell_threshold:
        signal = "SELL"
    else:
        signal = "HOLD"

    expected_move_pct = abs(prob_up - decision_threshold) * 100
    entry_price = last_close

    if signal == "BUY":
        stop_loss = entry_price - (atr_value * STOP_ATR_MULTIPLIER)
        take_profit = entry_price + (atr_value * TARGET_ATR_MULTIPLIER)
    elif signal == "SELL":
        stop_loss = entry_price + (atr_value * STOP_ATR_MULTIPLIER)
        take_profit = entry_price - (atr_value * TARGET_ATR_MULTIPLIER)
    else:
        stop_loss = entry_price - atr_value
        take_profit = entry_price + atr_value

    risk = abs(entry_price - stop_loss)
    reward = abs(take_profit - entry_price)
    risk_reward_ratio = reward / risk if risk > 0 else np.nan

    return {
        "signal": signal,
        "model": model_name,
        "prediction": "UP" if predicted_class == 1 else "DOWN",
        "prob_up": prob_up,
        "prob_down": prob_down,
        "confidence": max(prob_up, prob_down),
        "decision_threshold": decision_threshold,
        "buy_threshold": buy_threshold,
        "sell_threshold": sell_threshold,
        "expected_move_pct": expected_move_pct,
        "last_close": last_close,
        "entry_price": entry_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "atr": atr_value,
        "risk_reward_ratio": risk_reward_ratio,
        "signal_date": latest_row["date"].iloc[0],
    }

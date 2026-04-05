# 🔮 Churn Prediction — Hackathon Submission

> Predicting voluntary and involuntary user churn using behavioral time-series features and CatBoost.

---

## 🏆 Result

| Metric | Score |
|---|---|
| Weighted F1 (blind test) | **0.4733** |
| Problem type | 3-class multiclass |
| Model | CatBoost Classifier |
| Team rating | In Top 15 / 60 entries|

---

## 🎯 Problem Framing

We treated churn as a **three-class classification problem**:

| Class | Description |
|---|---|
| `not_churned` | User remained active |
| `vol_churn` | User left voluntarily |
| `invol_churn` | User was churned involuntarily (e.g. payment failure) |

---

## 🛠️ Pipeline Overview

```
Raw Tables
    │
    ▼
Feature Engineering (per user)
    │
    ▼
User-Level Mega Table (one row per user)
    │
    ▼
CatBoost Multiclass Classifier
    │
    ▼
SHAP Explainability + Intervention Mapping
```

---

## 🔧 Feature Engineering

We pulled data from multiple tables and merged everything into a single user-level dataset. Key feature groups:

### 📋 Core Features
- **Transactions** — success/failure counts, failure rates, 3DS friction, country mismatch indicators
- **Purchases** — count, total & average spend, purchase type breakdown, first/last purchase type
- **Subscription** — plan, country, cohort, subscription start date parts

### ⏱️ Time-Aware Engagement Features *(most impactful)*
The biggest signal came from **what users did in their first 14 days**:

- Daily generation counts (`gen_day_1` → `gen_day_14`)
- Week 1 vs. Week 2 activity comparison
- Activity decay trajectory
- Number of active days & last active day
- Retry patterns and session intensity
- NSFW, failed, and completed generation trends

> A user who spikes on Day 1 and disappears looks very different from one who stays steady — total counts alone miss this entirely.

---

## 🤖 Model & Validation

- **Model:** CatBoost multiclass classifier — handles categoricals natively, robust on messy tabular data
- **Validation:** Out-of-time split (trained on earlier cohorts, validated on a later month) to match real test conditions
- **Tuning:** Optuna for hyperparameter search (learning rate, depth, regularization, class weights, etc.)
- **Missing values:** Numeric → `0` (absence of activity), Categorical → `"missing"` (so the model can learn from gaps)
- **Skewed features:** `log1p`-transformed heavy-tailed generation volume columns

---

## 💡 Explainability

We used **SHAP** to make predictions interpretable — both globally (feature importance) and locally (per-user explanations). Raw feature contributions were mapped into business-friendly **reason buckets**:

| Bucket | Example Signal | Intervention |
|---|---|---|
| 📉 Engagement drop-off | Activity decay after Day 3 | Reactivation nudge, onboarding follow-up |
| 💳 Payment friction | High failure rate, 3DS flags | Retry logic, payment method prompts |
| ⚙️ Technical / quality friction | High failed generation rate | Support outreach, quality improvements |
| 🔀 Product mismatch | Low NSFW + wrong plan type | Plan recommendation, feature education |
| 💸 Low value realization | Low spend, few generations | Usage tips, feature discovery campaigns |

---

## 📁 Stack

`CatBoost` · `Optuna` · `SHAP` · `pandas` · `scikit-learn`

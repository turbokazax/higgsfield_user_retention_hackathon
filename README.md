# The Retention Architect · HackNU 2026

**Top 15 of 60 teams on the Higgsfield AI track.** We used the first 14 days of activity to predict what would happen at the end of a subscriber's first month. Our CatBoost model scored **0.4733 weighted F1** on a blind test set of **7,000 users**.

A customer who cancels and a customer whose card is declined both disappear from the next month's revenue. They need different responses. We trained one classifier to distinguish retention (`not_churned`), voluntary cancellation (`vol_churn`) and involuntary churn (`invol_churn`).

## Why the timing of activity mattered

Two subscribers can generate 100 items each. One runs all 100 generations on the first day and never comes back. The other keeps returning through day 14. A single count makes them look identical.

We joined six event tables into **217 features for 90,000 users**. Daily generation counts, week-to-week changes, the last active day, retries and failure rates captured how usage evolved. We also tracked transactions, purchase amounts, plan type, country and payment friction, including 3-D Secure checks.

## Validation and blind test

We trained on August–October sign-ups and held out November sign-ups. We ran **50 Optuna trials** to tune CatBoost, including learning rate, depth, regularization and class weights.

| Evaluation | Weighted F1 |
| --- | ---: |
| November holdout, first feature set | 0.5236 |
| November holdout, fourth iteration | 0.5355 |
| Blind test, 7,000 users | 0.4733 |

Adding time-aware features accounted for most of the holdout gain. Removing calendar features lowered validation F1 by 0.0009. Removing payment proxies in a separate run lowered it by 0.0013. These checks measure sensitivity to the two feature groups. Other features can still encode similar information.

The blind score was 0.0622 below the final holdout score. The test cohort had a different class distribution, so the two scores describe different populations.

## From predictions to interventions

We used SHAP to inspect global feature importance and explain individual predictions. We grouped the signals into five categories to suggest interventions worth testing.

| Signal | Possible explanation | Follow-up to test |
| --- | --- | --- |
| Sharp drop in activity | Disengagement | Offer an onboarding walkthrough |
| Repeated payment failures | Payment friction | Prompt a payment method update |
| High generation failure rate | Technical or quality issues | Offer targeted support |
| Usage patterns poorly matched to a plan | Product mismatch | Recommend a more suitable plan |
| Little spend or generation activity | Limited value so far | Surface relevant features |

These are hypotheses about user behavior. The reported scores measure classification performance. Establishing an intervention’s effect would require a separate experiment.

## Notebook guide

| Notebook | Purpose |
| --- | --- |
| [Build test features](build_test_mega_v4.ipynb) | Aggregate the test events and align the columns with the training table. |
| [Train and validate](catboost_v4.ipynb) | Inspect the time split, CatBoost parameters and Optuna search. |
| [Without calendar variables](catboost_no_calendar.ipynb) · [Without payment proxies](catboost_no_payment_proxies.ipynb) | Compare each feature removal against the full model. |
| [SHAP analysis](catboost_v4_with_shap.ipynb) | Inspect feature contributions and individual predictions. |
| [Final submission](catboost_v4_final_submission.ipynb) | Follow the final fit and prediction export. |

The notebooks use Python, pandas, scikit-learn, CatBoost, Optuna and SHAP. They expect the competition CSVs and locally configured paths. Review those paths and the feature schema before running them. Numeric activity gaps are generally filled with zero, categorical gaps with `missing`, and selected heavy-tailed counts use `log1p`.

# Toronto Traffic Collision Fatality Prediction

**Kaggle class competition: 1st place** · Lambton College

Predicts whether a police-reported collision in Toronto (2006–2022) was **fatal or non-fatal**.

---

## Data

| | Rows | Columns |
|---|---|---|
| Train (`train.csv`) | 15,000 | 54 (including target `ACCLASS`) |
| Kaggle test (`test.csv`) | 3,956 | 53 |

Each row is **one person involved** in a collision, so one collision can have several rows. About **13.5% of rows are fatal**. That means a model that always guesses "non-fatal" already scores about **86.5% accuracy**, so accuracy alone is a weak measure here.

## Approach

1. **Cleaning.** Dropped IDs, dates and coordinates. Combined `STREET1` + `STREET2` into one intersection feature. Filled missing values with "Unknown", the mode or "No". Grouped rare categories (road class, light, vehicle type, location).
2. **Encoding.** Ordinal mappings for visibility, road surface and age band. One-hot encoding for the other categorical columns. Scaling for numeric columns (`ColumnTransformer` pipeline).
3. **Split.** Stratified 75 / 25 train / validation split.
4. **Models.** Random Forest, KNN, Logistic Regression and Gaussian Naive Bayes, compared with 4-fold cross-validation.

## Results

| Model | Cross-validated ROC AUC |
|---|---|
| **Random Forest** | **0.96** |
| Logistic Regression | 0.89 |
| Gaussian Naive Bayes | 0.86 |
| KNN | 0.78 |

- At the default threshold, Random Forest caught **only ~54% of fatal cases** (precision 0.99).
- **Lowering the threshold to 0.05** raised recall to **0.96**, but precision fell to **0.31**. That's the trade-off: you catch almost every fatal collision, but most alerts are false alarms.
- **Kaggle:** the plain Random Forest scored **90.3%** (best submission 91.0%), placing **1st in my class**. The grid-searched model scored only 63.5%. See the lessons below for why.

## Lessons learned (what I'd do differently)

- **The grid search was trained on the wrong labels.** We re-trained it on our own thresholded predictions instead of the true labels. So it learned to copy the old model, and its Kaggle accuracy dropped to 63.5%. The right way: keep the true labels, tune the model, then choose the threshold on the validation set.
- **Accuracy hides the problem.** With 86.5% non-fatal rows, recall, precision and AUC tell you far more than accuracy does.
- **Possible leakage.** `INJURY` (which includes "Fatal") is a feature. It may reveal the answer for the person who died, so the model should be re-tested without it.
- **Same collision in train and validation.** Rows from one collision (`ACCNUM`) can land on both sides of a random split. A group split by collision would give a more honest score.
- The test set was imputed using its own modes. Fitting all imputation on the training data only is cleaner.

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook TrafficCollision-Kaggle.ipynb
```

The competition files (`train.csv`, `test.csv`) are not included in this repo.

## Tech

Python · pandas · scikit-learn (Pipeline, ColumnTransformer, GridSearchCV) · matplotlib / seaborn

# Project 04 Write-Up: Titanic Survival Decision Tree Classifier

## 1. Prediction Objective
Predict whether a Titanic passenger survived (`survived`: `0 = No`, `1 = Yes`) using four features: passenger class (`pclass`), gender (`sex`), age (`age`), and ticket fare (`fare`).

## 2. Data Preparation & Splitting
* Loaded the Titanic dataset (`891` rows), retained the 5 required columns, and removed `177` rows with missing `age` values (`714` complete records remaining).
* Encoded `sex` numerically (`female = 1`, `male = 0`).
* Performed a stratified 80/20 train-test split (`random_state=42`, `stratify=y`), yielding **571 training rows** and **143 unseen test rows** with matching survival rates.

## 3. Model Evaluation vs. Baseline
* **Majority-Class Baseline:** Always predicting `0` (Did Not Survive) gives **60.8%** test accuracy.
* **Decision Tree (`max_depth=4`, `random_state=42`):** Achieved **73.4%** test accuracy (**+12.6 percentage points** above baseline) and a test MSE of **0.2657**.
* **Confusion Matrix Breakdown (`143` test passengers):**
  * **True Negatives (TN = 72):** Correctly predicted non-survivors.
  * **False Positives (FP = 15):** Predicted survived, actually died.
  * **False Negatives (FN = 23):** Predicted died, actually survived.
  * **True Positives (TP = 33):** Correctly predicted survivors.

## 4. Overfitting & Feature Importance Insights
* **Depth Sweep (`max_depth` 1 to 12):** Training accuracy rises steadily past **93%** as depth increases, whereas test accuracy peaks around `max_depth = 3–4` and declines at deeper levels because the tree memorizes training-set noise instead of general survival rules.
* **Top Predictive Features:** `sex` (51.2%), `pclass` (24.0%), `fare` (12.7%), and `age` (12.1%).

## 5. Honest Model Limitations
1. **Small Dataset & Missing Data Loss:** Dropping 177 rows with missing ages shrinks the test set to 143 passengers, meaning single-digit prediction changes shift accuracy by ~0.7% per passenger.
2. **High Variance of Single Trees:** A standalone Decision Tree relies on greedy axis-aligned splits and is prone to overfitting without strict depth pruning.

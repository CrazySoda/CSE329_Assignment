# Lecture Note: Ensembles of Trees (XGBoost)
**CSE 329 — Machine Learning | Topic 19**
**Student ID:** 2105143

---

## Table of Contents
1. [Component A — Knowledge Component](#component-a)
2. [Component B — Skill Component](#component-b)
3. [Component C — Ethical Implications & Values](#component-c)

---

<a name="component-a"></a>
# Component A: Knowledge Component

## 1. Motivation — Why Single Decision Trees Are Insufficient

A single decision tree, while intuitive and interpretable, suffers from a fundamental tension: 
deep trees **overfit** (high variance, low bias) while shallow trees **underfit** (high bias, low variance).
This is the bias-variance tradeoff in its starkest form.

Formally, for a predictor $f$, the expected mean squared error on a test point $x$ decomposes as:

$$
\mathbb{E}[(y - f(x))^2] = \underbrace{[\mathbb{E}[f(x)] - y]^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}[(f(x) - \mathbb{E}[f(x)])^2]}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{Irreducible noise}}
$$

A fully-grown decision tree on training data achieves near-zero bias but enormous variance — 
small perturbations in training data produce wildly different trees. The key insight of ensemble 
methods is: **combine many imperfect learners to produce one powerful learner**.

---

## 2. Ensemble Learning Foundations

### 2.1 Bagging (Bootstrap Aggregating)

**Idea:** Train $K$ independent base learners on different bootstrap samples of the data, then **average** predictions.

$$
\hat{f}_{\text{bag}}(x) = \frac{1}{K} \sum_{k=1}^{K} f_k(x)
$$

- **Effect on variance:** If $K$ independent estimators each have variance $\sigma^2$, their average has variance $\sigma^2 / K$
- **Effect on bias:** Unchanged — averaging unbiased estimators is unbiased
- **Why it works:** Variance reduction without bias increase
- **Limitation:** Learners trained on overlapping bootstrap samples are correlated — full $\sigma^2/K$ reduction is not achieved

**Random Forest** extends bagging by also randomly selecting a subset of $m \approx \sqrt{p}$ features at each split,
further **decorrelating** the trees.

### 2.2 Boosting

**Idea:** Train base learners **sequentially**, each one correcting the errors of the previous ensemble.

$$
\hat{f}^{(t)}(x) = \hat{f}^{(t-1)}(x) + \eta \cdot h_t(x)
$$

where $h_t$ is the $t$-th learner and $\eta$ is the learning rate (shrinkage).

- **Effect on bias:** Progressively reduces bias at each step
- **Effect on variance:** Can increase variance if not regularized — hence the need for shrinkage and tree depth control
- **Key difference from Bagging:** Learners are dependent, trained on re-weighted data (or residuals)

### 2.3 Comparison: Bagging vs Boosting

| Property | Bagging | Boosting |
|---|---|---|
| Training order | Parallel (independent) | Sequential (dependent) |
| Focus | Variance reduction | Bias reduction |
| Weighting | Equal weight on all samples | Emphasizes hard/misclassified samples |
| Overfitting risk | Low (averaging stabilizes) | High if over-boosted (needs regularization) |
| Typical learner depth | Deep trees (low bias) | Shallow trees (weak learners) |
| Parallelizable | Yes | No (inherently sequential) |

---

## 3. Decision Tree Recap — CART Algorithm

### 3.1 Splitting Criteria

**For Classification — Gini Impurity:**

$$
G(S) = 1 - \sum_{c=1}^{C} p_c^2
$$

where $p_c$ is the proportion of class $c$ in set $S$.
Gini measures the probability that two randomly selected instances have different labels.

**For Classification — Information Gain (Entropy):**

$$
H(S) = -\sum_{c=1}^{C} p_c \log_2 p_c
$$

$$
\text{IG}(S, f) = H(S) - \frac{|S_L|}{|S|} H(S_L) - \frac{|S_R|}{|S|} H(S_R)
$$

**For Regression — Variance Reduction:**

$$
\text{VR}(S, f) = \text{Var}(S) - \frac{|S_L|}{|S|} \text{Var}(S_L) - \frac{|S_R|}{|S|} \text{Var}(S_R)
$$

### 3.2 The CART Greedy Splitting Algorithm

```
Algorithm: CART Tree Building
Input: Training set S, depth limit d, min_samples_leaf m
Output: Decision tree T

function build_tree(S, depth):
    if depth == 0 or |S| < m:
        return LeafNode(value=mean(S) or majority_class(S))
    
    best_gain = -∞
    best_split = None
    
    for each feature f in features:
        for each threshold θ in unique_values(f):
            S_L = {x ∈ S : x_f ≤ θ}
            S_R = {x ∈ S : x_f > θ}
            gain = Criterion(S) - |S_L|/|S| * Criterion(S_L) 
                                - |S_R|/|S| * Criterion(S_R)
            if gain > best_gain:
                best_gain = gain
                best_split = (f, θ)
    
    if best_gain == 0: return LeafNode(...)
    S_L, S_R = split(S, best_split)
    node.left  = build_tree(S_L, depth-1)
    node.right = build_tree(S_R, depth-1)
    return node
```

**Time complexity:** $O(n p \log n)$ per tree where $n$ = samples, $p$ = features.

---

## 4. Gradient Boosting Framework

### 4.1 Functional Gradient Descent

Standard gradient descent minimizes a loss $\mathcal{L}(\theta)$ in **parameter space**:

$$
\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}(\theta)
$$

Gradient boosting performs gradient descent in **function space**. We seek $F(x) = \sum_t f_t(x)$ that 
minimizes expected loss $\mathbb{E}[\ell(y, F(x))]$.

At step $t$, compute the **pseudo-residuals** (negative gradient w.r.t. the current prediction):

$$
r_i^{(t)} = -\left[\frac{\partial \ell(y_i, F(x_i))}{\partial F(x_i)}\right]_{F=F^{(t-1)}}
$$

Then fit a new tree $h_t$ to the pseudo-residuals, and update:

$$
F^{(t)}(x) = F^{(t-1)}(x) + \eta \cdot h_t(x)
$$

### 4.2 Why This Generalizes Many Loss Functions

For **MSE loss** $\ell = \frac{1}{2}(y-F)^2$: the pseudo-residual is $r_i = y_i - F(x_i)$ — actual residuals.
For **logistic loss** $\ell = \log(1 + e^{-yF})$: pseudo-residuals become probability-weighted errors.
This is the power of the functional gradient framework: **changing the loss function changes the 
learning target without changing the algorithm**.

### 4.3 General Gradient Boosting Algorithm

```
Algorithm: Gradient Boosting Machine (GBM)
Input: Dataset {(x_i, y_i)}, loss ℓ, T rounds, learning rate η, tree depth d

1. Initialize F^(0)(x) = argmin_c Σ ℓ(y_i, c)   [constant prediction]

2. For t = 1 to T:
   a. Compute pseudo-residuals:
      r_i^(t) = -∂ℓ(y_i, F(x_i))/∂F(x_i)  for each i

   b. Fit a regression tree h_t to {(x_i, r_i^(t))}
      (depth d, using variance reduction as splitting criterion)

   c. For each leaf j, compute optimal leaf value:
      γ_j^(t) = argmin_γ Σ_{i ∈ leaf_j} ℓ(y_i, F^(t-1)(x_i) + γ)

   d. Update: F^(t)(x) = F^(t-1)(x) + η · h_t(x)

3. Return F^(T)(x)
```

---

## 5. XGBoost: Mathematical Formulation

XGBoost (eXtreme Gradient Boosting, Chen & Guestrin, 2016) reformulates the boosting objective 
with a **second-order Taylor expansion** and explicit **regularization**, enabling more principled
tree construction and dramatically improved computational efficiency.

### 5.1 Objective Function

The full objective at step $t$ (adding the $t$-th tree $f_t$) is:

$$
\mathcal{L}^{(t)} = \sum_{i=1}^{n} \ell\!\left(y_i,\, \hat{y}_i^{(t-1)} + f_t(x_i)\right) + \Omega(f_t)
$$

where the regularization term is:

$$
\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2
$$

- $T$ = number of leaves (penalizes tree complexity)
- $w_j$ = score/weight of leaf $j$ (penalizes large leaf scores)
- $\gamma$ = minimum gain threshold to create a new split (L1-like)
- $\lambda$ = L2 regularization on leaf weights

### 5.2 Second-Order Taylor Expansion

Expand the loss around $\hat{y}_i^{(t-1)}$:

$$
\ell\!\left(y_i, \hat{y}_i^{(t-1)} + f_t(x_i)\right)
\approx \ell\!\left(y_i, \hat{y}_i^{(t-1)}\right) + g_i f_t(x_i) + \frac{1}{2} h_i f_t(x_i)^2
$$

where:
$$
g_i = \frac{\partial \,\ell(y_i, \hat{y}_i^{(t-1)})}{\partial \hat{y}_i^{(t-1)}}, \qquad
h_i = \frac{\partial^2 \ell(y_i, \hat{y}_i^{(t-1)})}{\partial (\hat{y}_i^{(t-1)})^2}
$$

$g_i$ is the **first-order gradient** (slope of loss), $h_i$ is the **second-order gradient / Hessian** (curvature).

Dropping the constant term (it doesn't affect optimization), the simplified objective becomes:

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{n} \left[g_i f_t(x_i) + \frac{1}{2} h_i f_t(x_i)^2\right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2
$$

### 5.3 Optimal Leaf Weight Derivation

Define $I_j = \{i : q(x_i) = j\}$ as the instance set of leaf $j$ (i.e., all training samples that fall into leaf $j$).

Rewrite the objective by grouping per leaf:

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^{T} \left[\left(\sum_{i \in I_j} g_i\right) w_j + \frac{1}{2}\left(\sum_{i \in I_j} h_i + \lambda\right) w_j^2\right] + \gamma T
$$

Let:
$$
G_j = \sum_{i \in I_j} g_i \qquad (\text{sum of first-order gradients in leaf } j)
$$
$$
H_j = \sum_{i \in I_j} h_i \qquad (\text{sum of second-order gradients in leaf } j)
$$

Each leaf's contribution is a **quadratic** in $w_j$:

$$
G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2
$$

Taking the derivative with respect to $w_j$ and setting to zero:

$$
\frac{\partial}{\partial w_j}\left[G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2\right] = G_j + (H_j + \lambda) w_j = 0
$$

$$
\boxed{w_j^* = -\frac{G_j}{H_j + \lambda}}
$$

This is the **optimal leaf weight**: the gradient sum divided by (curvature sum + regularization).
Intuition: $\lambda > 0$ shrinks leaf weights toward zero, preventing overfitting.

### 5.4 Structure Score

Substituting $w_j^*$ back into the objective gives the **minimum loss** for a fixed tree structure $q$:

$$
\tilde{\mathcal{L}}^*_q = -\frac{1}{2}\sum_{j=1}^{T} \frac{G_j^2}{H_j + \lambda} + \gamma T
$$

This is the **structure score** (lower = better tree). It evaluates how good a given tree topology is,
purely from the gradient statistics.

### 5.5 Split Gain Formula

When evaluating whether to split leaf $j$ into left ($L$) and right ($R$) children:

$$
\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma
$$

- The bracketed term measures how much the split **reduces the objective**
- $\gamma$ is subtracted to penalize adding a leaf (pruning parameter)
- If Gain $\leq 0$, the split is rejected — this is XGBoost's built-in **pre-pruning**

**Numerical Example:**
Suppose a leaf has $G_L = -4$, $H_L = 2$, $G_R = 6$, $H_R = 3$, $\lambda = 1$, $\gamma = 0$.

$$
\text{Gain} = \frac{1}{2}\left[\frac{16}{3} + \frac{36}{4} - \frac{4}{6}\right] = \frac{1}{2}\left[5.33 + 9.00 - 0.67\right] = 6.83
$$

Since Gain $> 0$, this split is accepted.

---

## 6. XGBoost Engineering Features

XGBoost's performance advantage comes from both algorithmic improvements and systems-level optimizations:

### 6.1 Approximate Split Finding (Weighted Quantile Sketch)
Exact greedy split search is $O(np)$ per tree level. For large datasets, XGBoost uses **global** or **local** 
quantile sketches to propose candidate split points. Each feature's data is binned into at most $q$ quantile 
buckets based on the **second-order gradient** $h_i$ as a weight (samples with high curvature get finer bins).

### 6.2 Column Subsampling (colsample_bytree, colsample_bylevel)
Like Random Forest, XGBoost can sample a fraction of features at each tree or each level.
This **reduces correlation** between trees and **speeds training** proportionally.

### 6.3 Sparsity-Aware Split Finding
Real datasets have missing values and one-hot encoded zeros. XGBoost learns a **default direction** 
for each split (go left or right when the feature value is missing), determined by whichever direction 
gives better gain on the training data. No imputation step required.

### 6.4 Cache-Aware Access
Gradient statistics $g_i, h_i$ are accessed in the order of leaf membership. XGBoost sorts 
instances by feature value and stores statistics in row-major order in memory blocks that fit into CPU cache,
dramatically reducing cache misses.

### 6.5 Out-of-Core Computation
For datasets that don't fit in RAM, XGBoost compresses and stores data in blocks on disk, 
prefetching during computation with a background thread.

---

## 7. Algorithm Comparison Table

| Property | Decision Tree | Random Forest | Gradient Boosting | XGBoost |
|---|---|---|---|---|
| Bias | Low (deep) / High (shallow) | Low | Low (after many rounds) | Very low |
| Variance | High | Low | Medium (needs shrinkage) | Low (regularized) |
| Training speed | Fast | Medium (parallelizable) | Slow (sequential) | Fast (engineered) |
| Interpretability | High (single tree) | Low | Low | Low (SHAP helps) |
| Overfitting risk | Very high | Low | High without regularization | Low with tuning |
| Missing value handling | No (need imputation) | No | No | Yes (native) |
| Parallelization | Yes | Yes (trivially) | Limited | Yes (within-tree level) |
| Regularization | Pruning only | None inherent | Shrinkage only | L1 + L2 + tree complexity |
| Typical use case | Interpretability needed | Tabular baselines | When GBM accuracy matters | Competition, production tabular |

---

<a name="component-b"></a>
# Component B: Skill Component

## 1. End-to-End Pipeline Overview

```
Raw Data
   │
   ▼
[1] Load & Inspect (pandas)
   │
   ▼
[2] Preprocess (encode, impute, scale)
   │
   ▼
[3] Split → Train / Validation / Test
   │
   ▼
[4] Build DMatrix objects (XGBoost native)
   │
   ▼
[5] Define params dict + Train with early stopping
   │
   ▼
[6] Evaluate (AUC, F1, confusion matrix)
   │
   ▼
[7] Feature Importance + SHAP
   │
   ▼
[8] Hyperparameter Tuning (Optuna / GridSearch)
   │
   ▼
[9] Final Evaluation on Test Set
```

---

## 2. Data Preprocessing

```python
# Step 1: Load data
# Why: fetch_openml gives us the Adult dataset directly without manual download
import pandas as pd
from sklearn.datasets import fetch_openml

data = fetch_openml(name='adult', version=2, as_frame=True)
X, y = data.data, data.target

# Step 2: Encode target
# Why: XGBoost expects {0, 1} labels for binary classification
y = (y == '>50K').astype(int)

# Step 3: Handle missing values
# Why: XGBoost handles NaN natively — we only need to encode '?' as NaN
X = X.replace('?', float('nan'))

# Step 4: Encode categorical columns
# Why: XGBoost native API requires numeric input; use pandas Categorical codes
cat_cols = X.select_dtypes(include='category').columns
for col in cat_cols:
    X[col] = X[col].cat.codes  # -1 for NaN (XGBoost treats -1 as missing)

# Step 5: Stratified train/val/test split
# Why: Preserve class balance across all three splits
from sklearn.model_selection import train_test_split

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, random_state=42, stratify=y_temp
    # 0.1765 of 85% ≈ 15% of total
)
# Expected output: shapes roughly (23k, 14), (5k, 14), (7k, 14)
```

---

## 3. Model Training

```python
import xgboost as xgb

# Step 6: Build DMatrix — XGBoost's optimized data structure
# Why: DMatrix stores data in an internal format optimized for cache-efficient access
dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=list(X_train.columns))
dval   = xgb.DMatrix(X_val,   label=y_val,   feature_names=list(X_val.columns))
dtest  = xgb.DMatrix(X_test,  label=y_test,  feature_names=list(X_test.columns))

# Step 7: Define parameters
# Why: Every parameter is a lever on the bias-variance tradeoff
params = {
    'objective':        'binary:logistic',   # Output probabilities in [0,1]
    'eval_metric':      'auc',               # Monitor AUC on val set
    'max_depth':        6,                   # Max tree depth; deeper = more complex
    'learning_rate':    0.1,                 # Shrinkage; lower = slower but less overfit
    'n_estimators':     500,                 # Max rounds (early stopping will cut this)
    'subsample':        0.8,                 # Row sampling per tree
    'colsample_bytree': 0.8,                 # Feature sampling per tree
    'lambda':           1.0,                 # L2 regularization on leaf weights
    'gamma':            0.1,                 # Min gain to split (pre-pruning)
    'min_child_weight': 5,                   # Min sum of H in a child (underfitting guard)
    'seed':             42,
}

# Step 8: Train with early stopping
# Why: Prevents overfitting; stops when val AUC doesn't improve for 20 rounds
evals_result = {}
model = xgb.train(
    params,
    dtrain,
    num_boost_round=500,
    evals=[(dtrain, 'train'), (dval, 'val')],
    early_stopping_rounds=20,
    evals_result=evals_result,
    verbose_eval=50
)
# Expected output: Training AUC ~0.96, Val AUC ~0.924, stops ~round 180
```

---

## 4. Evaluation

```python
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
import numpy as np

# Step 9: Get predictions
y_pred_proba = model.predict(dtest)
y_pred       = (y_pred_proba >= 0.5).astype(int)

# Step 10: Compute metrics
auc = roc_auc_score(y_test, y_pred_proba)
f1  = f1_score(y_test, y_pred, average='macro')
cm  = confusion_matrix(y_test, y_pred)

print(f"Test AUC:      {auc:.4f}")   # Expected: ~0.921
print(f"Test F1 (macro): {f1:.4f}") # Expected: ~0.857
print("Confusion Matrix:\n", cm)
```

---

## 5. Feature Importance — Three Types

XGBoost computes importance in three ways (all via `model.get_score(importance_type=...)`):

| Type | Definition | Pros | Cons |
|---|---|---|---|
| `weight` | Number of times feature is used as a split | Fast, intuitive | Biased toward high-cardinality features |
| `gain` | Average loss reduction per split | Measures actual contribution | Unstable with correlated features |
| `cover` | Average number of samples affected per split | Measures data influence | Less about predictive power |

```python
# Step 11: Plot all three importances
import matplotlib.pyplot as plt

for imp_type in ['weight', 'gain', 'cover']:
    imp = model.get_score(importance_type=imp_type)
    imp_df = pd.DataFrame(list(imp.items()), columns=['Feature', imp_type])
    imp_df = imp_df.sort_values(imp_type, ascending=False).head(10)
    print(f"\nTop 10 features by {imp_type}:\n", imp_df.to_string(index=False))
# Expected: 'capital-gain' and 'age' rank highly by gain; 
#           'education' may rank differently by weight (more splits but smaller gain each)
```

### 5.1 SHAP Values (Model-Agnostic, Locally Accurate)

SHAP (SHapley Additive exPlanations) computes the contribution of each feature to each prediction 
using Shapley values from cooperative game theory:

$$
\phi_j(f, x) = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!(|F|-|S|-1)!}{|F|!} \left[f_{S \cup \{j\}}(x) - f_S(x)\right]
$$

XGBoost has **TreeSHAP**, an exact $O(TLD^2)$ algorithm (tree count × leaves × depth), 
far faster than the exponential naive approach.

```python
import shap

# Step 12: Compute SHAP values
# Why: Unlike feature importance, SHAP is consistent and locally accurate
explainer    = shap.TreeExplainer(model)
shap_values  = explainer.shap_values(X_test)

# Step 13: Summary plot (beeswarm)
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150)
# Expected: 'capital-gain' highest mean |SHAP|, showing large values push prediction >50K
```

---

## 6. Hyperparameter Tuning Guidelines

| Parameter | Controls | Recommended Range | Effect on Bias/Variance |
|---|---|---|---|
| `max_depth` | Tree depth | 3–10 | Higher depth → lower bias, higher variance |
| `learning_rate` (η) | Shrinkage per tree | 0.01–0.3 | Lower η → needs more rounds, more robust |
| `n_estimators` | Number of trees | 100–2000 (with early stop) | More trees → lower bias (until overfitting) |
| `subsample` | Row fraction per tree | 0.5–1.0 | Lower → more variance reduction (like bagging) |
| `colsample_bytree` | Feature fraction per tree | 0.3–1.0 | Lower → more decorrelation |
| `lambda` | L2 reg on leaf weights | 0.1–10 | Higher → smaller leaf weights, less overfit |
| `gamma` | Min gain for split | 0.0–5.0 | Higher → fewer splits, smaller trees |
| `min_child_weight` | Min H sum in leaf | 1–20 | Higher → larger, more stable leaves |
| `alpha` | L1 reg (sparsity) | 0–1 | Higher → more zero leaf weights |

**Search Strategy:**
1. Start with `max_depth=6, learning_rate=0.1, n_estimators=500` + early stopping
2. Tune `max_depth` (6→4, 6→8) + `min_child_weight` first (tree structure)
3. Then tune `subsample`, `colsample_bytree` (sampling)
4. Finally tune `lambda`, `gamma` (regularization)
5. Lower `learning_rate` to 0.01–0.05 and re-run for final refinement

---

## 7. Common Pitfalls

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | Training AUC 0.99, Val AUC 0.75 | `max_depth` too large, not enough regularization | Reduce depth to 4–6, increase `lambda`, `gamma` |
| 2 | Model not improving after round 50 | `learning_rate` too high | Set `learning_rate=0.05` and increase `n_estimators` |
| 3 | RuntimeError on missing values | Using sklearn API, missing values not natively handled | Use `xgb.DMatrix` or set `enable_categorical=True` |
| 4 | Feature importances misleading | Using `weight` on high-cardinality categorical | Switch to `gain` or use SHAP |
| 5 | Test performance worse than expected | Data leakage in preprocessing (e.g., target encoding on full data) | Fit all encoders on train set only; apply to val/test |
| 6 | SHAP values sum ≠ prediction | Using softmax but querying wrong output index | Use `shap_values[output_class_index]` |

---

<a name="component-c"></a>
# Component C: Ethical Implications & Values

## 1. Bias Amplification via Feature Importance

XGBoost's default importance metric (`weight` or `gain`) can **systematically distort** which features 
a practitioner considers "important." High-cardinality categorical features (like ZIP code, name, or 
ID-like fields) are tried at many thresholds, accumulating high `weight` scores even when each 
individual split contributes little predictive value.

**Demographic consequence:** In credit scoring, if ZIP code appears important by weight but primarily 
serves as a **proxy for race** (due to residential segregation), a practitioner who includes it based 
on apparent importance perpetuates redlining in an automated system — at scale and with an apparent 
scientific justification ("the model says it's important").

**Detection:** Compute importance with all three methods (`weight`, `gain`, `cover`) + SHAP. 
Large disagreements between methods signal proxy variable problems.

---

## 2. Opacity and Explainability Limits

An XGBoost ensemble of 500 trees, each of depth 6, involves up to $500 \times 2^6 = 32,000$ leaf nodes.
No human can audit this. SHAP helps by providing local and global feature attributions, but:

- SHAP explains **what the model does**, not **whether what it does is fair**
- A model that uses "distance from nearest bank branch" as a proxy for race will produce consistent, 
  explainable SHAP values — but the explanation will describe a discriminatory mechanism
- Regulators increasingly require **causal** explanations, not just correlational attributions

**Responsible practice:** Explainability tools are necessary but not sufficient. Always audit for 
disparate impact across protected groups, independent of model performance.

---

## 3. Data Leakage and Target Encoding Risks

XGBoost requires numeric features. Practitioners often use **target encoding** (replacing a category 
with the mean target value within that category) to handle high-cardinality features.

If target encoding is computed on the **full dataset** before the train/test split, the test labels 
**leak into the training features** — a form of data leakage that produces optimistic evaluation metrics 
but fails catastrophically in deployment.

More subtly: even correct cross-fold target encoding can capture group-level statistics that encode 
protected attributes, causing the model to indirectly discriminate on the basis of race, gender, or 
religion.

---

## 4. High-Stakes Deployment Concerns

XGBoost is among the most-deployed ML algorithms in high-stakes domains:

| Domain | XGBoost Application | Failure Mode | Harmed Population |
|---|---|---|---|
| Credit scoring | Default probability | Proxy discrimination via zip code | Low-income, minority borrowers |
| Medical triage | ICU readmission risk | Calibration failure in underrepresented groups | Non-white patients |
| Recidivism prediction | Re-arrest probability | Amplification of historical policing bias | Black defendants |
| Fraud detection | Transaction anomaly | High false-positive rate on unusual-but-legitimate transactions | Immigrant, elderly users |

---

## 5. Case Study: COMPAS Recidivism Prediction

**Context:** COMPAS (Correctional Offender Management Profiling for Alternative Sanctions), developed 
by Northpointe Inc., uses ensemble-based scoring to predict a defendant's risk of recidivism. 
Scores are used by judges in sentencing and bail decisions.

**ProPublica Analysis (2016):** Analyzed ~7,000 defendants in Broward County, Florida.
Key findings:
- Black defendants were **nearly twice as likely** to be falsely flagged as high risk compared to 
  white defendants (45% vs 24% false positive rate)
- White defendants were more likely to be **incorrectly labeled low risk** despite going on to reoffend
  (48% vs 28% false negative rate)
- The model's overall accuracy was only ~65% — barely better than a naive baseline

**What role did ensemble opacity play?**
- The 137-input score sheet was derived from an ensemble model. The vendor refused to disclose the 
  algorithm as proprietary, making independent audit impossible
- The model trained on historical arrest records, which themselves encode decades of racially 
  discriminatory policing (differential surveillance, stop-and-frisk, etc.)
- High feature importance for variables like "was arrested before age 18" reflects a society 
  where Black youth face higher arrest rates for identical behavior — not inherently higher criminality

**What responsible practice would have looked like:**
1. Audit disparate impact (FPR/FNR by race) before deployment, not after ProPublica
2. Use SHAP to identify which features act as racial proxies and remove them
3. Apply counterfactual fairness: would the score change if only the defendant's race changed?
4. Require open-source publication of the model for independent judicial review
5. Never use a black-box ML score as the *primary* factor in a liberty-affecting decision

---

## 6. Mitigation Checklist for XGBoost Deployments

- [ ] **Feature audit before training:** Remove or test all high-cardinality features for proxy discrimination
- [ ] **Preprocessing pipeline discipline:** Fit all encoders on train split only; never on full data
- [ ] **Importance cross-check:** Compare `weight`, `gain`, `cover`, and SHAP; investigate disagreements
- [ ] **Fairness metrics computation:** Compute equalized odds / demographic parity across all protected groups
- [ ] **Calibration check:** Ensure predicted probabilities are calibrated for all demographic subgroups
- [ ] **Adversarial testing:** Probe with synthetic inputs that differ only in protected attributes (same-person test)
- [ ] **Deployment scope documentation:** Clearly document what the model can and cannot be used for
- [ ] **Monitoring in production:** Track model performance disaggregated by group over time (distributional shift)

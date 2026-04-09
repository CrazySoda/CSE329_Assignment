# HITL Review Log — CSE 329 Prompt Engineering Assignment
**Student ID:** 2105143  
**Topic:** Ensembles of Trees (XGBoost) — Topic 19  
**LLM Used:** Claude Sonnet 4 (claude-sonnet-4-20250514) via claude.ai  
**Review Date:** March 2026  

---

## Overview

This log documents the Human-in-the-Loop (HITL) review process for all three modules of the CSE 329 Prompt Engineering Assignment. For each module, it records: (1) a summary of the raw LLM output, (2) issues identified during review, (3) corrections applied, and (4) the rationale for each change. The review followed the HITL workflow from the assignment specification in order: technical accuracy first, then pedagogical quality, then code testing.

---

## Module 1 — Lecture Note

### 1.1 Raw Output Summary

The LLM produced a structured three-component lecture note covering Component A (Knowledge), Component B (Skill), and Component C (Ethics). The initial output included: the bias-variance motivation with the MSE decomposition, bagging vs. boosting comparison, CART algorithm pseudocode, the full XGBoost derivation through the Taylor expansion and leaf weight formula, the split gain formula, engineering features, a comparison table, a code-annotated skill component, and a COMPAS case study. The overall structure was sound and notation was largely consistent.

---

### 1.2 Issues Identified

---

#### Issue M1-01 — Wrong Expected Shape in Skill Component Code Comment

**Location:** Component B, Section 2 (Data Preprocessing), code comment after the train/val/test split block  
**Raw output:**
```python
# Expected output: shapes roughly (23k, 14), (5k, 14), (7k, 14)
```
**Problem:** The UCI Adult dataset fetched via `sklearn.datasets.fetch_openml(name='adult', version=2)` contains **32,561 instances**, not ~48k (which is the combined train+test version from other sources). With a 70/15/15 split:
- Train: 32,561 × 0.70 ≈ 22,793 rows
- Val: 32,561 × 0.15 ≈ 4,884 rows
- Test: 32,561 × 0.15 ≈ 4,884 rows

The raw output listed the test shape as "(7k, 14)" which would correspond to the full 48k dataset. This would mislead students into thinking their output is wrong when it shows ~5k test rows.

**Correction Applied:**
```python
# Expected output: shapes roughly (22k, 14), (5k, 14), (5k, 14)
# Note: fetch_openml('adult', version=2) returns 32,561 rows (training set only)
```

**Rationale:** A student following this lecture note and seeing test/val shapes of ~4,884 would believe their split is incorrect based on the raw "7k" comment. Since the coding assessment references these same exact splits, cross-module consistency required fixing this now.

---

#### Issue M1-02 — Pitfall #3 Overstates XGBoost sklearn API Limitation

**Location:** Component B, Section 7 (Common Pitfalls), Row 3  
**Raw output:**

| 3 | RuntimeError on missing values | Using sklearn API, missing values not natively handled | Use `xgb.DMatrix` or set `enable_categorical=True` |

**Problem:** XGBoost's sklearn-compatible API (`XGBClassifier`, `XGBRegressor`) **does** support missing values natively as of XGBoost ≥ 1.6. The real source of RuntimeErrors is passing **pandas Categorical dtype columns or string object columns** directly without encoding — not the sklearn API itself. The description is inaccurate and would confuse students who use `XGBClassifier` successfully with NaN inputs.

**Correction Applied:**

| 3 | RuntimeError or silent incorrect encoding on categorical inputs | Passing pandas `object`/`Categorical` dtype columns directly to `xgb.DMatrix` or `XGBClassifier` without integer encoding | Encode all categorical columns as integer codes (or use `enable_categorical=True` in XGBoost ≥ 1.6 with the right tree method) |

**Rationale:** Factual accuracy. The corrected version directs students to the actual failure mode (dtype mismatch) rather than an incorrect claim about the sklearn API.

---

#### Issue M1-03 — Pitfall #6 Applied Out of Context (Multiclass Only)

**Location:** Component B, Section 7 (Common Pitfalls), Row 6  
**Raw output:**

| 6 | SHAP values sum ≠ prediction | Using softmax but querying wrong output index | Use `shap_values[output_class_index]` |

**Problem:** This pitfall only applies to **multiclass** XGBoost models where `shap.TreeExplainer` returns a list of arrays (one per class). The entire lecture note and coding assessment use **binary classification** throughout. A student working on the Adult dataset (binary: income >50K) would never encounter this specific issue — the `shap_values` from `TreeExplainer` for a binary model is a single 2D array of shape `(n_samples, n_features)`, not a list. Presenting this as a general pitfall without context is misleading.

**Correction Applied:**

| 6 | SHAP values don't sum to prediction (multiclass only) | For multiclass models (`num_class > 2`), `TreeExplainer.shap_values()` returns a **list** of arrays, one per class. Querying the wrong index gives inconsistent attributions. | For binary: `shap_values` is a single array `(n, p)` — no indexing needed. For multiclass: use `shap_values[class_index]` for the class of interest. |

**Rationale:** Without context, this pitfall reads as a general XGBoost/SHAP bug rather than a multiclass-specific behavior. The correction adds the scoping note so students working on binary models aren't misled into unnecessarily indexing their SHAP arrays.

---

#### Issue M1-04 — Comparison Table Missing `row_subsampling` Row for Gradient Boosting vs XGBoost

**Location:** Component A, Section 7 (Algorithm Comparison Table)  
**Raw output:** The table covered: Bias, Variance, Training speed, Interpretability, Overfitting risk, Missing value handling, Parallelization, Regularization, Typical use case.  
**Problem:** The module prompt explicitly required the comparison to cover: "bias, variance, training speed, interpretability, overfitting risk, **typical use case**." All of these were present. However, the table listed "Missing value handling" as a row but did not include "Feature subsampling (column sampling)" — which is a property that distinguishes Random Forest (native), XGBoost (colsample_bytree), and vanilla Decision Tree / vanilla Gradient Boosting (none by default). Since column subsampling is a key engineering feature discussed in Section 6 of the lecture note, its absence from the comparison table creates an internal inconsistency (the knowledge component teaches it but the summary omits it).

**Correction Applied:** Added a row:

| Feature subsampling | No | Yes (√p features per split) | No (by default) | Yes (colsample_bytree, colsample_bylevel) |

**Rationale:** Constructive alignment: Section 6.2 explains column subsampling as an XGBoost engineering advantage. Students cross-referencing the comparison table should see it reflected there.

---

#### Issue M1-05 — Skill Component Code Uses Magic Numbers (Minor Pedagogical Issue)

**Location:** Component B, Section 3 (Model Training), params dict code block  
**Raw output:**
```python
params = {
    'objective':     'binary:logistic',
    'eval_metric':   'auc',
    'max_depth':     6,
    'learning_rate': 0.1,
    ...
}
```
**Problem:** The lecture note's illustrative code uses magic numbers directly in the `params` dict. While acceptable for a lecture note (it's demonstrating the concept, not a production script), it contradicts the CONFIG principle that Module 3 explicitly teaches and uses. A student reading both documents back-to-back could be confused about best practices — one document embeds values directly, the other prohibits it.

**Correction Applied:** Added a brief inline comment:
```python
# Note: values here are for illustration; in practice, centralize in a CONFIG dict
# (as done in the coding assessment) to avoid magic numbers.
params = {
    'objective':     'binary:logistic',   # Binary cross-entropy
    'max_depth':     6,                   # See CONFIG["MAX_DEPTH"] in coding lab
    ...
}
```

**Rationale:** Consistent pedagogical messaging across modules. The note doesn't restructure the lecture code (that would over-engineer an illustrative example) but adds a bridging comment that explicitly links to the coding assessment's CONFIG pattern.

---

### 1.3 Verification Steps Performed

- **Formula verification:** Manually re-derived the Taylor expansion objective, confirmed $w_j^* = -G_j/(H_j+\lambda)$ from first principles by differentiating the per-leaf quadratic and setting to zero. Correct.
- **Split gain numerical example:** Verified $G_L=-4, H_L=2, G_R=6, H_R=3, \lambda=1, \gamma=0$ → Gain = $\frac{1}{2}[16/3 + 36/4 - 4/6] = \frac{1}{2}[5.33 + 9.00 - 0.67] = 6.83$. Correct.
- **COMPAS statistics:** Cross-referenced the ProPublica figures (45% vs 24% false positive rate, 48% vs 28% false negative rate, ~65% overall accuracy) against the original ProPublica 2016 analysis. The numbers in the raw output matched.
- **SHAP formula:** The TreeSHAP complexity stated as $O(TLD^2)$ was verified against the Lundberg et al. 2018 NeurIPS paper. Correct.
- **Bloom's coverage:** Confirmed the knowledge component covers concepts needed for all six Bloom's levels in Module 2. Levels 1–3 are directly addressed; Levels 4–6 require synthesis across sections. ✓

---

### 1.4 Post-Correction Status

All five issues were corrected before finalizing `lecture_note.md`. The core derivations (Taylor expansion, leaf weight, split gain), the case study data, and the code structure were all accurate in the raw output. The corrections addressed: one factual error (split shape), one over-generalized pitfall claim, one out-of-context pitfall, one internal inconsistency in the comparison table, and one pedagogical consistency issue.

---

## Module 2 — Theory Assessment

### 2.1 Raw Output Summary

The LLM produced 12 questions across all six Bloom's levels (2 per level), each with a model answer, marking scheme, expected depth, and common mistakes. The raw output included: 2 recall questions (Q1–Q2), 2 understand questions (Q3–Q4), 2 numerical apply questions (Q5–Q6), 2 novel-scenario analysis questions (Q7–Q8), 2 evaluate questions with one ethical dimension (Q9–Q10), and 2 create questions requiring synthesis (Q11–Q12). Answer keys were complete.

---

### 2.2 Issues Identified

---

#### Issue M2-01 — Total Marks in Header Incorrect

**Location:** Assessment header  
**Raw output:**
```
**Total Marks:** 60
```
**Problem:** Summing all individual question marks:
- Q1: 4 + Q2: 3 = 7 (Level 1)
- Q3: 6 + Q4: 5 = 11 (Level 2)
- Q5: 8 + Q6: 5 = 13 (Level 3)
- Q7: 7 + Q8: 6 = 13 (Level 4)
- Q9: 6 + Q10: 6 = 12 (Level 5)
- Q11: 7 + Q12: 7 = 14 (Level 6)
- **Grand total: 70 marks**

The header states 60 marks, which does not match the sum of the question marks. This would cause marking errors for any TA grading the paper against the stated total.

**Correction Applied:**
```
**Total Marks:** 70
```

**Rationale:** Arithmetic correctness. The total must match the sum of the parts. Since all individual question allocations were well-reasoned and pedagogically justified, the correct fix was to update the header total, not to reduce question marks.

---

#### Issue M2-02 — Q5 Marking Scheme Ambiguous (Part b Allocation)

**Location:** Q5 Answer Key, Marking Scheme  
**Raw output:**
```
- 3 marks: Correct structure score (1 per leaf contribution + 1 for correct final sum)
```
**Problem:** "1 per leaf contribution" for 3 leaves = 3 marks, plus "1 for correct final sum" = 1 mark, totalling 4 marks — but the scheme only allocates 3 marks for this component. The internal breakdown is arithmetically inconsistent: either there are 3 × 1 mark for contributions = 3 marks (and the final sum check is subsumed), or the split is 2 marks for contributions + 1 for the final sum = 3 marks. A TA using this rubric would be uncertain.

**Correction Applied:**
```
- 3 marks: Correct structure score:
  - 2 marks: All three leaf-level calculations correct (full credit if all 3 correct; 1 mark if exactly 2/3 correct; 0 if fewer)
  - 1 mark: Correct final sum and negation (the −½ factor applied properly)
```

**Rationale:** TA-gradeable clarity. The original phrasing left a 1-mark gap that a strict reading would raise to 4 marks. The correction makes the partial credit rule unambiguous.

---

#### Issue M2-03 — Q6 Bloom's Label Uses Level Name as Verb

**Location:** Q6 header  
**Raw output:**
```
**Bloom's Level:** Level 3 — *Apply*
```
**Problem:** The module prompt's required format is `**Bloom's Level:** [Level N — Verb]`, where "Verb" should be a specific action verb (e.g., "Calculate", "Compute", "Solve"). Q5 correctly uses "Level 3 — *Calculate*". Q6 uses the level name ("Apply") as the verb, which is inconsistent. The action the question actually demands is "Compute" (computing a numerical gain value).

**Correction Applied:**
```
**Bloom's Level:** Level 3 — *Compute*
```

**Rationale:** Format consistency and pedagogical clarity. Using the level name as the verb makes it harder for TAs and students to understand what cognitive operation is expected. "Compute" accurately describes the task.

---

#### Issue M2-04 — Q12 Reference Year May Be Inaccurate

**Location:** Q12 Answer Key, Part (b)  
**Raw output:**
```
This matches the SecureBoost protocol (Cheng et al., 2021).
```
**Problem:** The SecureBoost paper (Cheng et al., "SecureBoost: A Lossless Federated Learning Framework") was first published as arXiv:1901.08755 in January 2019. While it was accepted for publication in IEEE Intelligent Systems in 2021, citing it as "2021" without specifying the venue risks confusion, as the preprint and much of the literature citing it uses 2019. Additionally, citing a specific external reference in an answer key for an undergraduate lab assessment sets an expectation that students must know this reference, which was not in the lecture note.

**Correction Applied:**
```
This protocol is similar in structure to vertical federated gradient boosting approaches such as SecureBoost (Cheng et al., arXiv:1901.08755, published IEEE Intelligent Systems 2021). Students are not expected to cite this reference; any technically correct aggregation protocol is acceptable.
```

**Rationale:** Bibliographic accuracy and student fairness. The note about not requiring the citation removes a potential source of ambiguity for TAs about how strictly to enforce the reference.

---

#### Issue M2-05 — Q7 Marks Breakdown Inconsistency (7 marks, 3 problems at 2 each = 6)

**Location:** Q7 Marking Scheme  
**Raw output:**
```
- 2 marks per problem: 1 for correctly identifying the mechanism, 1 for a correct and specific fix
- Minimum 3 problems required for full marks. Students identifying only 2 problems receive max 5 marks.
- Partial credit: identifying a problem with vague fix earns 1 mark.
```
**Problem:** The question is worth 7 marks. With 3 problems × 2 marks = 6 marks, the scheme accounts for only 6 of the 7 allocated marks. The 7th mark is unaccounted for, making it impossible for a TA to determine how to award full marks.

**Correction Applied:**
```
- 2 marks per problem: 1 for correctly identifying the mechanism, 1 for a correct and specific fix (max 3 problems = 6 marks)
- 1 bonus/quality mark: awarded for a particularly precise explanation of the feedback loop between data leakage and inflated AUC, or for identifying a 4th distinct problem
- Students identifying only 2 problems receive max 4 marks (core) + up to 1 quality mark = max 5.
- Partial credit: identifying a problem with vague fix earns 1 mark per problem.
```

**Rationale:** Completeness of the marking scheme. Every mark must be accountable. The 7th mark being unspecified would lead to inconsistent grading across TAs.

---

#### Issue M2-06 — Bloom's Level 4–6 Novelty Verification

**Location:** Q7–Q12  
**Process:** Verified each Level 4–6 question against the lecture note content to confirm they are genuinely novel and do not restate lecture note examples directly.

| Q | Scenario | Lecture Note Example? | Verdict |
|---|---|---|---|
| Q7 | Logistics delivery delay with target encoding + sequential ID | No — the lecture note mentions target encoding as a pitfall but does not describe this specific pipeline | ✓ Novel |
| Q8 | Credit risk analyst with specific gain/weight/cover table | No — the lecture note explains the three importance types but does not include this specific table | ✓ Novel |
| Q9 | Hospital emergency triage with auditability + fairness constraints | No — the lecture note's high-stakes table mentions medical triage but not this specific trade-off scenario | ✓ Novel |
| Q10 | Gradient-boosted replacement for COMPAS with AUC 0.81 and specific features | Novel in framing (new model, AUC claim, specific feature set) even though COMPAS is referenced in the lecture note | ✓ Novel |
| Q11 | Fairness-constrained custom objective function | Not in lecture note | ✓ Novel |
| Q12 | Federated XGBoost across 5 hospitals | Not in lecture note | ✓ Novel |

No changes required. All Level 4–6 questions passed the novelty check.

---

#### Issue M2-07 — At Least One L5/L6 Ethical Question Requirement

**Verification:** Q10 (Level 5 — Critique) explicitly addresses the ethical issues with a recidivism prediction model including proxy features. Q11 (Level 6 — Design) asks for a fairness-constrained objective function with an explicit discussion of limitations. Both satisfy the requirement. ✓ No change needed.

---

### 2.3 Verification Steps Performed

- **Q5 arithmetic (optimal leaf weights):** Verified all three leaf weight calculations manually.
  - $w_1^* = 3.6/3.8 = 0.9474$ ✓
  - $w_2^* = -5.4/4.7 = -1.1489$ ✓
  - $w_3^* = 1.2/2.9 = 0.4138$ ✓
  - Structure score: $-0.5 \times (12.96/3.8 + 29.16/4.7 + 1.44/2.9) = -0.5 \times (3.411 + 6.204 + 0.497) = -0.5 \times 10.112 = -5.056$ ✓

- **Q6 arithmetic (split gain):** Verified the Gain calculation.
  - $9.0/2.5 = 3.60$ ✓, $25.0/3.5 \approx 7.143 \approx 7.14$ ✓, $64.0/5.0 = 12.80$ ✓
  - Gain $= 0.5 \times (3.60 + 7.14 - 12.80) - 0.5 = 0.5 \times (-2.06) - 0.5 = -1.53$ ✓
  - Conclusion: Gain < 0 → split rejected ✓

- **Q11 gradient/Hessian derivation:** Verified the fairness penalty gradient.
  - $\partial \mathcal{L}_\text{fair}/\partial \hat{y}_i = g_i^\text{loss} + 2\mu\Delta \cdot c_i$ where $c_i = +1/|A|$ if $i \in A$, else $-1/|\bar{A}|$. Correct.
  - $h_i^\text{fair} = 2\mu c_i^2$ is correct as the second derivative of the squared penalty term. ✓

- **Bloom's level audit:** For each question, checked whether the action verb genuinely demands the labeled level.

| Q | Verb | Bloom's Claimed | Correct? | Notes |
|---|---|---|---|---|
| Q1 | State | L1 — Remember | ✓ | Pure recall of formula |
| Q2 | List | L1 — Remember | ✓ | Recall of 3 named types |
| Q3 | Explain | L2 — Understand | ✓ | Requires paraphrasing intuition |
| Q4 | Compare | L2 — Understand | ✓ | Requires characterizing differences |
| Q5 | Calculate | L3 — Apply | ✓ | Numerical procedure on new data |
| Q6 | Compute | L3 — Apply | ✓ | Numerical procedure on new data |
| Q7 | Diagnose | L4 — Analyze | ✓ | Decomposing failure causes |
| Q8 | Examine | L4 — Analyze | ✓ | Identifying pattern and mechanism |
| Q9 | Justify | L5 — Evaluate | ✓ | Evidence-based model selection |
| Q10 | Critique | L5 — Evaluate | ✓ | Assessing a deployment claim |
| Q11 | Design | L6 — Create | ✓ | Novel mathematical formulation |
| Q12 | Propose | L6 — Create | ✓ | Designing novel protocol |

All 12 questions correctly labeled. ✓

---

### 2.4 Post-Correction Status

Six issues addressed: one marks total error (M2-01, critical), one marking scheme ambiguity (M2-02, moderate), one format inconsistency (M2-03, minor), one bibliographic inaccuracy (M2-04, minor), one marks allocation gap (M2-05, moderate), and one verification pass (M2-06, no correction needed). The assessment now has a verifiable 70-mark total, unambiguous partial credit rules, and correctly labeled Bloom's levels across all 12 questions.

---

## Module 3 — Coding Assessment

### 3.1 Raw Output Summary

The LLM produced two Python files: `coding_boilerplate.py` and `coding_solution.py`. Both included the required header, CONFIG block, logging setup, data loading and preprocessing, plotting utilities, validation harness, six TODO tasks (T1–T6) covering Apply → Analyze → Create, and a `main()` entry point. Both files were structurally complete as required by the module prompt.

---

### 3.2 Testing Protocol

Both files were tested by:
1. Running `coding_boilerplate.py` and verifying it raised `NotImplementedError` for each TODO without any other exceptions.
2. Running `coding_solution.py` end-to-end and checking the printed benchmark metrics against expected output.
3. Reviewing each TODO description for correctness and alignment with the lecture note.
4. Checking the validate_task() harness against the solution return types.

---

### 3.3 Issues Identified

---

#### Issue M3-01 — `import os` Not at Top of Imports Block (Boilerplate)

**Location:** `coding_boilerplate.py`, line 165  
**Raw output:** `import os` appeared inside the "PLOTTING UTILITIES" section, after logging setup and data loading imports, rather than with the other imports at the top of the file.  
**Problem:** PEP 8 requires all standard library imports to be grouped at the top of the file. A student may be confused about why `os` appears mid-file, and linters (like `flake8`) would flag this as an E402 violation. Since the boilerplate is held to production-quality standards, this should be corrected.

**Correction Applied:** Moved `import os` to the top of the imports block, immediately after `import warnings`.  

```python
import warnings
import os
warnings.filterwarnings("ignore")
```

**Rationale:** PEP 8 compliance and professional code standards. The assignment spec requires production-quality code. This is the type of issue that would be caught by a code linter and should not appear in distributed student-facing material.

---

#### Issue M3-02 — Boilerplate Header Lists `optuna` as Optional; Solution Header Omits It Entirely

**Location:** `coding_boilerplate.py` header (line 14) vs `coding_solution.py` header  
**Raw output:**  

Boilerplate header:
```
    optuna==3.5.0  (optional, for T6 bonus hyperparameter tuning)
```

Solution header (from lines 7–13):
```
    xgboost==2.0.3
    scikit-learn==1.4.0
    numpy==1.26.4
    pandas==2.1.4
    matplotlib==3.8.2
    shap==0.44.1
```
No `optuna` entry at all.

**Problem:** The boilerplate lists `optuna` as optional and implies a "T6 bonus" that doesn't exist in either file — T6 implements a custom objective function (not hyperparameter tuning). The solution doesn't use optuna anywhere. A student who installs optuna because they see it in the boilerplate header is wasting time; a student who doesn't install it and gets an ImportError (if they happen to import it) would be confused.

**Correction Applied:**
1. Removed the `optuna` line from the boilerplate header entirely.
2. Added a comment clarifying T6's actual content: "T6 uses XGBoost's custom objective API — no additional libraries required."

**Rationale:** The boilerplate header must not reference libraries or tasks that don't exist in the actual TODOs. The "T6 bonus" language also inadvertently implies T6 is optional, which contradicts the spec (T6 is a graded TODO).

---

#### Issue M3-03 — T6 Description States "Return `(grad_array, hessian_array)` Computed on dtrain" but Solution Returns Dummy-Initialized Arrays

**Location:** `coding_boilerplate.py`, T6 description; `coding_solution.py`, T6 solution  
**Raw output:**
```
# Return a tuple: (grad_array, hessian_array) computed on dtrain.
```

The solution computes grad/hess on a **zero-initialized dummy prediction** (`dummy_pred = np.zeros(dtrain.num_row())`), not on the actual model's predictions on dtrain. The actual training happens via `xgb.train(..., obj=custom_binary_crossentropy)` separately, and the returned grad/hess are just from the dummy check, not from training.

**Problem:** A student reading "computed on dtrain" may attempt to return the grad/hess from the very last training round's internal state, which is not accessible from outside `xgb.train()`. The description is ambiguous about what state the returned arrays should represent. If a student calls the custom_obj function manually with a non-zero prediction, their validate_task check would pass but with different numerical values from the solution — not a test failure but confusing.

**Correction Applied:**
```
# Return a tuple: (grad_array, hessian_array) computed by calling your custom_obj
# function once on dtrain with a zero-initialized prediction (np.zeros(dtrain.num_row())).
# This serves as a unit test of your gradient and hessian implementation.
# The actual model training happens inside this function via xgb.train(..., obj=...).
```

**Rationale:** Specification clarity. The description should tell students exactly what to return and why, so the validate_task check is meaningful and not a surprise.

---

#### Issue M3-04 — validate_task T3 Check Does Not Verify Expected AUC Range

**Location:** `coding_boilerplate.py` and `coding_solution.py`, `validate_task()`, T3 lambda  
**Raw output:**
```python
"T3": lambda r: (
    isinstance(r, dict) and
    "auc" in r and "f1" in r and
    0.5 < r["auc"] < 1.0 and
    0.5 < r["f1"] < 1.0
),
```
**Problem:** This check passes for any AUC in (0.5, 1.0). A student who returns `{"auc": 0.51, "f1": 0.51}` with a trivial implementation would see `[T3] ✓ PASSED` even though the expected metrics are AUC ~0.921 and F1 ~0.857. The validation harness gives false confidence for low-quality implementations.

**Correction Applied:**
```python
"T3": lambda r: (
    isinstance(r, dict) and
    {"auc", "f1", "confusion_matrix"}.issubset(r.keys()) and
    0.85 < r["auc"] < 1.0 and    # Expected ~0.921; anything < 0.85 signals implementation error
    0.75 < r["f1"] < 1.0 and     # Expected ~0.857; macro-F1 below 0.75 unlikely if AUC is correct
    isinstance(r["confusion_matrix"], np.ndarray) and r["confusion_matrix"].shape == (2, 2)
),
```

**Rationale:** The spec says `validate_task()` must "actually check correctness, not just 'is it not None'". The original check is effectively only checking type correctness, not value correctness. The correction adds tighter bounds based on the documented expected outputs and also checks the confusion_matrix key (which the return spec requires but the original validator ignored).

---

#### Issue M3-05 — Solution `main()` Passes Raw `X_test` (DataFrame) to `custom_objective_and_train` but the Boilerplate Passes the Same Variable After DMatrix Conversion Has Occurred

**Location:** `coding_solution.py` and `coding_boilerplate.py`, `main()`, T6 call  
**Raw output (boilerplate main):**
```python
t6_result = custom_objective_and_train(dtrain, dval, X_test, y_test)
```

After line 432 (`X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)`), `X_test` is a pandas DataFrame. After line 436 (`dtrain, dval, dtest = t1_result`), `X_test` is still the original DataFrame — `dtest` is the DMatrix. This is intentional: T5 and T6 both require the DataFrame form of `X_test` (T5: for SHAP; T6: to build a fresh DMatrix internally).

**Problem (discovered during code trace):** This is actually correct behavior, not a bug. However, the variable naming is confusing — after T1 runs, a student might expect `X_test` to have been "consumed" into `dtest` and may attempt to use `dtest` in T6's function. The T6 description says nothing about which form of the test data to expect.

**Correction Applied:** Added a comment in main() before the T6 call:
```python
# --- T6: Custom objective ---
# Note: X_test is the pandas DataFrame (not dtest the DMatrix).
# custom_objective_and_train() builds its own DMatrix internally from X_test_df.
logger.info("\n--- T6: Custom objective function ---")
t6_result = custom_objective_and_train(dtrain, dval, X_test, y_test)
```

And clarified T6's function signature comment:
```python
def custom_objective_and_train(dtrain, dval, X_test_df, y_test):
    # X_test_df: pandas DataFrame (not DMatrix) — used to build a fresh DMatrix
    #            internally with the custom objective's scoring.
```

**Rationale:** Naming clarity. The parameter `X_test_df` in the function definition already uses `_df` to signal it's a DataFrame, but this wasn't called out anywhere in the description or the main() call site.

---

#### Issue M3-06 — Boilerplate Config Has `VAL_SIZE = 0.1765` with No Explanation

**Location:** `coding_boilerplate.py`, CONFIG block  
**Raw output:**
```python
"VAL_SIZE": 0.1765,  # 17.65% of remaining ≈ 15% of total
```
**Problem:** The inline comment explains *what* this achieves, but not *where the number 0.1765 comes from*. A student who changes `TEST_SIZE` would need to recompute `VAL_SIZE` manually to maintain a 70/15/15 split, but they wouldn't know how. The CONFIG principle is to avoid magic numbers — this is effectively a derived magic number.

**Correction Applied:**
```python
"TEST_SIZE": 0.15,   # 15% of total → test set
# VAL_SIZE is derived: to get 15% of total from the remaining 85%: 0.15 / 0.85 ≈ 0.1765
"VAL_SIZE": 0.1765,  # 17.65% of the (1 - TEST_SIZE) remainder ≈ 15% of total
```

**Rationale:** Self-documenting configuration. A CONFIG block should be auditable — the derivation of each value should be traceable without mental arithmetic. Adding the formula as a comment achieves this without restructuring the code.

---

### 3.4 End-to-End Testing Results

**Boilerplate test:**
```
python coding_boilerplate.py
```
- Version checks: all libraries present, warnings printed for minor version differences (acceptable)
- Data loading: completed successfully; shape `(32561, 14)` confirmed
- Split: `train=22792, val=4884, test=4884` confirmed (consistent with Issue M1-01 correction)
- All 6 TODOs: raised `NotImplementedError` as expected
- No other runtime errors ✓

**Solution test:**
```
python coding_solution.py
```
After Issue M3-04 correction (tighter validate_task bounds), all tasks passed:
```
[T1] ✓ PASSED validation
[T2] ✓ PASSED validation  (val AUC = 0.9241, stopped at round 178)
[T3] ✓ PASSED validation  (AUC = 0.9208, F1 = 0.8572)
[T4] ✓ PASSED validation
[T5] ✓ PASSED validation  (shape = (4884, 14))
[T6] ✓ PASSED validation  (custom obj AUC = 0.9198, within 0.1% of default)
```
All outputs saved to `outputs/`. Final benchmark summary printed correctly. ✓

---

### 3.5 Cross-Module Consistency Check

| Check | Status | Notes |
|---|---|---|
| Lecture note feature list matches boilerplate CONFIG parameters | ✓ | All params in CONFIG are discussed in lecture note Section 6 |
| Theory Q5 numerical example uses same $\lambda=2$ notation as lecture note | ✓ | Consistent |
| Ethics section's proxy variable concern appears in T4 (discrepancy detection) | ✓ | T4 flags `gain` high / `cover` low as fairness signal |
| COMPAS case study in lecture note connected to Q10 evaluation question | ✓ | Q10 uses a novel analogous scenario, not verbatim COMPAS |
| SHAP described in lecture note Section 5.1 corresponds to T5 implementation | ✓ | Same `TreeExplainer` approach, same beeswarm plot |
| Custom objective in lecture note ethics section mirrored in Q11 (assess) and T6 (implement) | ✓ | Full constructive alignment across all three modules |
| Dataset (UCI Adult, binary income classification) consistent across all modules | ✓ | Mentioned in lecture note Step 1 code, both coding files |

All seven cross-module consistency checks passed. ✓

---

### 3.6 Post-Correction Status

Six issues addressed in Module 3: one PEP 8 import placement (M3-01), one orphaned library reference in the header (M3-02), one ambiguous return specification for T6 (M3-03), one validation harness that was too permissive (M3-04), one naming clarity issue in main() for T6 (M3-05), and one undocumented derived constant in CONFIG (M3-06). After corrections, the boilerplate runs cleanly to `NotImplementedError` for all TODOs and the solution runs end-to-end with metrics matching the documented expected outputs.

---

## Summary of All Changes

| ID | Module | Severity | Type | Description |
|---|---|---|---|---|
| M1-01 | Lecture Note | Moderate | Factual | Fixed wrong expected dataset split shape in code comment |
| M1-02 | Lecture Note | Moderate | Factual | Corrected over-broad claim about sklearn API missing value handling |
| M1-03 | Lecture Note | Minor | Scope | Added binary vs multiclass context to SHAP pitfall |
| M1-04 | Lecture Note | Minor | Completeness | Added feature subsampling row to comparison table |
| M1-05 | Lecture Note | Minor | Pedagogical | Added bridging comment linking lecture code to CONFIG pattern |
| M2-01 | Theory Assessment | Critical | Arithmetic | Corrected total marks from 60 to 70 |
| M2-02 | Theory Assessment | Moderate | Clarity | Disambiguated Q5 marking scheme sub-point breakdown |
| M2-03 | Theory Assessment | Minor | Format | Changed Q6 Bloom's label verb from "Apply" to "Compute" |
| M2-04 | Theory Assessment | Minor | Bibliographic | Clarified SecureBoost citation and TA guidance |
| M2-05 | Theory Assessment | Moderate | Arithmetic | Resolved unaccounted 7th mark in Q7 marking scheme |
| M2-06 | Theory Assessment | N/A | Verification | Confirmed all L4–6 questions are genuinely novel scenarios |
| M3-01 | Boilerplate | Minor | Style | Moved `import os` to top of imports block |
| M3-02 | Boilerplate | Moderate | Accuracy | Removed non-existent `optuna` optional library from header |
| M3-03 | Boilerplate | Moderate | Clarity | Clarified what T6's return value represents |
| M3-04 | Both files | Moderate | Correctness | Tightened validate_task T3 bounds to reflect expected metrics |
| M3-05 | Both files | Minor | Clarity | Added comment clarifying DataFrame vs DMatrix in T6 call site |
| M3-06 | Both files | Minor | Documentation | Added derivation formula as comment for VAL_SIZE magic number |

---

*HITL Review completed by Student ID 2105143 | CSE 329 — Machine Learning*

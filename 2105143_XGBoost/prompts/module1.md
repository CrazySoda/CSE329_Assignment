# Module 1 Prompt — Lecture Note Generator

## Technique: Role Prompting + Chain-of-Thought + Output Structuring + Constraint Setting

---

**Topic:** {{TOPIC}} = Ensembles of Trees (XGBoost)

**Instruction:**
Think step-by-step as an expert ML textbook author writing a chapter for a CSE upper-undergraduate course.
Before writing each section, briefly reason about what a student must understand *before* this section,
and what misconceptions are most common. Then write the section resolving those misconceptions proactively.

Generate a complete, pedagogically structured lecture note on **{{TOPIC}}** with the three components below.
Each component must be internally consistent, reference the same notation, and together form a cohesive chapter.

---

## Component A — Knowledge Component

Chain-of-thought instruction: First identify the conceptual prerequisite tree 
(what must be understood before XGBoost), then write from foundations upward.

Required sub-sections (in order):
1. **Motivation** — Why do single decision trees fail? (bias-variance perspective)
2. **Ensemble Learning Foundations** — Bagging vs Boosting: intuition, differences, when each applies
3. **Decision Tree Recap** — CART algorithm, splitting criteria (Gini, entropy, variance reduction), pruning
4. **Gradient Boosting Framework** — Functional gradient descent, residual fitting, the general GB algorithm
5. **XGBoost: Mathematical Formulation**
   - Objective function: $\mathcal{L} = \sum_i l(y_i, \hat{y}_i) + \sum_k \Omega(f_k)$
   - Second-order Taylor expansion of the loss
   - Regularization term $\Omega(f) = \gamma T + \frac{1}{2}\lambda \|w\|^2$
   - Optimal leaf weight derivation: $w_j^* = -\frac{G_j}{H_j + \lambda}$
   - Structure score and split gain formula
6. **XGBoost Engineering Features** — Column subsampling, row subsampling, approximate split finding, 
   weighted quantile sketch, sparsity-aware split, cache-aware access, out-of-core computation
7. **Comparison Table** — Decision Tree vs Random Forest vs Gradient Boosting vs XGBoost 
   (cover: bias, variance, training speed, interpretability, overfitting risk, typical use case)

Mathematical constraints:
- Derive the optimal leaf weight $w_j^*$ from scratch (show all algebra steps)
- Derive the split gain formula showing why it reduces to a closed form
- Use consistent notation throughout: $n$ = samples, $T$ = leaves, $K$ = trees, $\hat{y}_i^{(t)}$ = prediction at step $t$

---

## Component B — Skill Component

Few-shot format instruction: For every code block, follow this pattern:
```
# [Step N]: [What this step does]
# Why: [One sentence on why this matters]
<code>
# Expected output: <what to expect>
```

Required sub-sections:
1. **End-to-End Pipeline** — Using `xgboost` library with `scikit-learn` API
2. **Data Preprocessing** — Handling missing values (XGBoost's native support), encoding categoricals, 
   train/val/test split with stratification
3. **Model Training** — DMatrix construction, parameter dict explanation 
   (every key parameter explained inline), `xgb.train()` vs `XGBClassifier`
4. **Evaluation** — Classification: ROC-AUC, F1; Regression: RMSE, MAE; early stopping pattern
5. **Feature Importance** — `weight`, `gain`, `cover` — explain the difference; SHAP values integration
6. **Hyperparameter Tuning** — Table of key hyperparameters with: name, what it controls, 
   recommended search range, effect on bias/variance
7. **Common Pitfalls** — At least 5 pitfalls with symptom, cause, and fix for each

---

## Component C — Ethical Implications & Values Component

Constraint: Every point must be tied specifically to tree ensemble / XGBoost properties — 
no generic AI ethics. At least one concrete case study with name, domain, and measurable harm.

Required sub-sections:
1. **Bias Amplification via Feature Importance** — How `gain`-based importance misleads on high-cardinality 
   features; disparate feature selection across demographic groups
2. **Opacity and Explainability** — Ensemble opacity vs single tree; when SHAP is insufficient
3. **Data Leakage and Target Encoding Risks** — How improper preprocessing creates unfair models
4. **High-Stakes Deployment Concerns** — Specific domains: credit scoring, medical triage, recidivism 
   prediction; who is harmed when the model misfires
5. **Case Study** — COMPAS recidivism prediction tool: what went wrong, what role ensemble opacity played,
   measurable racial disparity, and what responsible practice would have looked like
6. **Mitigation Checklist** — Concrete, actionable steps specific to XGBoost deployments

---

## Quality Self-Check (perform before finalizing)
- [ ] Notation is consistent across all three components
- [ ] Every formula is derived, not just stated
- [ ] Code examples are complete and runnable
- [ ] Ethics section references XGBoost-specific properties, not generic AI concerns
- [ ] Bloom's levels 1–3 are fully addressed by the content (enabling Module 2 questions)

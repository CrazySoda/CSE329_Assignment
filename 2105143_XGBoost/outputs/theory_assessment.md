# Theory Assessment: Ensembles of Trees (XGBoost)
**CSE 329 — Machine Learning | Topic 19**
**Student ID:** 2105143 | **Total Marks:** 60

---

> **Instructions:** Answer all questions. Bloom's level and expected depth are indicated for each.
> Questions at levels 4–6 present novel scenarios — read carefully before answering.

---

## Level 1 — Remember

---

### Q1: Regularization Terms in XGBoost
**Bloom's Level:** Level 1 — *State*
**Topic Area:** XGBoost mathematical formulation
**Marks:** 4

State the two regularization components in XGBoost's complexity penalty $\Omega(f)$ and define each symbol.

---
**Answer Key:**

- **Model Answer:**
  The regularization term is $\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$,
  where:
  - $T$ = number of leaves in the tree
  - $w_j$ = the weight (score) assigned to leaf $j$
  - $\gamma$ = minimum gain required to make a split (penalizes tree complexity by number of leaves)
  - $\lambda$ = L2 penalty coefficient on leaf weights

- **Marking Scheme (4 marks total):**
  - 1 mark: Correctly states both terms ($\gamma T$ and $\frac{1}{2}\lambda \sum w_j^2$)
  - 1 mark: Correctly identifies $T$ as number of leaves
  - 1 mark: Correctly identifies $w_j$ as leaf weight/score
  - 1 mark: Correctly defines both $\gamma$ and $\lambda$ and their roles

- **Expected Depth:** 2–3 sentences; the student should write the formula and define each symbol.

- **Common Mistakes:** Confusing $\gamma$ and $\lambda$ (e.g., saying $\lambda$ penalizes number of leaves). Omitting the $\frac{1}{2}$ in the L2 term (acceptable, award full marks if relationship is correct).

---

### Q2: Feature Importance Types
**Bloom's Level:** Level 1 — *List*
**Topic Area:** Feature importance in XGBoost
**Marks:** 3

List the three built-in feature importance types available in XGBoost and provide a one-line definition of each.

---
**Answer Key:**

- **Model Answer:**
  1. **weight** — The number of times a feature is used as a split point across all trees.
  2. **gain** — The average reduction in the training loss contributed by splits on that feature.
  3. **cover** — The average number of training samples that pass through splits on that feature.

- **Marking Scheme (3 marks total):**
  - 1 mark per correct type with accurate definition (1 × 3)
  - Partial credit: 0.5 marks if the type name is correct but definition is vague or slightly incorrect

- **Expected Depth:** Three short bullet points; no elaboration required.

- **Common Mistakes:** Students may conflate `gain` with `weight`, or describe `cover` as the number of times a feature appears (which is `weight`).

---

## Level 2 — Understand

---

### Q3: Why the Second-Order Taylor Expansion?
**Bloom's Level:** Level 2 — *Explain*
**Topic Area:** XGBoost objective derivation
**Marks:** 6

Explain why XGBoost uses a second-order Taylor expansion of the loss function instead of simply using first-order pseudo-residuals as in vanilla gradient boosting. What advantage does the second-order term $h_i$ provide?

---
**Answer Key:**

- **Model Answer:**
  Vanilla gradient boosting uses only the first-order gradient $g_i$ (pseudo-residuals) to define the
  learning target. This is equivalent to a first-order Taylor approximation of the loss — treating the
  loss as locally linear around the current prediction.

  XGBoost adds the second-order term $h_i$ (the Hessian, or curvature of the loss). This provides
  two key benefits:

  1. **Closed-form optimal leaf weights:** With the quadratic approximation, each leaf's optimal weight
     $w_j^* = -G_j / (H_j + \lambda)$ can be computed analytically in closed form, without a separate
     line search. This makes each step computationally cheap.

  2. **Better step sizing:** The Hessian measures how confident the approximation is. Where the loss
     is highly curved ($h_i$ large), the algorithm takes a smaller effective step — acting like a
     per-leaf adaptive learning rate. This is analogous to Newton's method vs. gradient descent:
     Newton's method converges faster because it uses curvature information.

  Additionally, because $h_i$ appears in the denominator of the leaf weight formula, larger curvature
  → smaller leaf weight → implicit regularization.

- **Marking Scheme (6 marks total):**
  - 2 marks: Explaining that the second-order term enables a closed-form optimal leaf weight
  - 2 marks: Explaining the adaptive step size / Newton-method analogy
  - 1 mark: Connecting $h_i$ in the denominator to implicit regularization
  - 1 mark: Contrasting clearly with first-order / pseudo-residual approach

- **Expected Depth:** 100–150 words; the student should address *both* computational and optimization advantages.

- **Common Mistakes:** Writing only "it is more accurate" without explaining *why* the second-order term helps. Confusing $g_i$ and $h_i$ definitions.

---

### Q4: Bagging vs Boosting
**Bloom's Level:** Level 2 — *Compare*
**Topic Area:** Ensemble learning foundations
**Marks:** 5

Compare bagging and boosting in terms of: (a) how training data is used, (b) the type of error each primarily reduces, and (c) when one would be preferred over the other.

---
**Answer Key:**

- **Model Answer:**
  **(a) Training data usage:**
  Bagging trains each base learner on an **independent bootstrap sample** (sampling with replacement),
  so learners are trained in parallel with no dependency. Boosting trains each learner **sequentially**,
  with later learners focusing on instances that earlier learners misclassified (re-weighted data) or 
  fitting residuals.

  **(b) Error reduction:**
  Bagging primarily reduces **variance** — averaging many high-variance/low-bias learners cancels out 
  their fluctuations. Boosting primarily reduces **bias** — each step corrects remaining errors, 
  progressively reducing the systematic error.

  **(c) When to prefer each:**
  Prefer **bagging / Random Forest** when: data is noisy, the base learner overfits easily, 
  computational resources are limited (parallelizable), or interpretability of the ensemble is valued.
  Prefer **boosting / XGBoost** when: maximum predictive accuracy matters, dataset is clean and 
  well-preprocessed, and the added regularization mechanisms are properly tuned.

- **Marking Scheme (5 marks total):**
  - 1.5 marks: Correct explanation of parallel-independent (bagging) vs sequential-dependent (boosting) training
  - 1.5 marks: Correctly linking bagging → variance reduction, boosting → bias reduction
  - 2 marks: Reasonable, well-justified preference conditions for each (1 mark each)

- **Expected Depth:** 150–200 words covering all three parts clearly.

- **Common Mistakes:** Saying boosting "reduces variance" (it can increase variance without regularization). Failing to mention the sequential dependency in boosting.

---

## Level 3 — Apply

---

### Q5: Compute Optimal Leaf Weights
**Bloom's Level:** Level 3 — *Calculate*
**Topic Area:** XGBoost leaf weight derivation
**Marks:** 8

Consider an XGBoost tree at step $t$ with the following gradient statistics for three leaves.
Assume $\lambda = 2$.

| Leaf $j$ | $G_j$ (sum of gradients) | $H_j$ (sum of hessians) |
|---|---|---|
| 1 | $-3.6$ | $1.8$ |
| 2 | $+5.4$ | $2.7$ |
| 3 | $-1.2$ | $0.9$ |

**(a)** Compute the optimal leaf weight $w_j^*$ for each leaf.

**(b)** Compute the structure score $\tilde{\mathcal{L}}^*$ for this tree. Assume $\gamma = 0$.

**(c)** Explain the sign of $w_1^*$: what does a negative weight mean in terms of the prediction?

---
**Answer Key:**

- **Model Answer:**

  **(a)** Using $w_j^* = -G_j / (H_j + \lambda)$:
  - $w_1^* = -(-3.6) / (1.8 + 2) = 3.6 / 3.8 \approx +0.947$
  - $w_2^* = -(+5.4) / (2.7 + 2) = -5.4 / 4.7 \approx -1.149$
  - $w_3^* = -(-1.2) / (0.9 + 2) = 1.2 / 2.9 \approx +0.414$

  **(b)** Structure score: $\tilde{\mathcal{L}}^* = -\frac{1}{2}\sum_j \frac{G_j^2}{H_j + \lambda}$
  - Leaf 1: $G_1^2 / (H_1 + \lambda) = 12.96 / 3.8 = 3.411$
  - Leaf 2: $G_2^2 / (H_2 + \lambda) = 29.16 / 4.7 = 6.204$
  - Leaf 3: $G_3^2 / (H_3 + \lambda) = 1.44 / 2.9 = 0.497$
  - $\tilde{\mathcal{L}}^* = -\frac{1}{2}(3.411 + 6.204 + 0.497) = -\frac{1}{2}(10.112) \approx -5.056$

  **(c)** A negative leaf weight $w < 0$ means the model **decreases** the prediction for samples 
  falling into that leaf. Since gradient $G_j < 0$ means the samples in that leaf are being 
  under-predicted (actual > predicted), a positive correction $w_j^* > 0$ is applied — the model 
  pushes the prediction upward. Leaf 2 has positive gradient ($G_2 > 0$), meaning those samples 
  are over-predicted, so $w_2^* < 0$ pulls the prediction back down.

- **Marking Scheme (8 marks total):**
  - 3 marks: Correct $w_j^*$ for all three leaves (1 per leaf; partial credit 0.5 for correct formula but arithmetic error)
  - 3 marks: Correct structure score (1 per leaf contribution + 1 for correct final sum)
  - 2 marks: Correct and clear explanation for part (c) — identifying direction of correction (1 mark) and linking to sign of $G_j$ (1 mark)

- **Expected Depth:** Show all arithmetic steps for parts (a) and (b); 2–3 sentences for part (c).

- **Common Mistakes:** Forgetting the $-\frac{1}{2}$ factor in the structure score. Not adding $\lambda$ to $H_j$ in the denominator. Misinterpreting the sign of the leaf weight.

---

### Q6: Compute Split Gain
**Bloom's Level:** Level 3 — *Apply*
**Topic Area:** XGBoost split evaluation
**Marks:** 5

A leaf node currently contains gradient statistics $G = 8.0$, $H = 4.0$. A candidate split proposes:
- Left child: $G_L = 3.0$, $H_L = 1.5$
- Right child: $G_R = 5.0$, $H_R = 2.5$

Assume $\lambda = 1.0$ and $\gamma = 0.5$.

**(a)** Compute the Gain for this split. Should the split be accepted?

**(b)** How would increasing $\gamma$ to 2.0 change the decision?

---
**Answer Key:**

- **Model Answer:**
  
  **(a)** Split Gain formula:
  $$\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{G^2}{H+\lambda}\right] - \gamma$$

  Substituting:
  - $\frac{G_L^2}{H_L+\lambda} = \frac{9.0}{2.5} = 3.60$
  - $\frac{G_R^2}{H_R+\lambda} = \frac{25.0}{3.5} = 7.14$
  - $\frac{G^2}{H+\lambda} = \frac{64.0}{5.0} = 12.80$

  $$\text{Gain} = \frac{1}{2}[3.60 + 7.14 - 12.80] - 0.5 = \frac{1}{2}(-2.06) - 0.5 = -1.03 - 0.5 = -1.53$$

  Since Gain $< 0$, the split is **rejected**. The proposed split actually increases the (regularized)
  objective — it does not reduce the loss enough to justify adding complexity.

  **(b)** Since the gain is already $-1.53$ with $\gamma = 0.5$, increasing $\gamma$ would make it even 
  more negative ($-1.03 - 2.0 = -3.03$), so the split remains rejected. More generally, higher $\gamma$ 
  requires a **larger raw gain** to accept a split, leading to shallower trees with fewer leaves.

- **Marking Scheme (5 marks total):**
  - 1 mark: Correctly identifies all three sub-terms
  - 2 marks: Correct arithmetic and final gain value (partial: 1 mark for correct formula setup even with arithmetic error)
  - 1 mark: Correct conclusion (reject because Gain < 0)
  - 1 mark: Correct analysis for part (b)

- **Expected Depth:** Show all steps; one paragraph for part (b).

- **Common Mistakes:** Forgetting the $-\gamma$ term. Concluding the split should be accepted when Gain < 0.

---

## Level 4 — Analyze

---

### Q7: Diagnosing a Failing XGBoost Pipeline
**Bloom's Level:** Level 4 — *Diagnose*
**Topic Area:** Overfitting, evaluation, data leakage
**Marks:** 7

**Scenario (novel):** A data science team at a logistics company trains XGBoost to predict package 
delivery delays. They report:
- Training AUC: **0.997**
- Validation AUC: **0.998**
- Test AUC (3 months later in production): **0.61**

The preprocessing pipeline included:
1. Label-encoding `sender_region` (5,000 unique values) using target mean encoding computed on the full dataset
2. Standard train/val/test split after encoding
3. Feature `delivery_id` included as a numeric column

**Identify at least three distinct problems in this pipeline, explain the mechanism of failure for each, and describe how to fix each one.**

---
**Answer Key:**

- **Model Answer:**

  **Problem 1: Target Leakage via Full-Dataset Mean Encoding**
  *Mechanism:* Mean encoding was computed using the `delay` labels of the **entire dataset** before splitting.
  This means the encoded value for each `sender_region` in the validation/test sets already encodes the 
  average delay rate of those splits — the model "sees" future labels during training, producing 
  unrealistically high AUC.
  *Fix:* Compute target encoding using **only the training fold** (ideally via cross-fold within training).
  Use `category_encoders.TargetEncoder(smoothing=10)` with proper CV loop.

  **Problem 2: Inclusion of `delivery_id` (ID leakage)**
  *Mechanism:* A unique order/delivery ID assigned sequentially often correlates with time (recent orders
  have higher IDs). If delivery delays changed over time (seasonal patterns), the model learns ID → delay 
  as a spurious correlation that vanishes in future data.
  *Fix:* Remove all ID columns. If temporal patterns matter, engineer explicit time features 
  (month, weekday) instead.

  **Problem 3: Evaluation Methodology (No Temporal Split)**
  *Mechanism:* A random train/val/test split on temporal data violates the i.i.d. assumption. 
  The model trains on data from the future relative to some validation points, which is impossible 
  in production. This inflates all reported AUC metrics.
  *Fix:* Use a **time-based split** — train on months 1–8, validate on month 9, test on months 10–12.

- **Marking Scheme (7 marks total):**
  - 2 marks per problem: 1 for correctly identifying the mechanism, 1 for a correct and specific fix
  - Minimum 3 problems required for full marks. Students identifying only 2 problems receive max 5 marks.
  - Partial credit: identifying a problem with vague fix earns 1 mark.

- **Expected Depth:** Each problem should be 3–4 sentences (mechanism + consequence + fix).

- **Common Mistakes:** Identifying overfitting as the only problem (it is a symptom, not the cause). Proposing regularization as a fix for data leakage (regularization cannot fix leakage).

---

### Q8: Feature Importance Inconsistency
**Bloom's Level:** Level 4 — *Examine*
**Topic Area:** Feature importance interpretation, proxy variables
**Marks:** 6

**Scenario (novel):** A credit risk analyst trains XGBoost on a loan application dataset. She ranks 
features by the three built-in importance metrics and notices:

| Feature | Weight | Gain | Cover |
|---|---|---|---|
| `num_credit_inquiries` | 1st | 4th | 2nd |
| `zipcode` | 2nd | 1st | 5th |
| `loan_amount` | 3rd | 2nd | 1st |

She concludes: "Zipcode and loan_amount are the two most important features, so I'll keep them and 
drop num_credit_inquiries."

**Examine the analyst's reasoning. What does the inconsistency between importance metrics suggest about `zipcode`? What additional analysis should be performed before using this model?**

---
**Answer Key:**

- **Model Answer:**
  
  **Examining the inconsistency:**
  `zipcode` ranks 1st by `gain` (high average loss reduction per split) but 5th by `cover` (few samples 
  per split). This pattern indicates that `zipcode` produces high-information splits on **small, specific 
  subgroups** — it is carving out narrow pockets in the feature space with extreme predictions.
  
  This is a warning sign: XGBoost is finding that specific zip codes strongly predict default. 
  But since `zipcode` is not randomly distributed — it correlates strongly with race due to residential 
  segregation — the model is learning a **race proxy**. High `gain` with low `cover` on a geographic 
  feature almost always signals a demographic proxy.

  **Additional analyses required:**
  1. **Disparate Impact Audit:** Compute false positive rate (incorrectly denied loans) disaggregated 
     by race/ethnicity. A fair model should have approximately equal FPR across groups.
  2. **SHAP force plots by demographics:** Check whether SHAP values for `zipcode` are systematically 
     higher for minority applicants.
  3. **Permutation importance with `zipcode` removed:** Train a model without `zipcode` and compare AUC. 
     If performance barely decreases, the feature was providing proxy information, not genuine signal.
  4. **Correlation analysis:** Compute correlation between `zipcode`-encoded values and self-reported race 
     or census demographic data.

- **Marking Scheme (6 marks total):**
  - 2 marks: Correctly interpreting the high-gain/low-cover pattern as small-subgroup carving
  - 2 marks: Identifying `zipcode` as a likely race proxy, with reference to residential segregation
  - 2 marks: Two or more specific, concrete additional analyses (not just "check fairness")

- **Expected Depth:** 200–250 words; must go beyond stating "zipcode might be biased."

- **Common Mistakes:** Simply saying "the metrics disagree, so don't trust any of them." Not connecting the inconsistency to any specific technical explanation.

---

## Level 5 — Evaluate

---

### Q9: Evaluate XGBoost vs Random Forest for Medical Triage
**Bloom's Level:** Level 5 — *Justify*
**Topic Area:** Model selection, tradeoffs in high-stakes settings
**Marks:** 6

**Scenario:** A hospital is building a model to prioritize patients in an emergency department — 
patients ranked as high risk receive a physician faster. The dataset has 50,000 records, 85 features, 
with about 15% positive rate (critically ill). The medical director insists the model must be 
**auditable by physicians** and must demonstrate **equal performance across racial groups** before deployment.

**Evaluate whether XGBoost or Random Forest is the more appropriate choice, given these specific constraints. Your answer must cite specific properties of each method.**

---
**Answer Key:**

- **Model Answer:**
  
  Given the two constraints — physician auditability and demographic fairness — **Random Forest is 
  marginally preferable**, though neither method is ideal, and the final decision depends on what 
  "auditability" specifically requires.

  **In favor of Random Forest for auditability:**
  Random Forest's predictions can be partially explained via majority vote of individual trees. A physician 
  can inspect a single representative tree (with depth 3–4) to understand the general logic, even if 
  the full ensemble is opaque. XGBoost's additive structure makes individual tree inspection less 
  meaningful — each shallow tree contributes a small correction that only makes sense in context.

  However, **XGBoost with SHAP is actually more explainable** at the prediction level — SHAP provides 
  exact, consistent feature attributions per patient. If "auditability" means explaining individual 
  decisions to a physician, XGBoost + SHAP is superior.

  **Regarding fairness:**
  Both methods can amplify historical bias present in the training data. XGBoost's higher predictive 
  power may come at the cost of **fitting group-specific patterns** that encode historical undertreatment 
  of minority patients (e.g., lower reported pain scores for Black patients due to systemic documentation 
  bias). Random Forest, being slightly lower variance, may generalize more consistently across groups.

  **Recommendation:** Use XGBoost with SHAP for explainability, **but require** pre-deployment fairness 
  auditing (equalized FPR across racial groups) as a hard constraint before any clinical use. The model 
  selection is less important than the governance process around it.

- **Marking Scheme (6 marks total):**
  - 1 mark: Reaching a defensible recommendation
  - 2 marks: Referencing specific technical properties of XGBoost (e.g., SHAP, additive structure, higher accuracy)
  - 2 marks: Referencing specific technical properties of Random Forest (e.g., majority vote, individual tree inspection)
  - 1 mark: Addressing the fairness dimension substantively, not as an afterthought

- **Expected Depth:** 250–300 words. Must engage with both constraints explicitly.

- **Common Mistakes:** Recommending XGBoost purely because "it's more accurate" without addressing auditability or fairness. Recommending a single decision tree (off-topic).

---

### Q10: Critique of a Published Deployment (Ethical Dimension)
**Bloom's Level:** Level 5 — *Critique*
**Topic Area:** COMPAS, algorithmic fairness, responsible deployment
**Marks:** 6

**Scenario:** A national corrections authority proposes deploying a gradient-boosted tree model to 
replace COMPAS, trained on 10 years of re-arrest data with 200 features including neighborhood poverty 
index, number of prior arrests, and family criminal history. They claim the new model achieves 
**AUC 0.81** — significantly better than COMPAS's ~0.65 — and therefore should replace human judgment 
in bail hearings.

**Critique this proposal. Address at minimum: (a) whether AUC improvement alone justifies deployment, 
(b) the ethical issues with the specific feature set, and (c) one structural change to the proposal 
that would make deployment more justifiable.**

---
**Answer Key:**

- **Model Answer:**
  
  **(a) AUC improvement alone is insufficient justification:**
  AUC measures discriminatory ability (can the model rank risky vs. safe defendants?) but says nothing 
  about **calibration** (are the probabilities meaningful?), **fairness** (is the ranking equally 
  accurate across racial groups?), or **decision threshold impact** (what false positive rate does 
  AUC 0.81 produce at the operating threshold?). A model with AUC 0.81 that has a 40% FPR for Black 
  defendants vs. 20% for white defendants causes serious harm even while achieving a higher overall AUC 
  than COMPAS. The correct evaluation requires disaggregated performance metrics, not just aggregate AUC.

  **(b) Ethical issues with the feature set:**
  - **`neighborhood poverty index`** is a direct proxy for race due to residential segregation patterns. 
    Including it launders racial discrimination behind an economic variable.
  - **`number of prior arrests`** encodes historical over-policing bias — Black neighborhoods face 
    higher surveillance, producing more arrests for the same underlying behavior, not inherently higher 
    criminality.
  - **`family criminal history`** punishes defendants for circumstances outside their control and 
    may disproportionately affect communities with higher historical incarceration rates.
  All three features amplify the biases already present in training data, producing a feedback loop 
  where biased policing leads to biased training data leads to biased predictions leads to 
  biased future policing.

  **(c) One structural change:**
  Require **mandatory algorithmic impact assessment** before deployment: compute equalized odds 
  (equal FPR and FNR across racial groups) as a hard constraint. If the model cannot satisfy 
  equalized odds within a tolerable margin, it should not be deployed for liberty-affecting decisions. 
  Additionally, the model score should be **one input** to a judge, not a replacement for judgment.

- **Marking Scheme (6 marks total):**
  - 2 marks: Part (a) — articulating that AUC is insufficient (not just stating it, but explaining why)
  - 2 marks: Part (b) — identifying proxy discrimination mechanism for at least 2 features
  - 2 marks: Part (c) — a concrete, specific structural change (not just "add fairness metrics")

- **Expected Depth:** 300–350 words total. The ethical analysis must be mechanistic, not just declarative.

- **Common Mistakes:** Saying "the model is biased" without explaining the mechanism. Proposing only technical fixes (removing features) without addressing governance or decision-making structure.

---

## Level 6 — Create

---

### Q11: Design a Fairness-Constrained Objective Function
**Bloom's Level:** Level 6 — *Design*
**Topic Area:** Custom XGBoost objectives, algorithmic fairness
**Marks:** 7

XGBoost supports custom objective functions through a user-supplied function that returns 
`(gradient, hessian)` for each training instance.

**Design a modified XGBoost objective that penalizes disparity in predicted risk scores between 
a protected group (e.g., race) and the general population. Specifically:**

**(a)** Formulate the custom loss mathematically. Define all notation.

**(b)** Derive the gradient $g_i$ and Hessian $h_i$ for your loss.

**(c)** Discuss one practical limitation of embedding fairness directly in the objective function 
(as opposed to post-processing predictions).

---
**Answer Key:**

- **Model Answer:**
  
  **(a) Formulation:**
  Let $A \subseteq \{1,...,n\}$ be the index set of the protected group and $\bar{A}$ the complement.
  Define $\bar{F}_A = \frac{1}{|A|}\sum_{i \in A} \hat{y}_i$ and 
  $\bar{F}_{\bar{A}} = \frac{1}{|\bar{A}|}\sum_{i \in \bar{A}} \hat{y}_i$.

  The fairness-augmented objective is:

  $$\mathcal{L}_{\text{fair}} = \sum_{i=1}^n \ell(y_i, \hat{y}_i) + \mu \cdot \left(\bar{F}_A - \bar{F}_{\bar{A}}\right)^2$$

  where $\mu \geq 0$ controls the fairness penalty strength. The fairness term penalizes differences 
  in **mean predicted risk** between groups (demographic parity objective).

  **(b) Gradient and Hessian derivation:**
  Let $\Delta = \bar{F}_A - \bar{F}_{\bar{A}}$.

  For the standard cross-entropy loss component $g_i^{\text{loss}} = \hat{y}_i - y_i$, 
  $h_i^{\text{loss}} = \hat{y}_i(1-\hat{y}_i)$.

  For the fairness penalty, define:
  - $c_i = +\frac{1}{|A|}$ if $i \in A$, $c_i = -\frac{1}{|\bar{A}|}$ if $i \in \bar{A}$

  Then $\frac{\partial \Delta}{\partial \hat{y}_i} = c_i$, and:

  $$g_i^{\text{fair}} = 2\mu \Delta \cdot c_i$$
  $$h_i^{\text{fair}} = 2\mu c_i^2 \quad \text{(constant per group)}$$

  Total: $g_i = g_i^{\text{loss}} + g_i^{\text{fair}}$, $h_i = h_i^{\text{loss}} + h_i^{\text{fair}}$

  **(c) Practical limitation:**
  Demographic parity (equal mean predictions) conflicts with **individual fairness and calibration**.
  If the true underlying risk genuinely differs between groups (due to non-discriminatory factors), 
  forcing equal mean predictions creates a model that is miscalibrated — it under-predicts risk for 
  one group and over-predicts for another. Embedding fairness in the objective conflates equal 
  treatment (same procedure) with equal outcomes (same predictions), without accounting for whether 
  outcome differences reflect genuine risk differences or historical discrimination.

- **Marking Scheme (7 marks total):**
  - 2 marks: Correct mathematical formulation with clear notation
  - 3 marks: Correct gradient (2) and Hessian (1) derivation
  - 2 marks: Substantive, specific discussion of the limitation (not just "it might not always work")

- **Expected Depth:** Part (a–b) should show complete math; part (c) should be 100–150 words.

- **Common Mistakes:** Proposing a fairness metric without showing the gradient. Deriving the gradient of only the loss term and ignoring the fairness term's contribution.

---

### Q12: Propose a Federated XGBoost Architecture
**Bloom's Level:** Level 6 — *Propose*
**Topic Area:** Privacy, federated learning, distributed training
**Marks:** 7

**Scenario:** A consortium of 5 hospitals wants to train a shared XGBoost model to predict 
ICU readmission risk. Due to patient privacy regulations (HIPAA), **raw patient data cannot leave 
each hospital's servers**.

**Propose a complete training protocol that enables XGBoost training across these hospitals without 
sharing raw data. Your proposal must address:**

**(a)** What information (if any) can each hospital share?

**(b)** How is the tree-building step modified?

**(c)** What privacy risks remain in your proposed protocol, and how would you mitigate them?

---
**Answer Key:**

- **Model Answer:**
  
  **(a) Shareable information:**
  XGBoost only needs **gradient statistics** ($G_j, H_j$ per leaf candidate) to build each tree, not 
  raw data. Each hospital can locally compute $g_i$ and $h_i$ for its own patients given the current 
  model, then share only the **aggregated** $G_j = \sum_{i \in \text{leaf}_j} g_i$ and 
  $H_j = \sum_{i \in \text{leaf}_j} h_i$ per candidate split, not individual patient gradients.

  **(b) Modified tree-building:**
  A **central coordinator** (or a secure multi-party computation node) aggregates gradient sums 
  across hospitals:
  - Each hospital broadcasts: for every candidate split $(f, \theta)$, its local $(G_L^{(k)}, H_L^{(k)}, G_R^{(k)}, H_R^{(k)})$
  - Coordinator computes: $G_L^{\text{total}} = \sum_k G_L^{(k)}$, similarly for $H$
  - Coordinator evaluates split gain using aggregated totals and selects the best split
  - Optimal leaf weight $w_j^* = -G_j^{\text{total}} / (H_j^{\text{total}} + \lambda)$ is broadcast back
  - Each hospital updates its local model with the shared leaf weights

  This matches the **SecureBoost** protocol (Cheng et al., 2021).

  **(c) Remaining privacy risks and mitigations:**

  | Risk | Mechanism | Mitigation |
  |---|---|---|
  | Gradient inversion attack | Adversarial coordinator can reconstruct samples from gradients | Apply **differential privacy** — add Gaussian noise to gradients before sharing |
  | Model inversion | Final model itself can be queried to infer training data | **Output perturbation**: add noise to final leaf weights before release |
  | Honest-but-curious hospitals | Hospitals can use shared aggregated gradients to infer info about other hospitals' data | **Secure Aggregation**: use cryptographic SMC to sum gradients without any party seeing individual values |

- **Marking Scheme (7 marks total):**
  - 2 marks: Correctly identifying gradient statistics as the sharable unit (not raw data or predictions)
  - 2 marks: Correct description of aggregated split evaluation across hospitals
  - 3 marks: Identifying and proposing mitigations for 3 distinct privacy risks (1 per risk-mitigation pair)

- **Expected Depth:** 300–400 words; the tree-building description should be specific enough that another engineer could implement it.

- **Common Mistakes:** Proposing to share the full trained trees (contains information about training data). Proposing federated averaging (appropriate for neural networks but not for tree-based methods). Identifying privacy risks without proposing specific mitigations.

---

*End of Assessment | Total: 60 marks*

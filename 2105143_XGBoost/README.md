# CSE 329 — Prompt Engineering Assignment
## Ensembles of Trees (XGBoost)

| Field | Value |
|---|---|
| **Student ID** | 2105143 |
| **Topic Number** | 19 (2105143 mod 25 + 1 = 18 + 1 = 19) |
| **Topic Name** | Ensembles of Trees (XGBoost) |
| **LLM Used** | Claude Sonnet (claude-sonnet-4-6) via claude.ai |
| **Submission Date** | 2025 |

---

## Directory Structure

```
2105143_XGBoost/
├── prompts/
│   ├── system_prompt.md       ← Base role + audience + design principles
│   ├── module1.md             ← Lecture note generation prompt
│   ├── module2.md             ← Theory assessment prompt
│   └── module3.md             ← Coding assessment prompt
│
├── outputs/
│   ├── lecture_note.md        ← Full pedagogical lecture note (3 components)
│   ├── theory_assessment.md   ← 12 questions across all 6 Bloom's levels
│   ├── coding_boilerplate.py  ← Student-facing coding assessment
│   └── coding_solution.py     ← Complete instructor solution
│
├── hitl_log/
│   └── hitl_review_log.md     ← Structured review log (10 entries)
│
└── README.md                  ← This file
```

---

## Approach Summary

### Prompt Engineering Techniques Used (5 techniques)

| Technique | Where Applied | How |
|---|---|---|
| **Role Prompting** | system_prompt.md, module3.md | Assigned LLM the role of "expert ML educator" and "senior ML engineer" to shape output register and depth |
| **Chain-of-Thought (CoT)** | module1.md, module2.md | Instructed LLM to reason about prerequisite concepts and common misconceptions BEFORE writing each section |
| **Few-Shot Examples** | module3.md | Provided the exact TODO block format (ID, Bloom's, difficulty, hints, expected behavior) as a one-shot template |
| **Output Structuring** | All modules | Specified exact Markdown structure, table formats, formula notation, and section ordering |
| **Constraint Setting** | All modules | Explicitly listed prohibited behaviors (no generic ethics, no mislabeled Bloom's levels, no magic numbers in code) |

### Design Philosophy

The prompt system is **modular**: the `system_prompt.md` defines the invariant context (role, 
audience, principles), while each module prompt operates independently. Changing the topic 
variable `{{TOPIC}}` in each module prompt is sufficient to reuse the entire system for any 
of the 25 CSE 329 topics.

**Constructive alignment** was enforced by:
1. The lecture note's Skill Component §5 (feature importance types) directly feeds theory 
   assessment Q7–Q8 (Analyze level) and coding task T4.
2. The lecture note's ethics Case Study (COMPAS) directly feeds theory assessment Q10 (Evaluate).
3. The lecture note's mathematical derivations feed theory assessment Q5–Q6 (Apply).

### HITL Process

The HITL review addressed 10 issues across all three modules:
- **4 critical issues** (factual formula error, Bloom's mislabeling, missing ethics questions, 
  2 runtime bugs in code)
- **6 moderate issues** (incomplete answer keys, insufficient pitfall coverage, weak validators)

See `hitl_log/hitl_review_log.md` for full details.

---

## Running the Code

### Requirements
```bash
pip install xgboost==2.0.3 scikit-learn==1.4.0 numpy==1.26.4 \
            pandas==2.1.4 matplotlib==3.8.2 shap==0.44.1
```

### Boilerplate (student version — will raise NotImplementedError)
```bash
python outputs/coding_boilerplate.py
```

### Solution (instructor version — runs end-to-end)
```bash
python outputs/coding_solution.py
```

**Expected output:**
```
Test AUC:        ~0.921
Test F1 (macro): ~0.857
Best round:      ~180
```
Plots saved to `outputs/` directory.

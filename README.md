# Naive Bayes Classification – NBA Player Longevity Prediction

**Author:** Sadiq (Abubakar Jibrin Gunda) · Gunda LobyAI  
**Program:** Data Science & AI Automation  
**Model:** Gaussian Naive Bayes · Binary Classification  

---

## Project Summary

This project builds and evaluates a **Gaussian Naive Bayes (GNB)** classifier to predict whether an NBA player will sustain a career of **5 or more years** based on their early-career statistics.

The goal is to translate a probabilistic ML model into a practical scouting tool — one that front offices and analytics teams can use to efficiently screen large player pools, prioritise human review, and make more defensible roster decisions.

---

## Dataset

| Property | Detail |
|---|---|
| File | `nba_loby_engineered.csv` |
| Rows | 1,340 players |
| Features | 10 continuous statistics |
| Target | `target_5yrs` (binary: 0 = career < 5 yrs, 1 = career ≥ 5 yrs) |
| Class balance | 62.0% positive (long career), 38.0% negative |

### Features Used

| Feature | Description |
|---|---|
| `fg` | Field goal percentage |
| `3p` | Three-point percentage |
| `ft` | Free throw percentage |
| `reb` | Rebounds per game |
| `ast` | Assists per game |
| `stl` | Steals per game |
| `blk` | Blocks per game |
| `tov` | Turnovers per game |
| `total_points` | Cumulative points (engineered) |
| `efficiency` | Points-per-minute efficiency ratio (engineered) |

---

## Modelling Approach

### Why Gaussian Naive Bayes?
- All 10 features are continuous — GNB's Gaussian likelihood assumption is appropriate
- Fast to train, interpretable prior/posterior probabilities
- Well-suited for a first-pass scouting screen across large player populations
- Probabilistic outputs enable player ranking, not just binary classification

### Pipeline
1. **Load & validate** the dataset (confirm `target_5yrs` as target; check for nulls)
2. **EDA** — distribution plots by class, correlation heatmap
3. **Train/test split** — 80/20, stratified by class
4. **Fit GNB** on training set
5. **Evaluate** using Confusion Matrix, Precision, Recall, Accuracy
6. **Analyse** the independence assumption against the correlation matrix
7. **Interpret** feature importance via class-conditional mean separation
8. **Export** prediction probabilities for scouting integration

---

## Final Performance Metrics

| Metric | Score |
|---|---|
| **Precision** | **80.0%** |
| **Recall** | **55.4%** |
| **Accuracy** | **63.8%** |

**Confusion Matrix (268-player test set):**

|  | Predicted Short | Predicted Long |
|---|---|---|
| **Actual Short** | 79 ✅ | 23 ❌ |
| **Actual Long** | 74 ❌ | 92 ✅ |

---

## Top Predictive Features

Ranked by absolute difference in class-conditional means (GNB's internal signal strength):

| Rank | Feature | Direction |
|---|---|---|
| 1 | `total_points` | Long-career players score ~278 more points |
| 2 | `fg` | Long-career players shoot ~2.8% better |
| 3 | `ft` | Long-career players shoot ~2.2% more from the line |
| 4 | `reb` | Long-career players grab ~1.3 more rebounds/game |
| 5 | `ast` | Long-career players dish ~0.6 more assists/game |

**Key insight:** Cumulative scoring volume (`total_points`) dominates all other features, reflecting that players who get more minutes in their early seasons are more likely to have established roles — a strong indicator of career survival.

---

## Independence Assumption Analysis

Naive Bayes assumes all features are **conditionally independent** given the class label. This assumption is **violated** in basketball data:

| Feature Pair | Correlation | Implication |
|---|---|---|
| `total_points` ↔ `fg` | Strong positive | Double-counts scoring signal |
| `total_points` ↔ `ft` | Moderate positive | Free-throw scoring inflates longevity signal |
| `reb` ↔ `blk` | Moderate positive | Big-man archetype captured twice |
| `ast` ↔ `tov` | Moderate positive | Playmaker role double-weighted |

**Consequence:** The model may over-estimate confidence in players who are high across correlated categories. Treat GNB probability outputs as **rankings**, not calibrated probabilities.

---

## Scouting Integration Recommendations

```
Step 1  Run GNB on full prospect pool → rank by prob_long_career
Step 2  Auto-exclude bottom 25% (high-confidence short-career) — save scout hours
Step 3  Human review focuses on top 75%, weighted by model score + positional context
Step 4  For final decisions: supplement GNB with XGBoost or Random Forest to recover missed talent (reduce FN)
Step 5  Refresh model annually with latest season data
```

**Trust the model when:** Screening 100s of undrafted or G-League players; comparing similar prospects head-to-head.

**Override the model when:** Injury history explains low stats; positional role doesn't match statistical profile; high-upside athletic prospect with limited NBA sample.

---

## Repository Structure

```
naive_bayes_nba/
├── naive_bayes_nba.ipynb        # Main notebook (all cells executed)
├── nba_loby_engineered.csv      # Dataset
├── nba_gnb_predictions.csv      # Model predictions with probabilities
├── confusion_matrix.png         # Confusion matrix visualisation
├── feature_distributions.png    # EDA: distributions by class
├── correlation_heatmap.png      # Feature correlation matrix
├── feature_importance.png       # Class-mean separation chart
├── performance_metrics.png      # Precision / Recall / Accuracy bar chart
└── README.md                    # This file
```

---

## Limitations

1. **Violated independence** — correlated features inflate posterior probabilities
2. **55% Recall** — nearly half of genuine long-career players are missed by the model
3. **No positional context** — a rim-protecting center and a 3-point specialist face the same feature evaluation
4. **Binary oversimplification** — a 15-year All-Star and a 5-year bench player are both labelled `1`
5. **Era sensitivity** — statistical norms shift (e.g., 3-point volume); model accuracy degrades without retraining

---

*Built with Python · Scikit-learn · Pandas · Matplotlib · Seaborn*  
*Gunda LobyAI — AI Automation & Data Solutions · Kano, Nigeria*

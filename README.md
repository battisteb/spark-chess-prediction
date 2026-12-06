# Predicting chess results at scale: 6.25M Lichess games with Spark and Hadoop

End-to-end data science pipeline on **6.25 million chess games (4.4 GB CSV)**: ingestion into HDFS, exploratory
analysis, feature engineering on player history, model training with Spark MLlib, honest evaluation against a
strong baseline, and a FastAPI prediction service. Everything runs locally in Docker (HDFS + YARN + Spark + API).

**Question.** Before a game starts (players, ratings, recent form, time control, opening), what is the probability
that White wins? The baseline to beat is the **Elo formula** itself, which needs no training at all.

## Key findings

| Model (test set: 1.57M games played after July 24, time-based split) | Trained on | ROC-AUC | Accuracy |
|---|---:|---:|---:|
| Elo formula (no learning) | n/a | 0.7198 | 65.4% |
| Random Forest | 446k games | 0.7148 | 65.3% |
| Gradient-boosted trees | 446k games | 0.7203 | 65.5% |
| Logistic regression | 446k games | 0.7231 | 65.7% |
| **Logistic regression** | **4.4M games** | **0.7234** | **65.7%** |

* **The Elo formula is a very strong baseline.** Recent player history, time control, opening and first moves add
  only +0.004 ROC-AUC. I report this instead of hiding it: most of the signal is already in the rating gap.
* **Where the model does help: calibration.** The Elo formula is overconfident when the rating gap is large; the
  model's probabilities match observed win rates more closely.
* **More data did not mean a better model.** Training time grows roughly linearly, but ROC-AUC plateaus at
  **5% of the data** (0.7226 with 223k games vs 0.7234 with 4.4M).
* **No leakage by design.** Player-history features only use games played *before* the game being predicted
  (window functions over 12.5M player-game rows), and the train/test split is by date, not random.

| Step (6.25M games) | Time |
|---|---:|
| Copy CSV into HDFS | 9 min 42 s |
| **Hadoop MapReduce**: statistics per opening | 7 min 31 s |
| **Spark on CSV**: same aggregation | 1 min 04 s |
| **Spark on Parquet**: same aggregation | 12 s |
| Spark: player history (window functions, 12.5M rows) | 3 min 30 s |
| Logistic regression on 4.4M games | ~3.5 min |

Converting the raw CSV to Parquet shrank it from **4.4 GB to 173 MB** and made the same query ~38x faster than
MapReduce.

![Observed White score vs the Elo formula, overall and by time control](figures/elo_vs_resultat.png)
*Observed share of White wins vs rating gap (dots, size = number of games) against the Elo formula (dashed),
overall and per time control. Real results are flatter than Elo predicts at large rating gaps.*

![Calibration of the Elo formula vs the logistic regression](figures/calibration.png)
*Calibration on the test set: predicted probability vs observed win rate. The model (orange) sits on the
diagonal; the Elo formula (blue) is overconfident at both ends.*

![Training time and ROC-AUC vs share of training data](figures/passage_echelle.png)
*Scaling: training time vs share of the training data, and test ROC-AUC, which plateaus early.*

(Figure labels are in French: the project was built for a French engineering course.)

## Pipeline

```
 ┌──────────────────────────── docker compose ────────────────────────────┐
 │  namenode + datanode (HDFS)          resourcemanager + nodemanager (YARN) │
 │  spark : Jupyter + PySpark + Hadoop client   ->  hdfs://namenode:8020     │
 │  api   : FastAPI + PySpark, POST /predict and a web form                  │
 └──────────────────────────────────────────────────────────────────────────┘
 raw CSV (HDFS) -> bronze Parquet (typed, moves parsed) -> silver (cleaned, deduplicated, features)
               -> player history (no look-ahead) -> Spark ML Pipeline -> evaluation -> saved model -> API
```

* **Exploratory analysis:** rating gap vs result, openings, time controls, player activity.
* **Models:** logistic regression, random forest, gradient-boosted trees, cross-validation; evaluation by ROC-AUC,
  accuracy, calibration, per time control, plus an ablation of feature groups.
* **Tests (pytest):** MapReduce job, move parsing, filters, leakage-free player history, time split, API.

## A second, smaller case: who drops out of an endurance race?

The same pipeline applied to [Endurance DNF](https://www.kaggle.com/datasets/sergionefedov/endurance-dnf-will-they-finish)
(60,000 marathon, Ironman and ultra entries): predict whether an athlete will not finish.

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| Naive baseline ("everyone finishes") | 0.500 | 0.158 |
| Random Forest | 0.804 | 0.443 |
| Gradient-boosted trees | 0.825 | 0.483 |
| **Tuned logistic regression (cross-validation)** | **0.834** | **0.503** |

* Beats the dataset author's own reference (~0.81 ROC-AUC) and stays discriminative **within each race type**
  (0.73 to 0.78 from marathon to 100 miles).
* The simplest model wins because the effects are additive: heat, missed training sessions and a fast start raise
  the risk; carbohydrate intake, longest training run and training volume lower it.

![Drop-out risk factors](figures/facteurs_course.png)

## Stack

Python, PySpark (DataFrame, SQL, MLlib), Hadoop HDFS / YARN / MapReduce (Streaming), Parquet, pandas, matplotlib,
FastAPI, Docker Compose, pytest.

## Code and run it

The full code, executed notebooks, tests and Docker setup live in
[battisteb/TP3_ID04](https://github.com/battisteb/TP3_ID04): [`Big/`](https://github.com/battisteb/TP3_ID04/tree/main/Big)
(chess) and [`Small/`](https://github.com/battisteb/TP3_ID04/tree/main/Small) (endurance races).
Requirements: Docker Desktop with 8 GB of memory and ~15 GB of free disk.

```bash
git clone https://github.com/battisteb/TP3_ID04.git
cd TP3_ID04/Big
python src/telecharger_donnees.py   # downloads the public Kaggle dataset
docker compose up -d --build
```

Jupyter on <http://localhost:8888>, HDFS on <http://localhost:9870>, YARN on <http://localhost:8088>, API on
<http://localhost:8000> once the notebook has run.

*Built for the "Big Data Foundations and Applications" course (Polytech Marseille, 2026). Notebooks and code
comments are in French; this page summarizes them in English.*

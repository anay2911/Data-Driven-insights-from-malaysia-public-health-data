# FitTrackr

**Data-driven insights on the impact of fitness trends on public health in Malaysia.**

An interactive analytics dashboard that combines national health survey data with
the geography of fitness facilities, to ask a question the two datasets cannot
answer on their own: *does physical access to gyms relate to metabolic health
outcomes, once you already know someone's clinical markers?*

Final-year project, Bachelor of Information Technology (Hons.), Universiti
Teknologi MARA (UiTM), 2025-2026.

---

## The question

Malaysia has a rising fitness industry and, at the same time, persistently poor
population health outcomes - over half of adults are overweight or obese and
roughly three in ten are physically inactive (NHMS 2019). Fitness engagement and
health outcomes are clearly not moving together.

National survey data is published as static reports every few years, and fitness
platform data sits in silos. Neither view lets you filter by demographics, look
at a single state, or ask whether the built environment matters. FitTrackr
combines them into one queryable surface.

**Live demo:** https://data-driven-insights-from-malaysia-public-health-data-rgbg6app.streamlit.app/

## What it does

| View | What it shows |
| --- | --- |
| **Executive overview** | Headline indicators, plus a KMeans clustering of states into policy tiers |
| **Clinical analysis** | Diabetes, obesity and abdominal obesity broken down by age and gender |
| **Correlations** | Multivariate correlation matrix across clinical, dietary and environmental variables |
| **Geospatial map** | Facility markers and density heatmap over Malaysia, filterable by star rating |
| **Risk checker** | Per-user metabolic risk from both models side by side, with contextual guidance |

## Screenshots

> Taken from the live demo, which runs on the **synthetic sample data**. The
> figures shown are illustrative, not findings. The real analysis runs against
> the NHMS extract locally - see [Data and privacy](#data-and-privacy).

### Executive overview

States are clustered into three policy tiers on infrastructure, utilisation and
obesity rate. Cluster labels are assigned by sorting on mean BMI rather than
taken from raw KMeans indices, so "Tier 1" always means best-performing and the
labelling stays stable across runs.

![Executive overview](docs/screenshots/01-executive-overview.png)

### Clinical analysis

Diabetes, obesity and abdominal obesity broken down by age band and gender, with
plain-language explanations beside each chart for non-technical readers.

![Clinical analysis](docs/screenshots/02-clinical-analysis.png)

### Correlation matrix

![Correlation matrix](docs/screenshots/03-correlation-matrix.png)

### Geospatial facility map

Facility markers and density heatmap over Malaysia, filterable by minimum star
rating, with per-state distribution alongside.

![Geospatial map](docs/screenshots/04-geospatial-map.png)

### Risk checker

Both Random Forest models are surfaced side by side - biological risk from
clinical markers alone, and environmental risk once per-state gym density is
added - so the effect of the built environment is legible directly in the output
rather than buried in a metric.

![Risk checker](docs/screenshots/05-risk-checker.png)

## The modelling approach

Rather than training one model and reporting a number, FitTrackr trains **two
Random Forest classifiers on the same target** and compares them:

- **Model A - bio-clinical baseline.** BMI, diastolic blood pressure, ethnicity
  and daily water intake.
- **Model B - bio-clinical plus environment.** The same features, plus
  per-state `Gym_Density` derived from the facilities dataset.

The comparison isolates a single question: does knowing how much fitness
infrastructure surrounds a person add predictive signal beyond what their own
clinical markers already tell you? Both models use balanced class weights to
handle the skew in the risk target, and the risk checker renders both outputs
side by side so the difference is legible to a non-technical reader.

### What the evaluation found

Evaluating this properly turned up a problem worth reporting rather than
quietly fixing. The dashboard's original target, `Metabolic_Health_Risk`, scored
a perfect 1.000 on every metric and every fold - because it is a recoding of
`BMI_Score >= 30`, the WHO obesity threshold, while BMI was also being fed in as
a predictor. The model was recovering the labelling rule, not predicting
anything.

Re-run against `Diabetes_Status`, a diagnosis made independently of the
predictors, with every feature that could leak a diagnosis excluded and listed:

| Metric | Clinical + lifestyle | + gym density |
| --- | --- | --- |
| ROC-AUC | 0.744 | 0.754 |
| F1 (diabetes) | 0.530 | 0.538 |
| 5-fold CV F1 | 0.531 | 0.528 |

**The answer to the project's question is no.** On a single held-out split the
environmental feature looks marginally helpful, but the gain does not survive
cross-validation - average F1 across five folds actually falls. State-level gym
density carries no signal beyond what clinical and lifestyle factors already
explain, which is unsurprising given that every respondent in a state shares one
density value regardless of how far they actually live from a facility.

Full results, feature importances and the exclusion list:
**[docs/model-evaluation.md](docs/model-evaluation.md)**

> Note: the deployed dashboard's risk checker still uses the original
> `Metabolic_Health_Risk` target, so treat its output as a demonstration of the
> interface rather than a validated prediction. Retargeting it is the next
> planned change.

A separate **KMeans** pass (k=3) segments states into policy tiers on
infrastructure, utilisation and obesity rate. Because raw cluster indices are
arbitrary, the clusters are re-labelled by sorting on mean BMI, which keeps
"Tier 1: High Efficiency" meaningful and reproducible between runs.

### Feature engineering

Facility records are aggregated to state level and joined onto the health
records, producing `Gym_Density`, `Avg_Gym_Rating` and `Avg_Gym_Traffic`. The
facility set is filtered before aggregation - an exclusion list strips salons,
spas, retail and hospitality entries that pollute a naive "fitness" category
search, so density reflects actual training facilities.

---

## Data and privacy

**The real dataset is not in this repository, by design.**

The analysis runs on NHMS individual-level respondent records: age, gender,
ethnicity, marital status, household income, state, and clinical readings for
glucose, blood pressure and cholesterol. That is health microdata about real
people. Those columns in combination are enough to re-identify individuals, and
NHMS individual-level data is released under application rather than as open
data.

So the repository splits the two apart:

```
data/            real NHMS extract - git-ignored, never published
data/sample/     synthetic fixtures - committed, safe to share
```

`tools/make_sample_data.py` generates the fixtures. Each synthetic row is built
by drawing every column independently from the real column's observed values,
conditioned on the risk label for the modelling dataset so the predictors keep a
plausible relationship with the target. The joint structure that would make a
row identifiable is destroyed by construction, and real respondent identifiers
are discarded and replaced. No real record survives into the published files.

The dashboard detects which source it is running on and shows a banner when the
figures are illustrative.

The facilities dataset contains public business listings - names, categories,
ratings and coordinates - and no personal data, so it ships as-is.

---

## Running it

```bash
git clone https://github.com/muhdajimmeh-byte/fittrackr.git
cd fittrackr
pip install -r requirements.txt
streamlit run app.py
```

Out of the box this runs on the synthetic sample. If you have the real extract,
drop the three CSVs into `data/` and the app will pick them up automatically.

To regenerate the fixtures from a real extract:

```bash
python tools/make_sample_data.py
```

## Built with

Python · Streamlit · pandas · scikit-learn · Plotly · Folium

## Method

Developed under **CRISP-DM** (business understanding → data understanding → data
preparation → modelling → evaluation → deployment), with **RAD** iteration on the
dashboard interface.

## Data sources

- National Health and Morbidity Survey (NHMS) 2019 / 2022 - Institute for Public
  Health, Ministry of Health Malaysia
- WHO Global Health Observatory
- Fitness facility listings with geocoordinates, ratings and traffic scores

## Author

Muhammad Azim Bin Mohamad Azam - [LinkedIn](https://www.linkedin.com/in/muhammad-azim-bb9791411/)

Supervised by Dr. Nur'Aina Binti Daud, Faculty of Computing and Mathematical
Sciences, UiTM.

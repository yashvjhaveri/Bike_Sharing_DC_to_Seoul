# Bike-Sharing Demand: From Washington DC to Seoul

Can a bike-rental demand model trained in one city be trusted in another? This project trains an hourly demand model on Washington DC (Capital Bikeshare, 2011 to 2012), transfers it unchanged to Seoul (2017 to 2018), works out where and why it fails, and measures how many weeks of local Seoul data are needed before the forecasts become reliable.

**Author:** Yash Jhaveri (MISIS M01107823)
**Course:** CST 4215, Final Hackathon

---

## Key results

| Stage | RMSLE |
|---|---|
| DC baseline (mean per hour x working day), Oct to Dec 2012 | 0.604 |
| DC tuned LightGBM, Oct to Dec 2012 | **0.564** |
| Same DC model applied unchanged to Seoul | 1.947 |
| Seoul test months, DC model + 1-week correction factor | **0.577** |
| Seoul test months, Seoul-only reference model | 0.491 |
| Seoul test months, DC + 24 Seoul weeks retrained (city flag) | **0.501** (within 10% of reference) |

**Findings**

- Seoul rents about **4.6 times** more bikes than the DC model predicts. The largest errors are summer evenings (18:00 to 22:59, about +1,534 bikes per hour) and warm hours (23 to 28 °C, about +981 bikes per hour).
- I predicted winter would be the worst season, because Seoul's winter is colder than anything in the DC data. It turned out to be the **best** season. A tree-based model extrapolates flat, and that flat value is a sensible low guess for very cold hours. The real problems are a level shift and a different daily rhythm (Seoul keeps riding late into the evening), and both grow with demand.
- **One week** of Seoul data, used to rescale the DC predictions by hour and working day, cuts the RMSLE on the test months from 2.09 to 0.58.
- **About 24 weeks** of Seoul data are needed before a retrained model comes within 10% of a model built purely on Seoul data. At about 27 weeks it beats that model.

![Extended learning curve](figures/task3_4_extended_learning_curve.png)

---

## Approach

The modelling deliberately starts simple and is refined step by step.

**Task 1: Prepare and explore**
- Load both datasets, compare hourly riding patterns on working and non-working days.
- Convert DC's normalised weather columns to physical units so they match Seoul.
- Remove Seoul hours when the system was not operating (all 295 zero-rental hours).
- Separate DC's year-on-year growth (x1.644) from its seasonal cycle.

**Task 2: Model Washington DC**
- Shared feature set for both cities: hour, working day, holiday, season, temperature (°C), humidity (%), wind speed (m/s), rain flag.
- Time-based split: train up to 30 Sep 2012, test Oct to Dec 2012, seed 42.
- Models: (A) baseline mean per hour x working day, (B) LightGBM on `log(1 + count)` with default settings, (C) LightGBM tuned with `TimeSeriesSplit` (5 folds).

**Task 3: Transfer to Seoul**
- Apply the saved DC model unchanged to every Seoul operating hour.
- Diagnose the residuals by hour x season and by temperature.
- Adapt it using the first k weeks of Seoul data, (a) with a correction factor and (b) by retraining, and compare both with a Seoul-only reference model.

---

## Decisions and changes of approach

Every point where the first attempt did not work is documented in the notebook. The main ones:

| Issue | What I first tried | What I changed to, and why |
|---|---|---|
| DC temperature scale | Bundled Readme: `temp x 41` | UCI hourly formula `temp x 47 - 8`. The x41 rule means DC never went below 0.8 °C in two winters, which is not credible |
| DC wind speed | Units not stated | Treated as km/h (`x 67 / 3.6` to get m/s); 67 m/s would be hurricane force |
| Season | Each dataset's own column | Rebuilt from the month in both. DC uses astronomical boundaries, Seoul uses whole months |
| Seoul rain flag | Rainfall or snowfall | Rainfall only. `Snowfall_cm` behaves like snow lying on the ground (melting through dry hours) |
| Retraining with Seoul weeks | Append Seoul rows to DC rows | Add a `city` flag. Without it the Seoul rows are drowned out by about 15,000 DC rows |
| Weeks searched | k = 1, 2, 4, 8 | Extended to k = 1 to 39, because no k up to 8 met the target |

---

## Repository structure

```
.
├── Bike_Sharing_DC_to_Seoul.ipynb   # full analysis, Tasks 1 to 3
├── requirements.txt
├── figures/                          # plots saved by the notebook
├── data/                             # place the dataset files here (not included)
└── README.md
```

---

## How to run

### Google Colab (recommended)
1. Open `Bike_Sharing_DC_to_Seoul.ipynb` in Colab.
2. Upload `bike_sharing_dataset.zip` and `seoul_bike_sharing_demand.zip` (or the extracted `hour.csv` and `SeoulBikeData.csv`) to the Colab file pane.
3. Choose **Runtime > Run all**. If the files are not found, an upload dialog opens.

### Locally
```bash
git clone <this-repo-url>
cd <repo-folder>
pip install -r requirements.txt
# put hour.csv, day.csv and SeoulBikeData.csv (or the two zips) in data/
jupyter notebook Bike_Sharing_DC_to_Seoul.ipynb
```

The notebook searches the working folder and its subfolders for the data files and extracts any zip files it finds. A full run takes under a minute on a laptop.

**Outputs written by the notebook**
- `dc_lgbm_model.joblib`: the tuned DC model
- `seoul_residuals_unchanged_dc_model.csv`: residual for every Seoul operating hour
- `figures/*.png`: all plots

---

## Data

| Dataset | Source | Period | Rows |
|---|---|---|---|
| Bike Sharing (Capital Bikeshare, Washington DC) | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/275/bike+sharing) | 2011-01-01 to 2012-12-31 | 17,379 hourly records |
| Seoul Bike Sharing Demand | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) | 2017-12-01 to 2018-11-30 | 8,760 hourly records |

The datasets are not redistributed here; download them from the links above. The Seoul dataset is licensed under CC BY 4.0. See the UCI page for the terms of the DC dataset.

**Original papers**
- Fanaee-T, H. and Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*.
- Sathishkumar V E, Park, J. and Cho, Y. (2020). Using data mining techniques for bike sharing demand prediction in metropolitan city. *Computer Communications*.

---

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, matplotlib, seaborn, joblib, Google Colab.

---

## Gallery

| Hourly riding patterns | Residual heatmap (Seoul) |
|---|---|
| ![Hourly profiles](figures/task1_2_hourly_profiles.png) | ![Residual heatmap](figures/task3_2_residual_heatmap.png) |
| **Thanksgiving week, DC** | **A week in Seoul, unchanged DC model** |
| ![Thanksgiving week](figures/task2_5_thanksgiving_week.png) | ![Seoul week](figures/task3_1_seoul_week.png) |

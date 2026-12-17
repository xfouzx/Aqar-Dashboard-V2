 # Saudi Real-Estate Analytics and Price Prediction (aqar.fm)

A Streamlit dashboard that explores Saudi residential **asking prices** from aqar.fm listings and
uses machine learning to estimate the asking price of an apartment, villa or floor.

**Live app:** https://saudi-dashboard-analytics.streamlit.app

## Files
| File | Purpose |
|---|---|
| `app.py` | The whole project: data cleaning, model training, evaluation and the dashboard |
| `aqar_fm_listings_cleaned.csv` | The aqar.fm listings data |
| `requirements.txt` | Python libraries |
| `test_dashboard.py` | Automatic check that every page and button works |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
The models train automatically the first time the app opens and are then cached.
To check every page: `python test_dashboard.py`

## Data preparation
- Keep residential **sale** listings only (apartments, villas, floors).
- Remove columns calculated from the price (e.g. `meter_price`, instalment prices) to avoid data leakage.
- Remove repeated listing IDs (the most recent version is kept).
- Fixed project limits: area 20–5,000 m² and price ≥ 100,000 SAR.
- High but valid prices are **kept**, so the test reflects the real market.
- Possible repeated listings (same location, type, area and price) are flagged, not deleted.
- Missing values are filled inside the model pipeline, using training data only.

## How the models are evaluated
Nearby listings (for example, flats in the same building) are very similar. If one is in the training data
and its neighbour is in the test data, the model looks better than it really is.
To prevent this, listings are grouped by location (~100 m grid cells) and **each group goes to only one part**:

| Part | Share (approx.) | Used for |
|---|---|---|
| Training | 60% | Fitting the models and 5-fold group cross-validation |
| Calibration | 20% | Price range (90% interval) and feature importance |
| Test | 20% | Final scores, on locations the model has never seen |

The best model is chosen by cross-validation, **before** looking at the test set.
Because the test uses completely new locations, the scores are lower than a random 80/20 split would give,
but they are a more honest measure of real performance.

## Models
| Task | Model(s) |
|---|---|
| Price prediction (regression) | Linear Regression (baseline), Decision Tree, Random Forest, Random Forest without street width |
| Price category (classification) | Decision Tree: Low / Medium / High, depth chosen by cross-validated macro F1 |
| Market segments (clustering) | K-Means on area, price and bedrooms, with Elbow and Silhouette charts |

**Best price model:** Random Forest, test R² ≈ 0.88 and average error (MAPE) ≈ 14%.

## Dashboard pages
1. **Overview** – key numbers and main charts
2. **Data Preparation** – cleaning steps, missing values, data split
3. **Market Explorer** – filters, map, area vs price, top districts, amenities, CSV download
4. **Model Results** – model comparison, actual vs predicted, errors by type and city, feature importance, uncertainty
5. **Price Predictor** – estimated price, 90% price range, comparison with similar listings in the same area
6. **Classification** – accuracy, F1, confusion matrix, decision tree and rules
7. **Clustering** – Elbow, Silhouette, cluster summary and charts
8. **Insights** – interactive findings: prices, geography, size and amenities, data quality, model performance

## Limitations
- Prices are **asking prices**, not completed sales.
- About 60% of listings are in Riyadh, so results may not apply equally to all cities.
- Building age and finishing quality are not in the data.
- Results show associations, not causes.

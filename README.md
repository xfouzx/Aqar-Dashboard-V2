# Aqar-Dashboard-V2
Saudi Real Estate Analytics and Price Prediction
# Saudi Real-Estate Price Dashboard (aqar.fm)

Predicts the sale price of apartments, villas and floors in Saudi Arabia from aqar.fm listings,
and explores the market in a Streamlit dashboard.

## Files
- `app.py` – the whole project: cleaning, model training, evaluation and dashboard
- `aqar_fm_listings_cleaned.csv` – the scraped data
- `requirements.txt` – libraries

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
The models train automatically the first time the app opens (about 10 seconds), then they are cached.

## Pages
1. **Overview** – key numbers and the main charts
2. **Data Preparation** – every cleaning step and missing values
3. **Market Explorer** – filters, map, area vs price, top districts, amenities, CSV download
4. **Model Results** – Linear Regression vs Decision Tree vs Random Forest, actual vs predicted, errors, feature importance
5. **Price Predictor** – enter a property and get an estimated price
6. **Classification** – Decision Tree that predicts the price category (Low / Medium / High): accuracy, confusion matrix, tree diagram and rules
7. **Clustering** – K-Means market segments: elbow method, silhouette score, cluster summary and charts
8. **Insights** – findings, limitations and recommendations

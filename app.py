#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Saudi Real-Estate Price Dashboard (aqar.fm asking-price data).
Run: streamlit run app.py
Place aqar_fm_listings_cleaned.csv beside this file, or set AQAR_DATA_PATH.

File layout
-----------
  Settings ............ constants: property types, colours, features
  Helpers ............. chart styling, number formatting
  1. load_and_clean ... read the CSV and clean it
  2. split_data ....... training / calibration / test split by location
     make_pipeline .... preprocessing + model
     train_models ..... regression models, cross-validation, price range
     train_classifier . decision-tree classification (Low / Medium / High)
  Summary helpers ..... tables and ranked charts used by the pages
  Pages ............... 3. Overview  4. Data Preparation  5. Market Explorer
                        6. Model Results  7. Price Predictor  8. Classification
                        9. Clustering  10. Insights
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
    accuracy_score,
    confusion_matrix,
    classification_report,
    silhouette_score,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree
from sklearn.cluster import KMeans

st.set_page_config(page_title="Saudi Real-Estate Prices", page_icon="🏠", layout="wide")
TYPE_NAMES = {"apartment": "Apartment", "villa": "Villa", "floor": "Floor"}
TYPE_COLORS = {"Apartment": "#2563a5", "Villa": "#bc5c25", "Floor": "#16816e"}
INK, GRID, BLUE = "#23364d", "#e9eef4", "#2563a5"
LEAKAGE_COLS = [
    "meter_price",
    "price_2_payments",
    "price_4_payments",
    "price_12_payments",
    "rnpl_monthly_price",
    "price_per_m2",
]
AMENITIES = {
    "furnished": "Furnished",
    "ac": "Air conditioning",
    "lift": "Lift",
    "maid_room": "Maid room",
    "driver_room": "Driver room",
    "pool": "Pool",
    "basement": "Basement",
    "backyard": "Backyard",
    "duplex": "Duplex",
    "private_roof": "Private roof",
}
NUM_FEATURES = [
    "area_sqm",
    "num_bedrooms",
    "num_bathrooms",
    "street_width",
    "latitude",
    "longitude",
]
CAT_FEATURES = ["property_type", "city", "district"]
FEATURES = NUM_FEATURES + list(AMENITIES) + CAT_FEATURES
SEED = 42
GRID_DECIMALS = 3  # approx. 100 m, not a verified building ID
INTERVAL_LEVEL = 0.90
DATA_PATH = Path(
    os.environ.get("AQAR_DATA_PATH", str(Path(__file__).with_name("aqar_fm_listings_cleaned.csv")))
)


def sar(x):
    return f"{x:,.0f} SAR"


def show_chart(fig, caption):
    # Consistent chart styling; keep units, sample sizes and captions explicit.
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=13, color=INK),
        title=dict(x=0.02, xanchor="left", font=dict(size=19, color=INK)),
        margin=dict(t=68, b=48, l=25, r=28),
        legend_title_text="",
        hoverlabel=dict(bgcolor="white", font_size=13, font_color=INK),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    fig.update_xaxes(automargin=True, gridcolor=GRID, zerolinecolor="#bac7d5")
    fig.update_yaxes(automargin=True, gridcolor=GRID, zerolinecolor="#bac7d5")
    fig.update_traces(cliponaxis=False, selector=dict(type="bar"))
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}},
    )
    st.caption(caption)


def normalise_binary(s):
    # Unknown is not automatically interpreted as absence of an amenity.
    return (
        s.astype("string")
        .str.strip()
        .str.lower()
        .map(
            {
                "true": 1.0,
                "false": 0.0,
                "yes": 1.0,
                "no": 0.0,
                "1": 1.0,
                "0": 0.0,
                "1.0": 1.0,
                "0.0": 0.0,
            }
        )
        .astype(float)
    )


def location_groups(df):
    lat, lon = df["latitude"], df["longitude"]
    valid = lat.notna() & lon.notna() & lat.between(-90, 90) & lon.between(-180, 180)
    valid &= ~((lat == 0) & (lon == 0))
    g = "district:" + df["city"] + "|" + df["district"]
    g = g.astype(str)
    g.loc[valid] = (
        "grid:"
        + lat[valid].round(GRID_DECIMALS).astype(str)
        + "|"
        + lon[valid].round(GRID_DECIMALS).astype(str)
    )
    return g


# 1. Deterministic eligibility checks only. Never compute price quantiles on the full data
# to screen the future test cases. Extreme *valid* asking prices remain in evaluation.
@st.cache_data
def load_and_clean(path, file_mtime_ns=None):
    df = pd.read_csv(path, low_memory=False)
    steps = [("Raw data", len(df), "Listings supplied from aqar.fm")]
    df = df.drop(columns=LEAKAGE_COLS, errors="ignore")
    steps.append(("Remove target-derived columns", len(df), "Keep these out of all model inputs"))
    if "property_type" not in df and "category_ga_property_category" in df:
        df = df.rename(columns={"category_ga_property_category": "property_type"})
    required = ["price", "area_sqm", "property_type", "sale_type", "city", "district"]
    missing = [c for c in required if c not in df]
    if missing:
        raise ValueError(f"Required CSV columns missing: {', '.join(missing)}")
    if "id" in df:
        known = df["id"].notna() & df["id"].astype(str).str.strip().ne("")
        if "last_update" in df:
            # Keep the most recent record for each known listing ID, where available.
            df = df.sort_values("last_update", kind="stable", na_position="first")
            known = df["id"].notna() & df["id"].astype(str).str.strip().ne("")
        df = df.loc[~(known & df["id"].duplicated(keep="last"))].copy()
    else:
        df = df.drop_duplicates().copy()
    steps.append(
        (
            "Remove repeated listing IDs",
            len(df),
            "Distinct IDs with identical characteristics are flagged, not automatically deleted",
        )
    )
    df["property_type"] = df["property_type"].astype("string").str.strip().str.lower()
    df = df[
        df["sale_type"].astype("string").str.strip().str.lower().eq("sale")
        & df["property_type"].isin(TYPE_NAMES)
    ].copy()
    steps.append(("Residential sale listings", len(df), "Apartments, villas and floors"))
    for c in ["price"] + NUM_FEATURES:
        if c not in df:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df = df[df["area_sqm"].between(20, 5000) & df["price"].ge(100_000)].copy()
    steps.append(
        (
            "Apply fixed project eligibility limits",
            len(df),
            "Area 20–5,000 m² and asking price ≥100,000 SAR; excluded listings are outside scope, not necessarily invalid",
        )
    )
    for c in ["num_bedrooms", "num_bathrooms", "street_width"]:
        df.loc[df[c] < 0, c] = np.nan
    bad_coord = (
        ~df["latitude"].between(-90, 90)
        | ~df["longitude"].between(-180, 180)
        | ((df["latitude"] == 0) & (df["longitude"] == 0))
    )
    df.loc[bad_coord, ["latitude", "longitude"]] = np.nan
    for c in AMENITIES:
        df[c] = normalise_binary(df[c]) if c in df else np.nan
    for c in ["city", "district"]:
        df[c] = df[c].astype("string").str.strip().replace("", pd.NA).fillna("Unknown").astype(str)
    df["property_type"] = df["property_type"].astype(str)
    df["Type"] = df["property_type"].map(TYPE_NAMES)
    df["price_per_m2"] = df["price"] / df["area_sqm"]  # descriptive only
    df["group_id"] = location_groups(df)
    same_fields = ["latitude", "longitude", "property_type", "area_sqm", "price"]
    geocoded = df["latitude"].notna() & df["longitude"].notna()
    df["potential_repeat"] = False
    df.loc[geocoded, "potential_repeat"] = df.loc[geocoded].duplicated(same_fields, keep=False)
    df["potential_repeat_extra"] = False
    df.loc[geocoded, "potential_repeat_extra"] = df.loc[geocoded].duplicated(
        same_fields, keep="first"
    )
    steps.append(
        (
            "Retain eligible price extremes; assign location groups",
            len(df),
            "No full-dataset price-percentile trimming; grouping is a leakage safeguard",
        )
    )
    return df.reset_index(drop=True), pd.DataFrame(steps, columns=["Step", "Rows left", "Why"])


# 2. Group-disjoint training, calibration and test partitions; group proportions, not exact row proportions.
def split_data(df):
    if df["group_id"].nunique() < 12:
        raise ValueError("At least 12 geographic groups are needed for this evaluation design.")
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    dev_idx, test_idx = next(outer.split(df, groups=df["group_id"]))
    dev = df.iloc[dev_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED + 1)
    tr, cal = next(inner.split(dev, groups=dev["group_id"]))
    fit, calibration, test = dev.iloc[tr].copy(), dev.iloc[cal].copy(), df.iloc[test_idx].copy()
    groups = [set(x["group_id"]) for x in (fit, calibration, test)]
    assert all(groups[i].isdisjoint(groups[j]) for i, j in [(0, 1), (0, 2), (1, 2)])
    assert len(fit) + len(calibration) + len(test) == len(df)
    return fit, calibration, test


def make_pipeline(model, *, log_target=True, use_street_width=True):
    nums = [x for x in NUM_FEATURES if use_street_width or x != "street_width"]
    numeric = Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            ),
            ("scale", StandardScaler()),
        ]
    )
    amenities = SimpleImputer(
        strategy="most_frequent", add_indicator=True, keep_empty_features=True
    )
    categorical = OneHotEncoder(
        handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False
    )
    prep = ColumnTransformer(
        [
            ("num", numeric, nums),
            ("amenities", amenities, list(AMENITIES)),
            ("cat", categorical, CAT_FEATURES),
        ]
    )
    estimator = (
        TransformedTargetRegressor(
            regressor=model, func=np.log, inverse_func=np.exp, check_inverse=False
        )
        if log_target
        else model
    )
    return Pipeline([("prep", prep), ("model", estimator)])


def reg_scores(actual, pred):
    return {
        "R2": r2_score(actual, pred),
        "MAE": mean_absolute_error(actual, pred),
        "RMSE": np.sqrt(mean_squared_error(actual, pred)),
        "MAPE %": 100 * mean_absolute_percentage_error(actual, pred),
    }


def group_calibration_interval(cal, pipe, level=INTERVAL_LEVEL):
    # Split conformal using one maximum absolute log residual per geographic group.
    # Under exchangeable groups, the bound targets coverage for an entire new group.
    # Dependence and geographic/temporal shift can invalidate that assumption.
    pred = pipe.predict(cal[FEATURES])
    residual = np.abs(np.log(cal["price"].to_numpy()) - np.log(np.maximum(pred, 1e-12)))
    scores = (
        pd.DataFrame({"group": cal["group_id"].to_numpy(), "resid": residual})
        .groupby("group")["resid"]
        .max()
        .sort_values()
        .to_numpy()
    )
    k = int(np.ceil((len(scores) + 1) * level))
    return float(scores[k - 1]) if 1 <= k <= len(scores) else None


@st.cache_resource
def train_models(df):
    fit, cal, holdout = split_data(df)
    X, y, g = fit[FEATURES], fit["price"], fit["group_id"]
    models = {
        "Linear Regression": make_pipeline(LinearRegression()),
        "Decision Tree": make_pipeline(
            DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=SEED)
        ),
        "Random Forest": make_pipeline(
            RandomForestRegressor(
                n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED
            )
        ),
        "Random Forest (no street width)": make_pipeline(
            RandomForestRegressor(
                n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED
            ),
            use_street_width=False,
        ),
    }
    cv = GroupKFold(n_splits=min(5, g.nunique()))
    cv_rows = []
    # Model selection uses only the fit partition (price-scale CV MAE).
    for name, pipe in models.items():
        s = cross_validate(
            pipe,
            X,
            y,
            groups=g,
            cv=cv,
            scoring={"MAE": "neg_mean_absolute_error", "R2": "r2"},
            error_score="raise",
            n_jobs=1,
        )
        cv_rows.append(
            {
                "Model": name,
                "CV MAE": -s["test_MAE"].mean(),
                "CV MAE SD": s["test_MAE"].std(),
                "CV R2": s["test_R2"].mean(),
            }
        )
    cv_results = pd.DataFrame(cv_rows)
    best_name = cv_results.loc[cv_results["CV MAE"].idxmin(), "Model"]
    # Fit all models after selection; holdout comparisons are descriptive, not used for selection.
    rows, preds = [], {}
    for name, pipe in models.items():
        pipe.fit(X, y)
        pred = pipe.predict(holdout[FEATURES])
        preds[name] = pred
        rows.append({"Model": name, **reg_scores(holdout["price"], pred)})
    results = cv_results.merge(pd.DataFrame(rows), on="Model")
    best_pipe = models[best_name]
    test = holdout.copy()
    test["actual"] = test["price"]
    test["predicted"] = preds[best_name]
    test["error %"] = 100 * (test["predicted"] - test["actual"]) / test["actual"]
    q_log = group_calibration_interval(cal, best_pipe)
    if q_log is not None:
        test["covered"] = (
            np.abs(np.log(test["actual"]) - np.log(test["predicted"].clip(lower=1e-12))) <= q_log
        )
    # Model-agnostic raw-feature permutation importance on calibration data; not causal.
    perm = permutation_importance(
        best_pipe,
        cal[FEATURES],
        cal["price"],
        scoring="neg_mean_absolute_error",
        n_repeats=3,
        random_state=SEED,
        n_jobs=1,
    )
    importance = pd.Series(perm.importances_mean, index=FEATURES).sort_values(ascending=False)
    return results, best_name, best_pipe, test, importance, fit, cal, q_log


@st.cache_resource
def train_classifier(fit, holdout):
    # Recompute category boundaries in every CV training fold, not on validation outcomes.
    def thresholds(rows):
        lo, hi = rows["price"].quantile([1 / 3, 2 / 3]).to_numpy()
        if lo >= hi:
            raise ValueError(
                "Training price quantiles are identical; three price classes cannot be defined."
            )
        return lo, hi

    def categories(price, lo, hi):
        return np.select([price < lo, price <= hi], ["Low", "Medium"], default="High")

    def classifier(depth):
        return make_pipeline(
            DecisionTreeClassifier(max_depth=depth, min_samples_leaf=10, random_state=SEED),
            log_target=False,
        )

    cv = GroupKFold(n_splits=min(5, fit["group_id"].nunique()))
    folds = list(cv.split(fit, groups=fit["group_id"]))
    depth_scores = {}
    for depth in range(2, 11):
        scores = []
        for train_i, valid_i in folds:
            tr, va = fit.iloc[train_i], fit.iloc[valid_i]
            lo, hi = thresholds(tr)
            pipe = classifier(depth).fit(tr[FEATURES], categories(tr["price"], lo, hi))
            pred = pipe.predict(va[FEATURES])
            scores.append(
                f1_score(
                    categories(va["price"], lo, hi),
                    pred,
                    labels=["Low", "Medium", "High"],
                    average="macro",
                    zero_division=0,
                )
            )
        depth_scores[depth] = float(np.mean(scores))
    best_depth = max(depth_scores, key=depth_scores.get)
    q1, q2 = thresholds(fit)
    y_train = categories(fit["price"], q1, q2)
    y_test = categories(holdout["price"], q1, q2)
    chosen = classifier(best_depth).fit(fit[FEATURES], y_train)
    pred = chosen.predict(holdout[FEATURES])
    return q1, q2, chosen, y_train, y_test, pred, depth_scores[best_depth], best_depth


def property_summary(data):
    return data.groupby("Type").agg(
        Listings=("price", "size"),
        Median_price=("price", "median"),
        Median_area=("area_sqm", "median"),
        Median_ppm=("price_per_m2", "median"),
    )


def amenity_summary(data, min_count=20):
    """Compare median SAR/m²; use only confirmed 0/1 values and expose both denominators."""
    rows = []
    for col, label in AMENITIES.items():
        yes, no = (
            data.loc[data[col].eq(1), "price_per_m2"],
            data.loc[data[col].eq(0), "price_per_m2"],
        )
        if len(yes) >= min_count and len(no) >= min_count and no.median() > 0:
            rows.append(
                {
                    "Amenity": label,
                    "Difference %": (yes.median() / no.median() - 1) * 100,
                    "With amenity": len(yes),
                    "Without amenity": len(no),
                    "Median with": yes.median(),
                    "Median without": no.median(),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "Amenity",
            "Difference %",
            "With amenity",
            "Without amenity",
            "Median with",
            "Median without",
        ],
    )


def segment_statistics(data, keys):
    """A listing-level median, IQR and denominator for each descriptive subgroup."""
    result = (
        data.groupby(keys, observed=True)
        .agg(
            Listings=("price", "size"),
            Median_price=("price", "median"),
            Median_area=("area_sqm", "median"),
            Median_ppm=("price_per_m2", "median"),
            Q1=("price_per_m2", lambda x: x.quantile(0.25)),
            Q3=("price_per_m2", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )
    result["Share %"] = result["Listings"] / len(data) * 100 if len(data) else 0.0
    return result


def ranked_price_figure(data, label, title, reference=None):
    """Dots are medians; horizontal whiskers are observed listing IQRs, not CIs."""
    d = data.sort_values("Median_ppm", ascending=True).copy()
    d["Chart label"] = d[label].astype(str) + " (n=" + d["Listings"].astype(str) + ")"
    fig = go.Figure(
        go.Scatter(
            x=d["Median_ppm"],
            y=d["Chart label"],
            mode="markers",
            marker=dict(color=BLUE, size=11, line=dict(color="white", width=1)),
            error_x=dict(
                type="data",
                symmetric=False,
                array=d["Q3"] - d["Median_ppm"],
                arrayminus=d["Median_ppm"] - d["Q1"],
                color="#8daac5",
                thickness=2,
                width=5,
            ),
            customdata=d[["Listings", "Q1", "Q3", "Median_price"]].to_numpy(),
            hovertemplate="%{y}<br>Median: %{x:,.0f} SAR/m²<br>25th–75th percentile: %{customdata[1]:,.0f}–%{customdata[2]:,.0f}<br>Median asking price: %{customdata[3]:,.0f} SAR<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        height=max(320, 42 * len(d) + 130),
        showlegend=False,
        xaxis_title="SAR/m²",
        yaxis_title="",
    )
    fig.update_xaxes(tickformat=",.0f", rangemode="tozero")
    fig.update_yaxes(categoryorder="array", categoryarray=d["Chart label"].tolist())
    if reference is not None:
        fig.add_vline(
            x=float(reference),
            line_dash="dash",
            line_color="#7a8795",
            annotation_text="Selected sample median",
            annotation_position="top left",
        )
    return fig


def repeat_counts(data):
    keys = ["latitude", "longitude", "property_type", "area_sqm", "price"]
    g = data.dropna(subset=["latitude", "longitude"])
    return int(g.duplicated(keys, keep="first").sum()), int(g.duplicated(keys, keep=False).sum())


def date_range_caption(data):
    c = next((c for c in ("last_update", "published_at", "create_time") if c in data), None)
    if c is None:
        return "Listing dates not available in this file."
    numeric = pd.to_numeric(data[c], errors="coerce")
    if numeric.notna().mean() > 0.8:
        unit = "ms" if numeric.abs().median() > 1e11 else "s"
        dates = pd.to_datetime(numeric, unit=unit, errors="coerce", utc=True)
    else:
        dates = pd.to_datetime(data[c], errors="coerce", utc=True)
    if dates.notna().any():
        return f"Recorded {c.replace('_', ' ')} dates (UTC): {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}. These are listing timestamps, not a verified collection date."
    return "Listing dates could not be parsed."


# Load and train. Streamlit's cache also tracks file modification time.
if not DATA_PATH.is_file():
    st.error(
        f"Data file not found: {DATA_PATH.name}. Place the CSV next to app.py or set AQAR_DATA_PATH."
    )
    st.stop()
try:
    df, steps = load_and_clean(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
    with st.spinner("Training and evaluating group-disjoint models (first run only)..."):
        results, best_name, model, test, importance, fit, cal, q_log = train_models(df)
except (ValueError, KeyError) as exc:
    st.error(f"Data or evaluation error: {exc}")
    st.stop()
best = results.set_index("Model").loc[best_name]
city_share = df["city"].value_counts(normalize=True)
by_type_error = test.groupby("Type").agg(
    Listings=("actual", "size"), MAPE_pct=("error %", lambda s: s.abs().mean())
)

st.sidebar.title("🏠 Aqar Price Dashboard")
page = st.sidebar.radio(
    "Page",
    [
        "Overview",
        "Data Preparation",
        "Market Explorer",
        "Model Results",
        "Price Predictor",
        "Classification",
        "Clustering",
        "Insights",
    ],
)
st.sidebar.divider()
st.sidebar.caption(
    "Data: aqar.fm residential sale listings. Asking prices, not completed transactions."
)
if len(city_share) and city_share.iloc[0] > 0.5:
    st.sidebar.warning(
        f"{city_share.index[0]} accounts for {city_share.iloc[0]:.1%} of this dataset. Results may not generalize nationally."
    )

# 3. Overview
if page == "Overview":
    st.title("Saudi Residential Property Prices")
    st.write(
        "Explore residential asking-price listings from aqar.fm. Machine learning estimates asking prices, not verified sale values."
    )
    st.caption(date_range_caption(df))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eligible listings", f"{len(df):,}")
    c2.metric("Median asking price", sar(df["price"].median()))
    c3.metric("Median price per m²", sar(df["price_per_m2"].median()))
    c4.metric(
        "Holdout R²",
        f"{best['R2']:.3f}",
        help="Coefficient of determination, not classification accuracy",
    )
    left, right = st.columns(2)
    with left:
        counts = df["Type"].value_counts().rename_axis("Type").reset_index(name="Listings")
        show_chart(
            px.pie(
                counts,
                names="Type",
                values="Listings",
                hole=0.5,
                color="Type",
                color_discrete_map=TYPE_COLORS,
                title="Listings by property type",
            ),
            f"{counts.iloc[0]['Type']} has the largest share of recorded listings, not necessarily the highest demand.",
        )
    with right:
        p = property_summary(df)["Median_price"].sort_values()
        show_chart(
            px.box(
                df,
                x="Type",
                y="price",
                color="Type",
                color_discrete_map=TYPE_COLORS,
                log_y=True,
                title="Asking price by property type",
                labels={"price": "Price (SAR, log scale)", "Type": ""},
            ),
            f"{p.idxmax()} has the highest median asking price ({sar(p.max())}).",
        )
    top = df["city"].value_counts().head(8).index
    cities = (
        df[df["city"].isin(top)]
        .groupby("city")
        .agg(Listings=("price", "size"), ppm=("price_per_m2", "median"))
        .sort_values("ppm")
        .reset_index()
    )
    show_chart(
        px.bar(
            cities,
            x="ppm",
            y="city",
            orientation="h",
            text_auto=",.0f",
            hover_data=["Listings"],
            color_discrete_sequence=["#1f6f8b"],
            title="Median price per m² in the eight cities with most listings",
            labels={"ppm": "SAR/m²", "city": ""},
        ),
        "City comparisons are descriptive; property-mix and sample size may differ.",
    )
    st.dataframe(cities.rename(columns={"ppm": "Median SAR/m²"}), hide_index=True, width="stretch")

# 4. Data Preparation
elif page == "Data Preparation":
    st.title("Data Collection & Preprocessing")
    st.caption(date_range_caption(df))
    st.dataframe(steps, hide_index=True, width="stretch")
    fig = px.bar(
        steps,
        x="Rows left",
        y="Step",
        orientation="h",
        text_auto=",",
        title="Listings remaining after each step",
        color_discrete_sequence=["#1f6f8b"],
    )
    fig.update_yaxes(autorange="reversed")
    show_chart(
        fig,
        "Eligibility filters are fixed before model fitting. No target-percentile filtering is applied to the holdout.",
    )
    c1, c2 = st.columns(2)
    c1.metric("Potential repeat extras", f"{int(df['potential_repeat_extra'].sum()):,}")
    c2.metric("Geographic groups", f"{df['group_id'].nunique():,}")
    st.caption(
        "Potential repeats share exact recorded coordinates, type, area and price. Distinct listing IDs may describe separate units; they are not automatically removed."
    )
    st.subheader("Missing values by property type")
    missing = (
        df.groupby("Type")[NUM_FEATURES + list(AMENITIES)].agg(lambda s: s.isna().mean() * 100).T
    )
    st.dataframe(missing.style.format("{:.1f}%"), width="stretch")
    st.info(
        "Imputation, missingness indicators, scaling and rare-category encoding are learned only inside training folds. Missing amenity values are not treated as confirmed absence. Street-width omission is evaluated as a separate sensitivity model."
    )
    st.subheader("Group-disjoint partitions")
    split_table = pd.DataFrame(
        [
            {
                "Partition": n,
                "Listings": len(d),
                "Share %": 100 * len(d) / len(df),
                "Groups": d["group_id"].nunique(),
            }
            for n, d in [("Fit / grouped CV", fit), ("Calibration", cal), ("Final test", test)]
        ]
    )
    st.dataframe(split_table.style.format({"Share %": "{:.1f}"}), hide_index=True, width="stretch")
    partitioned = pd.concat(
        [
            fit.assign(Partition="Fit"),
            cal.assign(Partition="Calibration"),
            test.assign(Partition="Test"),
        ]
    )
    mix = pd.crosstab(partitioned["Partition"], partitioned["Type"], normalize="index") * 100
    st.dataframe(mix.style.format("{:.1f}%"), width="stretch")
    st.markdown("""
- **Grouping:** grid cells of rounded latitude and longitude (3 decimals); missing coordinates use city/district groups. Groups do not overlap across partitions.
- **Splits:** approximately 60/20/20 by number of groups; exact row shares and property-type mix can differ.
- **Model selection:** group-based CV MAE on fit data; final test is not used to choose the model.
- **Target:** log-price training, inverse transform to SAR before evaluation. Price-derived fields are excluded by the feature allowlist.
- **Limit:** geographic rounding is a proxy, not proof of building identity. A reliable building identifier or an independent future-period dataset would strengthen validation.
""")
    with st.expander("Preview clean model data"):
        st.dataframe(df[FEATURES + ["price", "potential_repeat"]].head(100))

# 5. Market Explorer
elif page == "Market Explorer":
    st.title("Market Explorer")
    st.write("Filters update the descriptive sample only, not the fitted models.")
    st.sidebar.subheader("Filters")
    types = st.sidebar.multiselect("Property type", list(TYPE_COLORS), default=list(TYPE_COLORS))
    selected_cities = st.sidebar.multiselect(
        "City", df["city"].value_counts().index.tolist(), placeholder="All cities"
    )
    pmin, pmax = int(np.floor(df["price"].min())), int(np.ceil(df["price"].max()))
    price_range = (
        st.sidebar.slider("Price (SAR)", pmin, pmax, (pmin, pmax)) if pmin < pmax else (pmin, pmax)
    )
    amax = int(np.ceil(df["area_sqm"].max()))
    area_range = st.sidebar.slider("Area (m²)", 20, amax, (20, amax)) if amax > 20 else (20, 20)
    f = df[
        df["Type"].isin(types)
        & df["price"].between(*price_range)
        & df["area_sqm"].between(*area_range)
    ]
    if selected_cities:
        f = f[f["city"].isin(selected_cities)]
    if f.empty:
        st.warning("No listings match these filters.")
        st.stop()
    c1, c2, c3 = st.columns(3)
    c1.metric("Matching listings", f"{len(f):,}")
    c2.metric("Median asking price", sar(f["price"].median()))
    c3.metric("Median price per m²", sar(f["price_per_m2"].median()))
    t1, t2, t3, t4 = st.tabs(["🗺️ Map", "📈 Area vs price", "🏘️ Districts", "✨ Amenities"])
    with t1:
        mapped = f.dropna(subset=["latitude", "longitude"])
        if not mapped.empty:
            show_chart(
                px.scatter_map(
                    mapped,
                    lat="latitude",
                    lon="longitude",
                    color="price_per_m2",
                    color_continuous_scale="Viridis",
                    range_color=(0, mapped["price_per_m2"].quantile(0.95)),
                    hover_data={
                        "Type": True,
                        "district": True,
                        "price": ":,.0f",
                        "area_sqm": True,
                        "latitude": False,
                        "longitude": False,
                    },
                    zoom=4.5,
                    height=520,
                    map_style="carto-positron",
                    title="Recorded listing locations",
                    labels={"price_per_m2": "SAR/m²"},
                ),
                "Color is price per m² (scale capped at 95th percentile for readability only). Interactive maps require WebGL.",
            )
        st.dataframe(
            f.groupby("city")
            .agg(Listings=("price", "size"), Median_ppm=("price_per_m2", "median"))
            .sort_values("Listings", ascending=False),
            width="stretch",
        )
    with t2:
        show_chart(
            px.scatter(
                f,
                x="area_sqm",
                y="price",
                color="Type",
                color_discrete_map=TYPE_COLORS,
                log_x=True,
                log_y=True,
                opacity=0.6,
                render_mode="svg",
                hover_data=["city", "district"],
                title="Area vs asking price",
                labels={"area_sqm": "Area (m², log)", "price": "Price (SAR, log)"},
            ),
            "Descriptive association; not a marginal causal effect of area.",
        )
    with t3:
        d = (
            f.groupby(["city", "district"])
            .agg(
                Listings=("price", "size"),
                ppm=("price_per_m2", "median"),
                Q1=("price_per_m2", lambda s: s.quantile(0.25)),
                Q3=("price_per_m2", lambda s: s.quantile(0.75)),
            )
            .reset_index()
        )
        d = d[d["Listings"] >= 10].nlargest(15, "ppm").sort_values("ppm")
        if d.empty:
            st.info("No district-city pairs have ten listings for the selected filters.")
        else:
            d["District / city"] = d["district"] + " / " + d["city"]
            d["Label"] = (
                d["ppm"].round().astype(int).map(lambda n: f"{n:,}")
                + " (n="
                + d["Listings"].astype(str)
                + ")"
            )
            show_chart(
                px.bar(
                    d,
                    x="ppm",
                    y="District / city",
                    orientation="h",
                    text="Label",
                    hover_data=["Listings", "Q1", "Q3"],
                    color_discrete_sequence=["#1f6f8b"],
                    title="Highest median price per m² (at least 10 listings)",
                    labels={"ppm": "Median SAR/m²"},
                ),
                "City + district are grouped together; hovering shows the interquartile range, not a confidence interval. Small samples remain uncertain.",
            )
    with t4:
        scope = st.selectbox(
            "Compare amenities within a property type",
            ["All types (unadjusted)"] + list(f["Type"].unique()),
        )
        a = amenity_summary(f if scope.startswith("All types") else f[f["Type"].eq(scope)])
        if a.empty:
            st.info(
                "Not enough known values (at least 20 with and 20 without each amenity required)."
            )
        else:
            a = a.sort_values("Difference %")
            a["Direction"] = np.where(a["Difference %"] > 0, "Higher", "Lower")
            show_chart(
                px.bar(
                    a,
                    x="Difference %",
                    y="Amenity",
                    orientation="h",
                    color="Direction",
                    color_discrete_map={"Higher": "#5aa469", "Lower": "#c0392b"},
                    text_auto=".1f",
                    hover_data=["With amenity", "Without amenity"],
                    title="Difference in median price per m²",
                ),
                "Unadjusted associations within the selected scope, not causal effects. Unknown amenity values are excluded from both groups.",
            )
    export_cols = [
        c
        for c in [
            "id",
            "Type",
            "city",
            "district",
            "price",
            "price_per_m2",
            "area_sqm",
            "num_bedrooms",
            "num_bathrooms",
            "street_width",
            *AMENITIES,
            "potential_repeat",
        ]
        if c in f
    ]
    st.download_button(
        "⬇️ Download filtered analytical data (CSV)",
        f[export_cols].to_csv(index=False).encode("utf-8-sig"),
        "filtered_listings.csv",
        "text/csv",
    )

# 6. Model Results
elif page == "Model Results":
    st.title("Machine Learning Model Results")
    st.write(
        f"Models fitted on **{len(fit):,}** listings, calibrated on **{len(cal):,}**, and tested on **{len(test):,}** listings in disjoint geographic groups. **{best_name}** was chosen by grouped CV MAE before test evaluation."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "R² (test)", f"{best['R2']:.3f}", help="Coefficient of determination; may be negative."
    )
    c2.metric("MAE (test)", sar(best["MAE"]))
    c3.metric("RMSE (test)", sar(best["RMSE"]))
    c4.metric("MAPE (test)", f"{best['MAPE %']:.2f}%")
    metric = st.selectbox("Compare models by", ["CV MAE", "CV R2", "R2", "MAE", "RMSE", "MAPE %"])
    fig = px.bar(
        results,
        x="Model",
        y=metric,
        color="Model",
        text_auto=".3g",
        title=f"Model comparison: {metric}",
    )
    fig.update_layout(showlegend=False)
    show_chart(
        fig,
        "Use grouped CV MAE for selection. Test scores describe the same untouched partition and must not be used for further tuning.",
    )
    st.dataframe(
        results.style.format(
            {
                "CV MAE": "{:,.0f}",
                "CV MAE SD": "{:,.0f}",
                "CV R2": "{:.3f}",
                "R2": "{:.3f}",
                "MAE": "{:,.0f}",
                "RMSE": "{:,.0f}",
                "MAPE %": "{:.2f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    t1, t2, t3, t4 = st.tabs(["Actual vs predicted", "Errors", "Feature importance", "Uncertainty"])
    with t1:
        fig = px.scatter(
            test,
            x="actual",
            y="predicted",
            color="Type",
            color_discrete_map=TYPE_COLORS,
            log_x=True,
            log_y=True,
            opacity=0.6,
            render_mode="svg",
            title=f"Actual vs predicted asking price ({best_name})",
            labels={"actual": "Recorded asking price (SAR)", "predicted": "Predicted price (SAR)"},
        )
        lo = min(test["actual"].min(), test["predicted"].min())
        hi = max(test["actual"].max(), test["predicted"].max())
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="grey"))
        show_chart(
            fig,
            "The diagonal represents perfect agreement. These are held-out listings, not sale transactions.",
        )
    with t2:
        left, right = st.columns(2)
        with left:
            show_chart(
                px.histogram(
                    test,
                    x="error %",
                    nbins=60,
                    color_discrete_sequence=["#1f6f8b"],
                    title="Signed percentage errors",
                ),
                f"{test['error %'].abs().le(20).mean():.1%} of holdout predictions are within ±20% of the recorded asking price.",
            )
        with right:
            bt = by_type_error.reset_index()
            fig = px.bar(
                bt,
                x="Type",
                y="MAPE_pct",
                color="Type",
                color_discrete_map=TYPE_COLORS,
                text_auto=".1f",
                hover_data=["Listings"],
                title="MAPE by property type",
                labels={"MAPE_pct": "MAPE (%)"},
            )
            fig.update_layout(showlegend=False)
            show_chart(
                fig,
                "Higher error indicates greater difficulty on this holdout; inspect sample sizes and feature availability before interpreting why.",
            )
        city_errors = (
            test.groupby("city")
            .agg(
                Listings=("actual", "size"),
                MAE=("actual", lambda s: np.abs(s - test.loc[s.index, "predicted"]).mean()),
                MAPE_pct=("error %", lambda s: s.abs().mean()),
            )
            .sort_values("Listings", ascending=False)
        )
        st.dataframe(
            city_errors.style.format({"MAE": "{:,.0f}", "MAPE_pct": "{:.2f}"}), width="stretch"
        )
    with t3:
        imp = (
            importance.head(12).sort_values().rename_axis("Feature").reset_index(name="Importance")
        )
        show_chart(
            px.bar(
                imp,
                x="Importance",
                y="Feature",
                orientation="h",
                color_discrete_sequence=["#1f6f8b"],
                title="Permutation importance on calibration listings",
                labels={"Importance": "Change in MAE after permutation (SAR)"},
            ),
            "Higher positive values indicate predictive usefulness to this model. Correlated features can share importance. This is not causal evidence.",
        )
    with t4:
        if q_log is None:
            st.info(
                "Too few independent calibration groups to compute a finite 90% group-calibrated interval."
            )
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Nominal group coverage", f"{INTERVAL_LEVEL:.0%}")
            c2.metric("Observed listing coverage", f"{test['covered'].mean():.1%}")
            c3.metric(
                "Observed whole-group coverage",
                f"{test.groupby('group_id')['covered'].all().mean():.1%}",
            )
            st.caption(
                "A separate calibration partition supplies the quantile of group-wise maximum absolute log residuals. Coverage relies on exchangeability of geographic groups; market shift or adjacent dependencies can invalidate it. Observed test coverage is descriptive, not a guaranteed future coverage rate."
            )

# 7. Price Predictor
elif page == "Price Predictor":
    st.title("Price Predictor")
    st.write(f"The selected {best_name} estimates the asking price from the entered features.")
    c1, c2, c3 = st.columns(3)
    ptype = c1.selectbox("Property type", list(TYPE_NAMES), format_func=TYPE_NAMES.get)
    city = c2.selectbox("City", df["city"].value_counts().index.tolist())
    district = c3.selectbox(
        "District", df.loc[df["city"].eq(city), "district"].value_counts().index.tolist()
    )
    c1, c2, c3, c4 = st.columns(4)
    area = c1.number_input("Area (m²)", 20, 5000, 200, step=10)
    beds = c2.number_input("Bedrooms", 0, 20, 3)
    baths = c3.number_input("Bathrooms", 0, 15, 2)
    street = c4.number_input("Street width (m; 0 = unknown)", 0, 100, 0)
    chosen = st.multiselect(
        "Confirmed amenities (unselected = not present)", list(AMENITIES), format_func=AMENITIES.get
    )
    if st.button("Estimate asking price", type="primary"):
        local = fit[fit["city"].eq(city) & fit["district"].eq(district)]
        coords = local[["latitude", "longitude"]].median()
        coord_note = (
            "Training-district median coordinates are used, not the property's exact location."
        )
        if coords.isna().any():
            coords = fit.loc[fit["city"].eq(city), ["latitude", "longitude"]].median()
            coord_note = "No training-district coordinates; using training-city median if available, otherwise model imputation."
        row = {
            "area_sqm": area,
            "num_bedrooms": beds,
            "num_bathrooms": baths,
            "street_width": street or np.nan,
            "latitude": coords["latitude"],
            "longitude": coords["longitude"],
            "property_type": ptype,
            "city": city,
            "district": district,
        }
        row.update({a: float(a in chosen) for a in AMENITIES})
        price = float(model.predict(pd.DataFrame([row])[FEATURES])[0])
        c1, c2, c3 = st.columns(3)
        c1.metric("Estimated asking price", sar(price))
        c3.metric("Price per m²", sar(price / area))
        if q_log is not None:
            lower, upper = price * np.exp(-q_log), price * np.exp(q_log)
            c2.metric("90% group-calibrated range", f"{lower/1e6:.2f}M – {upper/1e6:.2f}M SAR")
            st.caption(
                "Empirical group-calibrated interval; not ±MAE. Nominal coverage assumes exchangeable geographic groups and may not hold for this specific listing, location or future period."
            )
        else:
            c2.metric("Calibrated range", "Unavailable")
        st.caption(
            coord_note
            + " Holdout evaluation used recorded coordinates; using approximate coordinates may change real predictor error and coverage."
        )
        if local.empty:
            st.warning(
                "This district was not represented in the training partition. Interpret the estimate cautiously."
            )
        similar = df[
            df["property_type"].eq(ptype)
            & df["city"].eq(city)
            & df["area_sqm"].between(area * 0.8, area * 1.2)
        ]
        narrow = similar[similar["district"].eq(district)]
        scope = f"{district}, {city}"
        if len(narrow) >= 10:
            similar = narrow
        else:
            scope = city
        if len(similar) >= 10:
            med = similar["price"].median()
            diff = (price / med - 1) * 100
            st.info(
                f"Compared with {len(similar):,} same-type listings in {scope}, within ±20% of the entered area, the estimate differs from their median asking price ({sar(med)}) by {diff:+.1f}%."
            )
            fig = px.histogram(
                similar,
                x="price",
                nbins=30,
                title="Estimate vs comparable recorded listings",
                labels={"price": "Asking price (SAR)"},
            )
            fig.add_vline(x=price, line_color="#e07a2f", line_width=3, annotation_text="Estimate")
            show_chart(
                fig,
                "Comparable does not mean identical; condition, age, exact location and other attributes may differ.",
            )
        else:
            st.info(
                "Fewer than ten same-type, same-city listings within ±20% of the entered area; no comparative claim is made."
            )
        st.caption(
            "For research and exploratory guidance only. Not a verified valuation or investment recommendation."
        )

# 8. Classification
elif page == "Classification":
    st.title("Classification: Price Category")
    st.write(
        "Price thresholds and decision-tree depth are selected using only the training partition. The final test is group-disjoint."
    )
    tq1, tq2 = fit["price"].quantile([1 / 3, 2 / 3]).to_numpy()
    st.info(
        f"Training-derived boundaries: Low < {sar(tq1)}; Medium {sar(tq1)} to {sar(tq2)} inclusive; High > {sar(tq2)}."
    )
    if st.button("Run grouped Decision Tree classification", type="primary"):
        try:
            q1, q2, pipe, y_train, y_test, pred, cv_f1, depth = train_classifier(fit, test)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        tree = pipe["model"]
        labels = ["Low", "Medium", "High"]
        report = classification_report(
            y_test, pred, labels=labels, output_dict=True, zero_division=0
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test accuracy", f"{accuracy_score(y_test,pred):.1%}")
        c2.metric("Test macro F1", f"{report['macro avg']['f1-score']:.3f}")
        c3.metric("CV macro F1", f"{cv_f1:.3f}")
        c4.metric("Selected depth", depth)
        cm = confusion_matrix(y_test, pred, labels=labels)
        show_chart(
            px.imshow(
                cm,
                x=labels,
                y=labels,
                text_auto=True,
                color_continuous_scale="Blues",
                title="Confusion matrix (holdout)",
                labels={"x": "Predicted", "y": "Actual", "color": "Listings"},
            ),
            f"{int(cm[0,2]+cm[2,0])} opposite-extreme errors (low predicted high or high predicted low); these deserve additional examination.",
        )
        st.dataframe(
            pd.DataFrame(report)
            .T.loc[labels + ["macro avg", "weighted avg"]]
            .style.format(
                {
                    "precision": "{:.3f}",
                    "recall": "{:.3f}",
                    "f1-score": "{:.3f}",
                    "support": "{:.0f}",
                }
            ),
            width="stretch",
        )
        names = list(pipe["prep"].get_feature_names_out())
        imp = (
            pd.Series(tree.feature_importances_, index=names)
            .nlargest(10)
            .sort_values()
            .rename_axis("Feature")
            .reset_index(name="Importance")
        )
        show_chart(
            px.bar(
                imp, x="Importance", y="Feature", orientation="h", title="Tree split importance"
            ),
            "Predictive importance, not a causal effect.",
        )
        fig_tree, ax = plt.subplots(figsize=(22, 9))
        plot_tree(
            tree,
            feature_names=names,
            class_names=list(tree.classes_),
            filled=True,
            rounded=True,
            max_depth=3,
            fontsize=9,
            ax=ax,
        )
        st.pyplot(fig_tree)
        plt.close(fig_tree)
        with st.expander("Decision rules"):
            st.code(export_text(tree, feature_names=names, max_depth=4))

# 9. Clustering (descriptive, no predictive test claim)
elif page == "Clustering":
    st.title("Clustering: Descriptive Market Segments")
    st.write(
        "K-Means explores groups using area, asking price and bedrooms. Price per m² is reported afterwards, not used alongside both price and area, to avoid redundant weighting. Clusters are descriptive, not proven natural market categories."
    )
    clu_cols = ["area_sqm", "price", "num_bedrooms"]
    data = df.copy()
    x = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(data[clu_cols])
    x_scaled = StandardScaler().fit_transform(np.log1p(x))
    ceiling = min(8, len(data) - 1, len(np.unique(x_scaled, axis=0)))
    if ceiling < 2:
        st.info("Insufficient distinct observations for clustering.")
        st.stop()
    ks = list(range(2, ceiling + 1))
    k = st.slider("Number of clusters", 2, ceiling, min(4, ceiling)) if ceiling > 2 else 2
    fits = {i: KMeans(n_clusters=i, n_init=10, random_state=SEED).fit(x_scaled) for i in ks}
    metrics = pd.DataFrame(
        {
            "k": ks,
            "Inertia": [fits[i].inertia_ for i in ks],
            "Silhouette": [silhouette_score(x_scaled, fits[i].labels_) for i in ks],
        }
    )
    a, b = st.columns(2)
    with a:
        fig = px.line(metrics, x="k", y="Inertia", markers=True, title="Elbow method")
        fig.add_vline(x=k, line_dash="dash")
        show_chart(fig, "Inertia decreases as k increases; inspect the elbow alongside separation.")
    with b:
        fig = px.line(metrics, x="k", y="Silhouette", markers=True, title="Silhouette by k")
        fig.add_vline(x=k, line_dash="dash")
        show_chart(
            fig,
            "Higher silhouette indicates better geometric separation for the chosen features; not external validation.",
        )
    labels = fits[k].labels_
    order = pd.Series(data["price"].to_numpy()).groupby(labels).median().sort_values().index
    rename = {old: f"Cluster {i+1}" for i, old in enumerate(order)}
    data["Cluster"] = pd.Series(labels).map(rename).to_numpy()
    score = float(metrics.loc[metrics["k"].eq(k), "Silhouette"].iloc[0])
    st.metric("Silhouette score", f"{score:.3f}")
    summary = data.groupby("Cluster").agg(
        Listings=("price", "size"),
        Median_price=("price", "median"),
        Median_area=("area_sqm", "median"),
        Median_ppm=("price_per_m2", "median"),
        Main_type=("Type", lambda s: s.mode().iloc[0]),
    )
    st.dataframe(
        summary.style.format(
            {"Median_price": "{:,.0f}", "Median_area": "{:,.0f}", "Median_ppm": "{:,.0f}"}
        ),
        width="stretch",
    )
    show_chart(
        px.scatter(
            data,
            x="area_sqm",
            y="price",
            color="Cluster",
            log_x=True,
            log_y=True,
            opacity=0.6,
            render_mode="svg",
            hover_data=["Type", "city", "district"],
            title=f"K-Means result (k={k})",
        ),
        "Price and area are clustering inputs, so price/area separation is expected. Validate segment stability before operational use.",
    )
    mix = data.groupby(["Cluster", "Type"]).size().reset_index(name="Listings")
    show_chart(
        px.bar(
            mix,
            x="Cluster",
            y="Listings",
            color="Type",
            color_discrete_map=TYPE_COLORS,
            title="Property types by cluster",
        ),
        "Property type was not a clustering input; this composition is a descriptive post-hoc summary.",
    )

# 10. Insights: interactive, evidence-linked, calculated on the selected sample.
elif page == "Insights":
    st.title("Market & Model Insights")
    st.caption(
        "Explore observed asking prices, data quality and separately held-out model performance. Every figure and numeric insight is calculated from the current data."
    )
    a, b, c = st.columns([2, 2, 1])
    scope_city = a.selectbox(
        "City scope",
        [None] + df["city"].value_counts().index.tolist(),
        format_func=lambda x: "All cities" if x is None else x,
        key="insight_city",
    )
    scope_types = b.multiselect(
        "Property types",
        list(TYPE_NAMES.values()),
        default=list(TYPE_NAMES.values()),
        key="insight_types",
    )
    min_n = c.select_slider(
        "Minimum listings per group", options=[10, 20, 30, 50], value=20, key="insight_min_n"
    )
    scope = df[df["Type"].isin(scope_types)].copy()
    if scope_city is not None:
        scope = scope[scope["city"].eq(scope_city)].copy()
    if scope.empty:
        st.warning(
            "No listings match this selection. Choose at least one property type or another city."
        )
        st.stop()
    sample_ppm = float(scope["price_per_m2"].median())
    repeats, repeat_rows = repeat_counts(scope)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Selected listings",
        f"{len(scope):,}",
        border=True,
        help="Count of records, not verified sales",
    )
    c2.metric("Median asking price", sar(scope["price"].median()), border=True)
    c3.metric("Median price per m²", sar(sample_ppm), border=True)
    c4.metric(
        "Potential repeat extras",
        f"{repeats:,}",
        border=True,
        help="Additional records sharing exact location, type, area and price; not confirmed duplicates",
    )
    st.caption(
        f"Selected sample: {len(scope)/len(df):.1%} of {len(df):,} eligible records. Minimum group size applies to price rankings, city/type groups, area bands and amenity comparisons. Cards, property mix and descriptive distributions include all selected records."
    )
    market, geography, attributes, quality, evidence = st.tabs(
        ["Property & prices", "Geography", "Size & amenities", "Data quality", "Model performance"]
    )

    with market:
        st.subheader("Property mix and asking-price distribution")
        p = segment_statistics(scope, ["Type"])
        p_rank = p[p["Listings"] >= min_n]
        left, right = st.columns(2)
        with left:
            fig = px.bar(
                p.sort_values("Listings"),
                x="Listings",
                y="Type",
                orientation="h",
                color="Type",
                color_discrete_map=TYPE_COLORS,
                text_auto=",",
                hover_data={"Share %": ":.1f"},
                title="Recorded listings by property type",
            )
            fig.update_layout(showlegend=False, height=330, yaxis_title="", xaxis_title="Listings")
            show_chart(
                fig,
                "Counts describe the selected dataset; they do not measure buyer demand or sales volume.",
            )
        with right:
            fig = px.bar(
                p,
                x="Type",
                y="Median_price",
                color="Type",
                color_discrete_map=TYPE_COLORS,
                text_auto=",.0f",
                hover_data={"Listings": True, "Median_area": ":,.0f"},
                title="Median asking price by type",
            )
            fig.update_layout(
                showlegend=False,
                height=330,
                yaxis_title="Median asking price (SAR)",
                xaxis_title="",
            )
            fig.update_yaxes(tickformat=",.0f")
            show_chart(fig, "Total asking price differs with property type, area and location.")
        if len(p_rank) >= 2:
            hi = p_rank.loc[p_rank["Median_ppm"].idxmax()]
            lo = p_rank.loc[p_rank["Median_ppm"].idxmin()]
            delta = (hi["Median_ppm"] / lo["Median_ppm"] - 1) * 100
            if np.isclose(delta, 0):
                st.info(
                    f"The eligible types have the same median price per m² ({sar(hi['Median_ppm'])}/m²)."
                )
            else:
                st.info(
                    f"{hi['Type']} has the highest median asking price per m² ({sar(hi['Median_ppm'])}/m²; n={int(hi['Listings']):,}), {delta:.1f}% above {lo['Type']} ({sar(lo['Median_ppm'])}/m²; n={int(lo['Listings']):,}) among eligible selected types. This is not a like-for-like causal comparison."
                )
        elif len(p_rank) == 1:
            row = p_rank.iloc[0]
            st.info(
                f"{row['Type']} is the only selected type meeting the threshold of {min_n} listings. A cross-type ranking is not reported."
            )
        else:
            st.info("No property type meets the current minimum group size.")
        if not p_rank.empty:
            show_chart(
                ranked_price_figure(
                    p_rank, "Type", "Median price per m² and observed dispersion", sample_ppm
                ),
                "Dots = listing medians; whiskers = middle 50% of individual listing prices per m² (Q1–Q3), not confidence intervals.",
            )
        fig = px.box(
            scope,
            x="Type",
            y="price",
            color="Type",
            color_discrete_map=TYPE_COLORS,
            log_y=True,
            points=False,
            title="Distribution of asking prices (log scale)",
            labels={"price": "Asking price (SAR, log scale)", "Type": ""},
        )
        fig.update_layout(showlegend=False, height=380)
        show_chart(
            fig,
            "Box plots show the median, quartiles and spread, rather than only a single average. Outlier points are hidden for readability, not deleted from the data.",
        )
        st.dataframe(
            p.style.format(
                {
                    "Share %": "{:.1f}",
                    "Median_price": "{:,.0f}",
                    "Median_area": "{:,.0f}",
                    "Median_ppm": "{:,.0f}",
                    "Q1": "{:,.0f}",
                    "Q3": "{:,.0f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Export property-type summary (CSV)",
            p.to_csv(index=False).encode("utf-8-sig"),
            "property_type_insights.csv",
            "text/csv",
            key="export_type_insights",
        )

    with geography:
        st.subheader("Geographic coverage and local price comparisons")
        cities = segment_statistics(scope, ["city"]).sort_values("Listings", ascending=False)
        lead = cities.iloc[0]
        top_two = cities["Share %"].head(2).sum()
        if len(cities) > 1:
            st.info(
                f"{lead['city']} represents {lead['Share %']:.1f}% of selected records ({int(lead['Listings']):,}). The two largest city groups account for {top_two:.1f}%. This is geographic sample concentration, not national market share."
            )
        else:
            st.info(
                f"Only {lead['city']} is represented under these filters; intercity rankings are not applicable."
            )
        top_cities = cities.head(8).copy()
        other_n = int(cities.iloc[8:]["Listings"].sum())
        coverage = top_cities[["city", "Listings", "Share %"]].copy()
        if other_n:
            coverage = pd.concat(
                [
                    coverage,
                    pd.DataFrame(
                        [
                            {
                                "city": "Other cities",
                                "Listings": other_n,
                                "Share %": 100 * other_n / len(scope),
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
        fig = px.bar(
            coverage.sort_values("Share %"),
            x="Share %",
            y="city",
            text=coverage.sort_values("Share %")["Share %"].map(lambda x: f"{x:.1f}%"),
            orientation="h",
            color_discrete_sequence=[BLUE],
            hover_data={"Listings": True},
            title="Share of selected listings by city",
        )
        fig.update_layout(
            height=max(330, 42 * len(coverage) + 130),
            yaxis_title="",
            xaxis_title="Share of selected listings (%)",
        )
        show_chart(
            fig,
            "The largest eight city groups are shown individually; remaining cities are combined. Percentages are shares of the selected sample.",
        )
        eligible = cities[cities["Listings"] >= min_n].copy()
        if not eligible.empty:
            top = eligible.nlargest(10, "Median_ppm")
            show_chart(
                ranked_price_figure(
                    top, "city", "City price per m² — highest eligible medians", sample_ppm
                ),
                "Each row includes its sample count; the whisker shows Q1–Q3. City property mixes may differ, so a pooled price comparison can be confounded.",
            )
        else:
            st.info("No city reaches the minimum listing threshold.")
        within = segment_statistics(scope, ["city", "Type"])
        within = within[within["Listings"].ge(min_n) & within["city"].isin(top_cities["city"])]
        if not within.empty:
            fig = px.bar(
                within,
                x="city",
                y="Median_ppm",
                color="Type",
                color_discrete_map=TYPE_COLORS,
                barmode="group",
                hover_data={"Listings": True, "Median_area": ":,.0f", "Q1": ":,.0f", "Q3": ":,.0f"},
                category_orders={
                    "city": top_cities["city"].tolist(),
                    "Type": list(TYPE_NAMES.values()),
                },
                title="Like-type comparison across the eight most represented cities",
                labels={"Median_ppm": "Median SAR/m²", "city": ""},
            )
            fig.update_yaxes(tickformat=",.0f")
            show_chart(
                fig,
                f"Only city–type groups with n ≥ {min_n} are plotted. Type matching controls one major source of composition bias, but not differences in area, building condition or district.",
            )
        else:
            st.info("Insufficient city–type samples for a within-type comparison.")
        # Composition chart explains why a pooled city median may differ from a like-type median.
        if len(top_cities) > 1 and scope["Type"].nunique() > 1:
            composition = (
                scope[scope["city"].isin(top_cities["city"])]
                .groupby(["city", "Type"])
                .size()
                .rename("Listings")
                .reset_index()
            )
            composition["City total"] = composition.groupby("city")["Listings"].transform("sum")
            composition["Within-city share %"] = (
                100 * composition["Listings"] / composition["City total"]
            )
            fig = px.bar(
                composition,
                x="Within-city share %",
                y="city",
                orientation="h",
                color="Type",
                barmode="stack",
                color_discrete_map=TYPE_COLORS,
                category_orders={
                    "city": top_cities["city"].tolist()[::-1],
                    "Type": list(TYPE_NAMES.values()),
                },
                hover_data={"Listings": True, "City total": True},
                title="Property-type composition by city",
                labels={"Within-city share %": "Share of city listings (%)", "city": ""},
            )
            fig.update_xaxes(range=[0, 100])
            fig.update_layout(height=max(330, 42 * len(top_cities) + 130))
            show_chart(
                fig,
                "Every city bar sums to 100% of its selected records. This exposes composition differences behind pooled asking-price medians.",
            )
            top2 = top_cities["city"].head(2).tolist()
            comp_pair = (
                composition[composition["city"].isin(top2)]
                .pivot(index="Type", columns="city", values="Within-city share %")
                .fillna(0)
            )
            # Composition rows that do not occur in either city are irrelevant.
            if len(top2) == 2 and set(top2).issubset(comp_pair.columns):
                spread = (comp_pair[top2[0]] - comp_pair[top2[1]]).abs()
                tp = spread.idxmax()
                st.info(
                    f"Composition difference: {tp} represents {comp_pair.loc[tp,top2[0]]:.1f}% of the selected listings in {top2[0]} versus {comp_pair.loc[tp,top2[1]]:.1f}% in {top2[1]} — a {spread.max():.1f}-percentage-point gap. Pooled city prices should therefore be interpreted alongside the matched-type comparison."
                )
        districts = segment_statistics(scope, ["city", "district"])
        concentration = districts.nlargest(1, "Listings").iloc[0]
        st.write(
            f"The largest city–district group is **{concentration['district']}, {concentration['city']}**: {int(concentration['Listings']):,} records ({concentration['Share %']:.1f}% of the selection)."
        )
        eligible_d = districts[districts["Listings"] >= min_n].copy()
        eligible_d["District / city"] = eligible_d["district"] + " / " + eligible_d["city"]
        if not eligible_d.empty:
            high = eligible_d.loc[eligible_d["Median_ppm"].idxmax()]
            st.write(
                f"Highest eligible district median: **{high['District / city']}**, {sar(high['Median_ppm'])}/m² (n={int(high['Listings']):,})."
            )
            show_chart(
                ranked_price_figure(
                    eligible_d.nlargest(12, "Median_ppm"),
                    "District / city",
                    "Highest district medians — with observed IQR",
                    sample_ppm,
                ),
                "District names are grouped jointly with city to avoid merging equal names in different cities. Rankings apply only to adequately represented groups in the chosen sample.",
            )
        else:
            st.info("No district–city group meets the minimum size.")

    with attributes:
        st.subheader("Size, property characteristics and price associations")
        scatter = px.scatter(
            scope,
            x="area_sqm",
            y="price",
            color="Type",
            color_discrete_map=TYPE_COLORS,
            log_x=True,
            log_y=True,
            opacity=0.55,
            render_mode="svg",
            hover_data=["city", "district", "price_per_m2"],
            title="Area versus asking price (log axes)",
            labels={"area_sqm": "Area (m²)", "price": "Asking price (SAR)"},
        )
        scatter.update_layout(height=430)
        show_chart(
            scatter,
            "The scatter uses SVG rendering rather than WebGL. A visible relationship is descriptive; it does not isolate the effect of increasing area.",
        )
        banded = scope.assign(
            Area_band=pd.cut(
                scope["area_sqm"],
                bins=[0, 100, 200, 300, 500, np.inf],
                labels=["≤100", ">100–200", ">200–300", ">300–500", ">500"],
                include_lowest=True,
            )
        )
        size_stats = segment_statistics(banded, ["Area_band", "Type"])
        size_stats = size_stats[size_stats["Listings"] >= min_n]
        if not size_stats.empty:
            fig = px.bar(
                size_stats,
                x="Area_band",
                y="Median_ppm",
                color="Type",
                barmode="group",
                color_discrete_map=TYPE_COLORS,
                category_orders={"Area_band": ["≤100", ">100–200", ">200–300", ">300–500", ">500"]},
                hover_data={
                    "Listings": True,
                    "Median_price": ":,.0f",
                    "Q1": ":,.0f",
                    "Q3": ":,.0f",
                },
                title="Median price per m² by area band and property type",
                labels={"Median_ppm": "Median SAR/m²", "Area_band": "Area band (m²)"},
            )
            fig.update_yaxes(tickformat=",.0f")
            show_chart(
                fig,
                f"Groups below {min_n} listings are omitted. Area-band comparison remains observational; price per m² also contains area in its denominator.",
            )
        else:
            st.info("Too few listings per type and area band for a reliable description.")
        amin = max(20, min_n)
        pooled = amenity_summary(scope, amin)
        if not pooled.empty:
            pooled = pooled.sort_values("Difference %")
            pooled["Association"] = np.where(
                pooled["Difference %"] >= 0, "Higher or equal", "Lower"
            )
            fig = px.bar(
                pooled,
                x="Difference %",
                y="Amenity",
                orientation="h",
                color="Association",
                color_discrete_map={"Higher or equal": "#b65c2a", "Lower": "#2563a5"},
                text_auto=".1f",
                hover_data={
                    "With amenity": True,
                    "Without amenity": True,
                    "Median with": ":,.0f",
                    "Median without": ":,.0f",
                },
                title="Pooled amenity associations",
                labels={"Difference %": "Difference in median SAR/m² (%)", "Amenity": ""},
            )
            fig.update_layout(height=max(350, 40 * len(pooled) + 130))
            fig.add_vline(x=0, line_color=INK, line_width=1)
            show_chart(
                fig,
                f"Difference = 100 × (median with / median without − 1). At least {amin} confirmed values in each group; unknown values are omitted. Associations do not establish causation.",
            )
        else:
            st.info("No amenity reaches the minimum confirmed with/without sample sizes.")
        by_type = []
        for typ, g in scope.groupby("Type"):
            x = amenity_summary(g, amin)
            if not x.empty:
                by_type.append(x.assign(Type=typ))
        if by_type:
            compare = pd.concat(by_type, ignore_index=True)
            amenity_order = [x for x in AMENITIES.values() if x in set(compare["Amenity"])]
            type_order = [x for x in TYPE_NAMES.values() if x in set(compare["Type"])]
            v = compare.pivot(index="Amenity", columns="Type", values="Difference %").reindex(
                index=amenity_order, columns=type_order
            )
            n_yes = compare.pivot(
                index="Amenity", columns="Type", values="With amenity"
            ).reindex_like(v)
            n_no = compare.pivot(
                index="Amenity", columns="Type", values="Without amenity"
            ).reindex_like(v)
            bound = max(1.0, float(np.nanmax(np.abs(v.to_numpy(dtype=float)))))
            fig = go.Figure(
                go.Heatmap(
                    z=v.to_numpy(),
                    x=type_order,
                    y=amenity_order,
                    zmin=-bound,
                    zmax=bound,
                    colorscale=[[0, "#2563a5"], [0.5, "#ffffff"], [1, "#b65c2a"]],
                    text=np.where(v.notna(), v.round(1).astype(str) + "%", ""),
                    texttemplate="%{text}",
                    customdata=np.stack([n_yes.to_numpy(), n_no.to_numpy()], axis=-1),
                    hoverongaps=False,
                    hovertemplate="%{y} · %{x}<br>Difference: %{z:+.1f}%<br>With: %{customdata[0]:.0f}<br>Without: %{customdata[1]:.0f}<extra></extra>",
                    colorbar=dict(title="% difference"),
                )
            )
            fig.update_layout(
                title="Amenity associations within each property type",
                height=max(350, 39 * len(amenity_order) + 130),
                xaxis_title="",
                yaxis_title="",
            )
            fig.update_yaxes(autorange="reversed")
            show_chart(
                fig,
                "Blank cells indicate insufficient known with/without records. Compare signs across property types; area, location, condition and other confounders remain uncontrolled.",
            )
            # Only describe a sign reversal supported by the same filtered data and thresholds.
            if not pooled.empty:
                pair = compare.merge(
                    pooled[["Amenity", "Difference %"]], on="Amenity", suffixes=("", " pooled")
                )
                flips = pair[(pair["Difference %"] * pair["Difference % pooled"]) < 0].copy()
                if not flips.empty:
                    flips["Gap"] = (flips["Difference %"] - flips["Difference % pooled"]).abs()
                    f = flips.nlargest(1, "Gap").iloc[0]
                    st.info(
                        f"Example of composition sensitivity: {f['Amenity']} has a pooled association of {f['Difference % pooled']:+.1f}%, but {f['Difference %']:+.1f}% within {f['Type']} (n={int(f['With amenity'])} with, {int(f['Without amenity'])} without). The direction changes after separating property types."
                    )
            with st.expander("Amenity comparison denominators"):
                st.dataframe(
                    compare.style.format(
                        {
                            "Difference %": "{:+.1f}",
                            "Median with": "{:,.0f}",
                            "Median without": "{:,.0f}",
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )
        else:
            st.info("No property-type amenity comparison meets both sample-size thresholds.")

    with quality:
        st.subheader("Data quality and representativeness")
        rate = 100 * repeats / len(scope)
        st.write(
            f"**{repeats:,} extra records** ({rate:.1f}%) in {repeat_rows:,} records belonging to repeated exact feature combinations. These patterns need verification; distinct units in one building may share a price and area."
        )
        missing = (
            scope.groupby("Type")[NUM_FEATURES + list(AMENITIES)]
            .agg(lambda s: s.isna().mean() * 100)
            .T
        )
        missing = missing.loc[missing.max(axis=1).gt(0)].sort_values(
            by=list(missing.columns), ascending=False
        )
        if missing.empty:
            st.success("No missing values in the examined model features within this selection.")
        else:
            display_m = missing.copy()
            display_m.index = [
                AMENITIES.get(c, c.replace("_", " ").capitalize()) for c in missing.index
            ]
            fig = px.imshow(
                display_m,
                color_continuous_scale=[[0, "#f4f8fc"], [0.5, "#e8b174"], [1, "#a23d1f"]],
                zmin=0,
                zmax=100,
                text_auto=".1f",
                aspect="auto",
                title="Missing input values by property type (%)",
                labels={"x": "Property type", "y": "Input feature", "color": "Missing %"},
            )
            fig.update_layout(height=max(340, 39 * len(display_m) + 120))
            show_chart(
                fig,
                "Each cell is the percentage missing within that property type, not within all records. Missing values are handled within the fitted pipeline, not replaced before splitting.",
            )
            flat = missing.stack()
            f, t = flat.idxmax()
            st.info(
                f"Largest observed missingness: {AMENITIES.get(f,f.replace('_',' '))} for {t}, {flat.max():.1f}%."
            )
        quality_rows = []
        for typ, d in scope.groupby("Type"):
            x, n = repeat_counts(d)
            quality_rows.append(
                {
                    "Type": typ,
                    "Extra repeats": x,
                    "Repeat-group records": n,
                    "Listings": len(d),
                    "Repeat extras %": 100 * x / len(d),
                }
            )
        qr = pd.DataFrame(quality_rows)
        fig = px.bar(
            qr,
            x="Type",
            y="Repeat extras %",
            color="Type",
            color_discrete_map=TYPE_COLORS,
            text_auto=".1f",
            hover_data=["Extra repeats", "Repeat-group records", "Listings"],
            title="Potential repeat extras by property type",
            labels={"Repeat extras %": "Extra records (%)", "Type": ""},
        )
        fig.update_layout(showlegend=False)
        show_chart(
            fig,
            "Exact matching is a diagnostic, not confirmed property-level duplication. Coordinate rounding is used separately to prevent overlapping model-evaluation groups.",
        )
        if repeats > 0:
            # Sensitivity scenario only: drop extra matching fingerprints, not alleged duplicates.
            key_cols = ["latitude", "longitude", "property_type", "area_sqm", "price"]
            known = scope["latitude"].notna() & scope["longitude"].notna()
            extra = pd.Series(False, index=scope.index)
            extra.loc[known] = scope.loc[known].duplicated(key_cols, keep="first")
            reduced = scope.loc[~extra]
            scenarios = []
            for label, column in [
                ("Median asking price", "price"),
                ("Median price/m²", "price_per_m2"),
            ]:
                original = float(scope[column].median())
                after = float(reduced[column].median())
                scenarios.extend(
                    [
                        {
                            "Indicator": label,
                            "Scenario": "All selected listings",
                            "Indexed median": 100.0,
                            "Median SAR": original,
                            "Listings": len(scope),
                        },
                        {
                            "Indicator": label,
                            "Scenario": "One per exact fingerprint",
                            "Indexed median": 100 * after / original,
                            "Median SAR": after,
                            "Listings": len(reduced),
                        },
                    ]
                )
            ss = pd.DataFrame(scenarios)
            fig = px.bar(
                ss,
                x="Indicator",
                y="Indexed median",
                color="Scenario",
                barmode="group",
                color_discrete_map={
                    "All selected listings": "#2563a5",
                    "One per exact fingerprint": "#16816e",
                },
                text_auto=".1f",
                hover_data={"Median SAR": ":,.0f", "Listings": True},
                title="Sensitivity of median prices to potential repeat records",
                labels={"Indexed median": "Index (all selected listings = 100)", "Indicator": ""},
            )
            fig.update_yaxes(rangemode="tozero")
            fig.add_hline(y=100, line_dash="dash", line_color="#7a8795")
            show_chart(
                fig,
                "A hypothetical one-record-per-fingerprint scenario: both medians are indexed to 100 for a fair comparison across different units. This is a sensitivity check only; the analytical dataset remains unchanged.",
            )
            st.write(
                f"The scenario retains {len(reduced):,} records. Median asking price changes from {sar(scope['price'].median())} to {sar(reduced['price'].median())}; median price per m² changes from {sar(sample_ppm)}/m² to {sar(reduced['price_per_m2'].median())}/m². Distinct colocated units may be wrongly collapsed, so this scenario is not a definitive deduplication."
            )
        st.caption(date_range_caption(scope))
        st.warning(
            "This is a listing snapshot. Listing counts do not measure completed sales or demand; timestamps do not establish a longitudinal price trend. Original raw data may have been filtered upstream."
        )

    with evidence:
        st.subheader("Model evaluation — complete geographic holdout")
        st.caption(
            "These metrics are deliberately independent of the descriptive filters above. Model choice was made with grouped cross-validation on training data, before evaluation on the geographic holdout."
        )
        cols = st.columns(4)
        cols[0].metric("Selected model", best_name, border=True)
        cols[1].metric("Holdout R²", f"{best['R2']:.3f}", border=True)
        cols[2].metric("Holdout MAE", sar(best["MAE"]), border=True)
        cols[3].metric("Holdout MAPE", f"{best['MAPE %']:.2f}%", border=True)
        model_plot = results.sort_values("CV MAE").copy()
        fig = go.Figure(
            [
                go.Bar(
                    name="Grouped CV MAE",
                    x=model_plot["CV MAE"],
                    y=model_plot["Model"],
                    orientation="h",
                    marker_color="#2563a5",
                    error_x=dict(
                        type="data", array=model_plot["CV MAE SD"], color="#6284a3", thickness=1.5
                    ),
                    hovertemplate="%{y}<br>CV MAE: %{x:,.0f} SAR<extra></extra>",
                ),
                go.Bar(
                    name="Geographic test MAE",
                    x=model_plot["MAE"],
                    y=model_plot["Model"],
                    orientation="h",
                    marker_color="#b65c2a",
                    hovertemplate="%{y}<br>Test MAE: %{x:,.0f} SAR<extra></extra>",
                ),
            ]
        )
        fig.update_layout(
            title="Grouped cross-validation versus final holdout MAE",
            barmode="group",
            height=390,
            xaxis_title="MAE (SAR)",
            yaxis_title="",
            legend=dict(orientation="h", y=-0.2),
            yaxis=dict(autorange="reversed"),
        )
        fig.update_xaxes(tickformat=",.0f")
        show_chart(
            fig,
            "Lower is better. CV bars show mean across training folds ± one standard deviation, not confidence intervals. The independent test is used only for evaluation, not model selection.",
        )
        baseline = results.set_index("Model").loc["Linear Regression"]
        if baseline["MAE"] > 0:
            relative = (1 - best["MAE"] / baseline["MAE"]) * 100
            st.info(
                f"Selected model: {best_name}, grouped CV MAE {sar(best['CV MAE'])}. Its test MAE is {abs(relative):.1f}% {'lower' if relative>=0 else 'higher'} than the linear baseline (test MAE {sar(baseline['MAE'])})."
            )
        left, right = st.columns(2)
        with left:
            errors = (
                test.groupby("Type")
                .agg(
                    Listings=("actual", "size"),
                    MAPE=("error %", lambda s: s.abs().mean()),
                    P90=("error %", lambda s: s.abs().quantile(0.90)),
                )
                .reset_index()
            )
            fig = px.bar(
                errors,
                x="Type",
                y="MAPE",
                color="Type",
                color_discrete_map=TYPE_COLORS,
                text_auto=".1f",
                hover_data=["Listings", "P90"],
                title="Holdout error by property type",
                labels={"MAPE": "MAPE (%)", "Type": ""},
            )
            fig.update_layout(showlegend=False, height=350)
            show_chart(
                fig,
                "Hover for count and 90th percentile of absolute percentage error. Differences may reflect sampling and feature quality, not the inherent difficulty of a type.",
            )
        with right:
            pct = test["error %"].abs()
            bins = [0, 10, 20, 30, 50, np.inf]
            labels = ["0–10%", ">10–20%", ">20–30%", ">30–50%", ">50%"]
            er = (
                pd.cut(pct, bins=bins, labels=labels, include_lowest=True)
                .value_counts(sort=False)
                .rename_axis("Error band")
                .reset_index(name="Listings")
            )
            er["Share %"] = 100 * er["Listings"] / len(test)
            fig = px.bar(
                er,
                x="Error band",
                y="Share %",
                text_auto=".1f",
                color_discrete_sequence=[BLUE],
                hover_data=["Listings"],
                title="Absolute percentage error distribution",
            )
            fig.update_layout(height=350, xaxis_title="", yaxis_title="Holdout listings (%)")
            show_chart(
                fig,
                f"{pct.le(20).mean():.1%} of {len(test):,} held-out predictions have an absolute percentage error at or below 20%. Each listing contributes once.",
            )
        # Signed residuals distinguish overestimation from underestimation, unlike MAPE.
        fig = px.box(
            test,
            x="Type",
            y="error %",
            color="Type",
            color_discrete_map=TYPE_COLORS,
            points=False,
            title="Signed percentage error by property type",
            labels={
                "error %": "(prediction − recorded asking price) / recorded price (%)",
                "Type": "",
            },
        )
        fig.add_hline(y=0, line_dash="dash", line_color=INK)
        fig.update_layout(showlegend=False, height=370)
        show_chart(
            fig,
            "Positive values indicate overprediction; negative values indicate underprediction. Boxes show observed quartiles, not confidence intervals. Outlier points are hidden only in the visualization.",
        )
        signed = test.groupby("Type")["error %"].median()
        st.write(
            "Median signed errors: "
            + "; ".join(f"{t}: {v:+.1f}%" for t, v in signed.items())
            + ". Use with sample counts and MAPE to assess directional error."
        )
        if q_log is not None and "covered" in test:
            group_coverage = float(test.groupby("group_id")["covered"].all().mean())
            row_coverage = float(test["covered"].mean())
            coverage = pd.DataFrame(
                {
                    "Coverage type": ["Observed whole-group", "Observed individual listing"],
                    "Coverage %": [100 * group_coverage, 100 * row_coverage],
                }
            )
            fig = px.bar(
                coverage,
                x="Coverage type",
                y="Coverage %",
                text_auto=".1f",
                color_discrete_sequence=["#16816e"],
                title="Calibrated interval: observed holdout coverage",
            )
            fig.update_yaxes(range=[0, 105])
            fig.add_hline(
                y=100 * INTERVAL_LEVEL,
                line_dash="dash",
                line_color=INK,
                annotation_text="Nominal group target",
            )
            show_chart(
                fig,
                "The dashed target applies to whole geographic groups under exchangeability, not individual listings. Observed coverage is not a guarantee for future or individual prices.",
            )
        else:
            st.info(
                "A finite calibrated interval could not be constructed from the available calibration groups."
            )
        st.caption(
            f"Training: {len(fit):,} listings; calibration: {len(cal):,}; geographic test: {len(test):,}. No geographic group overlaps by construction. Grid cells are a proxy rather than verified building IDs. Independent future-period validation remains necessary."
        )
        st.dataframe(
            results.style.format(
                {
                    "CV MAE": "{:,.0f}",
                    "CV MAE SD": "{:,.0f}",
                    "CV R2": "{:.3f}",
                    "R2": "{:.3f}",
                    "MAE": "{:,.0f}",
                    "RMSE": "{:,.0f}",
                    "MAPE %": "{:.2f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )

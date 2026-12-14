"""Small hyper-parameter search for the neural network (CPU only).

Run from the repo root:  python deep_learning/train_mlp.py

It builds the same features as machine_learning/Airbnb_Price_Prediction.ipynb,
takes the train/test split from data/processed/split_assignment.csv, and scores
every config on a validation slice carved out of the TRAIN rows only (grouped by
host_id, so no host is in both the fit and the validation part). The test split
is not touched here.

The output is deep_learning/results/grid_search.json.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
OUT = Path(__file__).resolve().parent / "results" / "grid_search.json"

CONFIGS = [
    dict(hidden=h, alpha=a, lr=lr, activation="relu", batch=256)
    for h in [(64, 32), (128, 64), (256, 128), (256, 128, 64)]
    for a in [1e-4, 1e-3, 1e-2]
    for lr in [1e-3, 3e-3]
] + [
    dict(hidden=[512, 256], alpha=1e-3, lr=5e-4, activation="relu", batch=512),
    dict(hidden=[512, 256], alpha=1e-2, lr=5e-4, activation="relu", batch=512),
    dict(hidden=[512, 256], alpha=3e-3, lr=5e-4, activation="relu", batch=512),
    dict(hidden=[384, 192], alpha=1e-3, lr=5e-4, activation="relu", batch=512),
    dict(hidden=[256, 128], alpha=1e-3, lr=5e-4, activation="relu", batch=512),
    dict(hidden=[256, 128], alpha=3e-3, lr=5e-4, activation="relu", batch=512),
    dict(hidden=[256, 128], alpha=1e-3, lr=1e-3, activation="tanh", batch=512),
]


def build_features():
    """Everything up to (but not including) the model, same as the tree notebook."""
    df = pd.read_csv(DATA / "listings_final.csv", low_memory=False,
                     parse_dates=["last_scraped", "first_review", "last_review"])
    bad = (df["price_missing"].astype(bool) | df["price_outlier"].astype(bool)
           | df["min_nights_outlier"].astype(bool))
    df = df[~bad].copy()

    def count_amenities(s):
        try:
            return len(json.loads(s))
        except Exception:
            return 0

    am_raw = df["amenities"].fillna("[]")
    am = am_raw.str.lower()
    df["n_amenities"] = am_raw.apply(count_amenities)
    key_amenities = {"has_wifi": "wifi", "has_kitchen": "kitchen", "has_ac": "air conditioning",
                     "has_pool": "pool", "has_parking": "parking", "has_washer": "washer",
                     "has_tv": "tv", "has_heating": "heating", "has_elevator": "elevator"}
    for col, kw in key_amenities.items():
        df[col] = am.str.contains(kw, regex=False).astype(int)

    top_types = df["property_type"].value_counts().head(10).index
    df["property_type"] = df["property_type"].where(df["property_type"].isin(top_types), "Other")

    ref_date = df["last_scraped"].max()
    df["days_since_last_review"] = (ref_date - df["last_review"]).dt.days
    df["listing_age_days"] = (ref_date - df["first_review"]).dt.days
    df["nbh_key"] = df["city"] + " | " + df["neighbourhood_cleansed"].fillna("unknown")
    for c in ["host_is_superhost", "host_identity_verified", "has_license",
              "bathroom_shared", "has_reviews"]:
        df[c] = df[c].fillna(False).astype(int)

    num_features = [
        "latitude", "longitude", "dist_center_km", "dist_nearest_landmark_km",
        "landmarks_1km", "landmarks_2km",
        "accommodates", "bedrooms", "beds", "bathrooms", "bathroom_shared", "has_license",
        "n_amenities", *key_amenities.keys(),
        "host_is_superhost", "host_identity_verified", "host_tenure_years",
        "calculated_host_listings_count",
        "availability_30", "availability_365", "minimum_nights_avg_ntm",
        "number_of_reviews", "number_of_reviews_ltm", "reviews_per_month",
        "has_reviews", "days_since_last_review", "listing_age_days",
        "review_scores_rating", "review_scores_location",
        "review_scores_cleanliness", "review_scores_value",
    ]
    cat_onehot = ["city", "room_type", "property_type"]

    model_df = df[["id", "host_id", "price"] + num_features + cat_onehot + ["nbh_key"]].copy()
    model_df["log_price"] = np.log1p(model_df["price"])

    split = pd.read_csv(DATA / "split_assignment.csv")
    model_df = model_df.merge(split[["city", "id", "split"]], on=["city", "id"],
                              how="inner", validate="one_to_one")
    train = model_df[model_df.split == "train"].reset_index(drop=True)
    test = model_df[model_df.split == "test"].reset_index(drop=True)

    def fill_with_group_median(tr, te, col, by):
        med = tr.groupby(by)[col].median().rename("_m").reset_index()
        overall = tr[col].median()
        for d in (tr, te):
            m = d[by].merge(med, on=by, how="left")["_m"].values
            d[col] = d[col].fillna(pd.Series(m, index=d.index)).fillna(overall)

    for c in ["bedrooms", "beds"]:
        fill_with_group_median(train, test, c, by=["room_type", "accommodates"])
    for d in (train, test):
        d["reviews_per_month"] = d["reviews_per_month"].fillna(0)
    for c in num_features:
        med = train[c].median()
        train[c] = train[c].fillna(med)
        test[c] = test[c].fillna(med)

    def smoothed_mean(y, cat, prior, m=20):
        s = y.groupby(cat).agg(["mean", "count"])
        return (s["count"] * s["mean"] + m * prior) / (s["count"] + m)

    global_mean = train["log_price"].mean()
    train["nbh_te"] = np.nan
    loc = train.columns.get_loc("nbh_te")
    for tr, val in GroupKFold(n_splits=5).split(train, groups=train["host_id"]):
        enc = smoothed_mean(train.iloc[tr]["log_price"], train.iloc[tr]["nbh_key"], global_mean)
        train.iloc[val, loc] = train.iloc[val]["nbh_key"].map(enc).fillna(global_mean).values
    enc_full = smoothed_mean(train["log_price"], train["nbh_key"], global_mean)
    test["nbh_te"] = test["nbh_key"].map(enc_full).fillna(global_mean)

    feature_cols = num_features + ["nbh_te"]
    X_train = pd.get_dummies(train[feature_cols + cat_onehot], columns=cat_onehot, dtype=int)
    X_test = pd.get_dummies(test[feature_cols + cat_onehot], columns=cat_onehot, dtype=int)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    return (X_train.values.astype(np.float64), X_test.values.astype(np.float64),
            train["log_price"].values, test["log_price"].values,
            train["host_id"].values.astype(str))


def fit_with_early_stopping(X_fit, y_fit, X_val, y_val, hidden, alpha, lr, batch,
                            max_epochs=400, patience=25, seed=RANDOM_STATE, activation="relu"):
    """Manual early stopping, because sklearn's built-in one splits rows at random
    (a host could then sit in both the fit and the validation part)."""
    scaler = StandardScaler().fit(X_fit)
    Xf = scaler.transform(X_fit).astype(np.float32)
    Xv = scaler.transform(X_val).astype(np.float32)
    model = MLPRegressor(hidden_layer_sizes=hidden, activation=activation, solver="adam",
                         alpha=alpha, learning_rate_init=lr, batch_size=batch,
                         max_iter=1, warm_start=True, random_state=seed, shuffle=True)
    rng = np.random.RandomState(seed)
    n = len(Xf)
    best_mae, best_epoch, best_w, curve = np.inf, 0, None, []
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(n)
        model.partial_fit(Xf[order], y_fit[order])
        val_mae = mean_absolute_error(np.expm1(y_val), np.expm1(model.predict(Xv)))
        curve.append(float(val_mae))
        if val_mae < best_mae - 1e-4:
            best_mae, best_epoch = val_mae, epoch
            best_w = ([c.copy() for c in model.coefs_], [b.copy() for b in model.intercepts_])
        elif epoch - best_epoch >= patience:
            break
    model.coefs_, model.intercepts_ = best_w
    return scaler, model, best_epoch, curve


def main():
    X_train, X_test, y_train, y_test, hosts = build_features()
    print(f"X_train {X_train.shape}  X_test {X_test.shape}")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE)
    fit_idx, val_idx = next(gss.split(X_train, groups=hosts))
    print(f"grid fit rows {len(fit_idx):,}  validation rows {len(val_idx):,}")

    # resume support: a killed run can be restarted and only missing configs are trained
    rows = []
    if OUT.exists():
        rows = json.load(open(OUT)).get("rows", [])
        print(f"resuming, {len(rows)} configs already recorded")
    done = {(tuple(r["hidden"]), r["alpha"], r["lr"], r["activation"], r["batch"]) for r in rows}

    for i, cfg in enumerate(CONFIGS):
        if (tuple(cfg["hidden"]), cfg["alpha"], cfg["lr"], cfg["activation"], cfg["batch"]) in done:
            continue
        t0 = time.time()
        scaler, model, best_epoch, curve = fit_with_early_stopping(
            X_train[fit_idx], y_train[fit_idx], X_train[val_idx], y_train[val_idx],
            hidden=tuple(cfg["hidden"]), alpha=cfg["alpha"], lr=cfg["lr"],
            batch=cfg["batch"], activation=cfg["activation"])
        rec = dict(hidden=list(cfg["hidden"]), alpha=cfg["alpha"], lr=cfg["lr"],
                   activation=cfg["activation"], batch=cfg["batch"], seed=RANDOM_STATE,
                   best_epoch=best_epoch, val_mae=round(float(min(curve)), 3),
                   epochs_run=len(curve))
        rows.append(rec)
        print(i, rec, flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(note="Grouped-validation MAE (price units) for each config tried. "
                            "Validation = 15% of train, grouped by host_id.",
                       n_configs=len(rows),
                       rows=sorted(rows, key=lambda r: r["val_mae"])),
                  open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()

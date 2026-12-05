

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from systems_final_project.data.config import CLEAN_HOURLY, FEATURES_DIR, RESULTS_DIR, PREDICTIONS_DIR
from systems_final_project.features import load_features, load_hourly
from systems_final_project.physics import ROUTED_GAUGES, RoutingModel, routing_design

# Folder where the predictions are saved.
OUT = PREDICTIONS_DIR


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

# Feature groups, in the order their columns are given to the models.
INPUTS = ("point", "upstream", "rain_obs", "season", "flags")

# Which feature groups each trained model uses.
MODEL_INPUTS = {
    "linear": INPUTS,
    "gbm_A": INPUTS,
    # gbm_AR_mono also gets the routing forecast "phys" and monotonic constraints.
    "gbm_AR_mono": INPUTS,
    # Ablation: does adding Elizabeth help at all?
    "gbm_A_eliz": INPUTS + ("upstream_eliz",),
}

REFERENCE = "persistence"
TREND = "persistence_trend"
MAIN = (REFERENCE, TREND, "linear", "gbm_A", "gbm_AR_mono")
ABLATIONS = ("gbm_A_eliz",)
ALL_MODELS = MAIN + ABLATIONS

# Current upstream levels.
UPSTREAM_LEVELS = ("natrona", "kittanning", "sutersville")

# Gauges where a rise means more water is on its way to the Point.
UPSTREAM_RISE_GAUGES = tuple(ROUTED_GAUGES) + ("elizabeth",)

# How much (in feet) we raise the upstream gauges for the consistency check.
PERTURB_FT = 0.5

# GBM settings to use if tune.py has not been run.
DEFAULT_GBM = {
    "learning_rate": 0.05,
    "max_iter": 400,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 0,
}

# Trend baseline settings to use if tune.py has not been run.
DEFAULT_TREND = {"window_h": 6, "damp": 1.0}

TUNING_FILE = RESULTS_DIR / "tuning.json"


# ---------------------------------------------------------------------------
# Splitting into folds
# ---------------------------------------------------------------------------

SPLIT = "walk_forward"           # the other option is "loyo"
VALIDATION_YEAR = 2018           # walk_forward: used for tuning, never a test year
TEST_YEARS = range(2019, 2027)   # walk_forward: WY2027 is only a partial year


def fold_years(f, split=SPLIT):
    """Return the water years that get held-out predictions."""
    all_years = []
    for year in f["water_year"].dropna().unique():
        all_years.append(int(year))
    all_years.sort()

    # Leave-one-year-out tests every year.
    if split == "loyo":
        return all_years

    # Walk-forward only tests the years in TEST_YEARS.
    test_years = []
    for year in all_years:
        if year in TEST_YEARS:
            test_years.append(year)
    return test_years


def train_mask(issue_wy, target_wy, test_wy, split=SPLIT):
    if split == "loyo":
        # Use every other year.
        issue_not_in_test = issue_wy != test_wy
        target_not_in_test = target_wy != test_wy
        return issue_not_in_test & target_not_in_test

    # Walk-forward: only use years before the test year.
    issue_before_test = issue_wy < test_wy
    target_before_test = target_wy < test_wy
    return issue_before_test & target_before_test

def load_tuning():
    if TUNING_FILE.exists():
        text = TUNING_FILE.read_text()
        return json.loads(text)
    return {"gbm": {}, "trend": {}}


def gbm_params(tuning=None):
    if not tuning:
        tuning = load_tuning()

    params = DEFAULT_GBM.copy()
    for key, value in tuning["gbm"].items():
        params[key] = value
    return params


def trend_settings(h, tuning=None):

    if not tuning:
        tuning = load_tuning()

    trend_tuning = tuning["trend"]
    key = str(h)
    if key in trend_tuning:
        return trend_tuning[key]
    return DEFAULT_TREND


def trend_forecast(point, h, window_h, damp):
  
    level_before = point.shift(window_h)
    rate = (point - level_before) / window_h
    rate = rate.fillna(0.0)
    return point + damp * rate * h


def make_estimator(name, gbm_settings):

    if name == "linear":
        # Replace missing inputs with the training median (and add a
        # "was missing" column for each input).
        imputer = SimpleImputer(strategy="median", add_indicator=True)
        # Put every input on the same scale.
        scaler = StandardScaler()
        regression = LinearRegression()
        return make_pipeline(imputer, scaler, regression)

    # The GBM can handle missing inputs on its own.
    return HistGradientBoostingRegressor(**gbm_settings)


def features_for(meta, name="gbm_A"):
    columns = []
    for group in MODEL_INPUTS[name]:
        for column in meta["feature_groups"][group]:
            columns.append(column)
    return columns

def _rises_with_upstream(column):

    # Current upstream levels.
    if column in UPSTREAM_LEVELS:
        return True

    # Recent rises, e.g. "natrona_d6" = change in the Natrona level over 6 hours.
    gauge = column.split("_")[0]
    if gauge not in UPSTREAM_RISE_GAUGES:
        return False
    if column.endswith("_d1") or column.endswith("_d6") or column.endswith("_d12"):
        return True
    return False


def monotonic_constraints(feats):
  
    constraints = {}
    for column in feats:
        if _rises_with_upstream(column):
            constraints[column] = 1
        elif column.startswith("rain_"):
            constraints[column] = 1
        elif column == "phys":
            constraints[column] = 1
    return constraints


def perturb_upstream(X, delta):
    X_perturbed = X.copy()
    for column in X.columns:
        if _rises_with_upstream(column):
            X_perturbed[column] = X[column] + delta
    return X_perturbed


def routing_designs(f, horizons):
  
    all_levels = load_hourly(CLEAN_HOURLY)
    levels = all_levels[list(ROUTED_GAUGES)]
    levels = levels.reindex(f.index)

    designs = {}
    for h in horizons:
        designs[h] = routing_design(levels, h)
    return designs


def routing_fit(f, designs, train):
 
    targets = {}
    for h in designs:
        targets[h] = f[f"y_{h}h"]

    model = RoutingModel()
    model = model.fit(designs, f["point"], targets, train)
    predicted_change = model.predict_change(designs, f["point"])
    return model, predicted_change


def routing_by_fold(f, horizons, split=SPLIT):

    designs = routing_designs(f, horizons)

    issue_wy = f["water_year"]
    longest_horizon = max(horizons)
    target_wy = f["water_year"].shift(-longest_horizon)
    has_level_now = f["point"].notna()

    routing = {}
    for year in fold_years(f, split):
        train = train_mask(issue_wy, target_wy, year, split) & has_level_now
        train = train.to_numpy()
        routing[year] = routing_fit(f, designs, train)
    return routing


def held_out(f, h, fit_predict, split=SPLIT):

    target = f"dy_{h}h"

    pred = pd.Series(np.nan, index=f.index)
    pert = pd.Series(np.nan, index=f.index)

    issue_wy = f["water_year"]
    target_wy = issue_wy.shift(-h)
    has_level_now = f["point"].notna()
    has_target = f[target].notna()

    for wy in fold_years(f, split):
        test = has_level_now & (issue_wy == wy)
        train = has_target & has_level_now & train_mask(issue_wy, target_wy, wy, split)

        change, perturbed_change = fit_predict(train, test, target, wy)

        # The models predict a change, so add it to the current level.
        level_now = f.loc[test, "point"].to_numpy()
        pred[test] = level_now + change
        pert[test] = level_now + perturbed_change

    return pred, pert


def run_persistence(f, horizons, in_test):
    out = {}
    for h in horizons:
        out[f"pred_{h}h"] = f["point"].where(in_test)
        out[f"pert_{h}h"] = f["point"].where(in_test)
    return out


def run_trend(f, horizons, in_test, tuning):
    out = {}
    for h in horizons:
        settings = trend_settings(h, tuning)
        forecast = trend_forecast(f["point"], h, settings["window_h"], settings["damp"])
        forecast = forecast.where(in_test)
        out[f"pred_{h}h"] = forecast
        out[f"pert_{h}h"] = forecast
    return out


def run_trained_model(f, meta, name, split, tuning):
    horizons = meta["horizons"]
    feats = features_for(meta, name)
    uses_physics = name == "gbm_AR_mono"

    # The physics model needs a routing model fitted for each fold.
    routing = None
    if uses_physics:
        routing = routing_by_fold(f, horizons, split)

    params = gbm_params(tuning)
    if uses_physics:
        params["monotonic_cst"] = monotonic_constraints(feats + ["phys"])

    out = {}
    for h in horizons:

        # held_out calls this once per test year. It uses h from the loop above.
        def fit_predict(train, test, target, wy):
            # Build the inputs. The physics model gets the routing forecast too.
            if uses_physics:
                routing_model, routing_change = routing[wy]
                X = f[feats].copy()
                X["phys"] = routing_change[h]
            else:
                X = f[feats]

            # Train on this fold's training rows.
            model = make_estimator(name, params)
            model.fit(X[train], f.loc[train, target])

            # Inputs for the test rows, and the same inputs with upstream raised.
            X_test = X[test]
            X_perturbed = perturb_upstream(X_test, PERTURB_FT)
            if uses_physics:
                # Raising upstream also raises the routing forecast.
                gain = routing_model.step_gain(h)
                X_perturbed["phys"] = X_test["phys"] + PERTURB_FT * gain

            change = model.predict(X_test)
            perturbed_change = model.predict(X_perturbed)
            return change, perturbed_change

        pred, pert = held_out(f, h, fit_predict, split)
        out[f"pred_{h}h"] = pred
        out[f"pert_{h}h"] = pert

    return out


def run(f, meta, name, split=SPLIT):
    horizons = meta["horizons"]
    test_years = fold_years(f, split)
    in_test = f["water_year"].isin(test_years)
    tuning = load_tuning()

    if name == REFERENCE:
        return run_persistence(f, horizons, in_test)

    if name == TREND:
        return run_trend(f, horizons, in_test, tuning)

    assert name in MODEL_INPUTS, f"unknown model {name}; choose from {ALL_MODELS}"
    return run_trained_model(f, meta, name, split, tuning)

# Saving and loading


def save(name, cols, split, test_years):
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(cols)
    table.to_parquet(OUT / f"{name}.parquet")
    info = {"split": split, "test_years": test_years}
    (OUT / f"{name}.json").write_text(json.dumps(info))


def load(name, horizons, kind="pred"):
    table = pd.read_parquet(OUT / f"{name}.parquet")

    forecasts = {}
    for h in horizons:
        forecasts[h] = table[f"{kind}_{h}h"]
    return forecasts


def split_info(name):
    path = OUT / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: rerun `python -m systems_final_project.models --force`")
    return json.loads(path.read_text())


def is_current(name, split):
    pred_path = OUT / f"{name}.parquet"
    info_path = OUT / f"{name}.json"

    if not pred_path.exists() or not info_path.exists():
        return False

    # The files the predictions depend on.
    input_files = [FEATURES_DIR / "features.parquet"]
    if TUNING_FILE.exists():
        input_files.append(TUNING_FILE)

    # If any of them changed after the predictions were saved, retrain.
    for path in input_files:
        if pred_path.stat().st_mtime < path.stat().st_mtime:
            return False

    info = json.loads(info_path.read_text())
    return info["split"] == split


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs="*", default=list(ALL_MODELS), choices=list(ALL_MODELS))
    parser.add_argument("--split", choices=["walk_forward", "loyo"], default=SPLIT)
    parser.add_argument("--force", action="store_true", help="retrain even if predictions are current")
    args = parser.parse_args()

    f, meta = load_features()
    years = fold_years(f, args.split)
    print(f"split: {args.split}, test water years {years[0]}-{years[-1]}")

    # Show the main GBM settings.
    settings_to_show = ("max_iter", "max_leaf_nodes", "min_samples_leaf", "learning_rate")
    shown = {}
    for key, value in gbm_params().items():
        if key in settings_to_show:
            shown[key] = value

    if TUNING_FILE.exists():
        source = "(tuned)"
    else:
        source = "(defaults: tune has not run)"
    print("GBM settings:", shown, source)

    # Train (or skip) each model.
    for name in args.run:
        if is_current(name, args.split) and not args.force:
            print(f"{name}: kept existing predictions (current)")
            continue

        start_time = time.time()
        predictions = run(f, meta, name, args.split)
        save(name, predictions, args.split, years)
        seconds = time.time() - start_time
        print(f"{name}: done in {seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
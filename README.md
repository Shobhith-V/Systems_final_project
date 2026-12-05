
# Forecasting High Water at Pittsburgh's Point

Group 3 · Systems and Toolchains for AI Engineers (06-763), Fall 2026

We forecast the water level at the Point (where the Allegheny and Monongahela meet to form the
Ohio) 6, 12 and 24 hours ahead from upstream USGS river gauges and rainfall, and raise a warning
when the level is expected to reach 18 ft (the NWS action stage).

**Dashboard:** [https://pittsburghfloodforecast.streamlit.app/](https://pittsburghfloodforecast.streamlit.app/)


Our project is hosted on github at the repo [github.com/Shobhith-V/Systems_final_project](https://github.com/Shobhith-V/Systems_final_project) . The branch which contains our main code is named pipeline. To reproduce our results any user can follow the given steps. 

```Shell
git clone https://github.com/Shobhith-V/Systems_final_project
cd Systems_final_project
git checkout pipeline
uv sync
```

`uv sync` creates `.venv/` with the exact package versions pinned in `uv.lock`, and installs this
project as a package. 

if using the zip file with all the code instead of the github repository then only the following commands are required after unzipping and cd to that directory 

```Shell
uv sync
```

```Shell
uv run python -m systems_final_project.pipeline
```

The raw data is already present in data/raw so with this one command all the results can be regenerated without downloading anything.  This command runs all the stages in order and takes a few minutes. 

To run the dashboard locally this command can be used

```Shell
uv run streamlit run src/systems_final_project/dashboard.py
```

It opens at [http://localhost:8501](http://localhost:8501) and only reads files the pipeline wrote, so run the pipeline
first.

This is the repository layout  

```
data/
  raw/          USGS gauges (6 gauges × 12 water years) and Open-Meteo rain (4 locations)
  clean/        hourly.parquet: one row per hour, all gauges and rain, UTC
  features/     model inputs and targets
results/        predictions, scores, failure tables, figures
notebooks/      exploration and figure scripts
src/systems_final_project/
  data/         config.py, download_usgs.py, download_rain.py, inspect_data.py, clean.py
  features.py   51 inputs, targets at +6/+12/+24 h
  tune.py       settings chosen on the validation year (WY2018)
  models.py     persistence, trend rule, linear regression, gradient boosting
  physics.py    routing model used by the physics-informed GBM
  evaluation.py, failures.py   scores, warnings, failure cases
  dashboard.py  Streamlit app
  pipeline.py   runs every step
tests/          checks that training never uses future data
```

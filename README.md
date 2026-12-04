# Chicago Food Inspections

DSAA1001 Assessment 2 · Group 09

[Group09_final.ipynb](Group09_final.ipynb) explores the inspection data, compares models on future periods, and writes `predictions.csv`. The brief for the City Health Commissioner is the final section of the notebook.

## Data

The historical [City of Chicago Food Inspections dataset](https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5) was downloaded on 12 October 2026. It contains 197,882 rows and 17 columns, with inspections from 4 January 2016 to 9 October 2026. The course supplied `test_input.csv` with 654 unlabeled rows. These are the only datasets used.

| Historical columns with missing values | Missing rate |
| --- | ---: |
| Violations | 28.5064% |
| Facility Type | 0.5205% |
| Latitude, Longitude, Location | 0.3482% each |
| AKA Name | 0.2527% |
| City | 0.0632% |
| State | 0.0369% |
| Risk | 0.0197% |
| Zip | 0.0061% |
| License # | 0.0035% |
| Address, Inspection Type | 0.0005% each |

All other historical columns have no missing values. GitHub stores the historical CSV in a ZIP. The Canvas package includes the same CSV directly and its download metadata.

## Run

From the project folder, set up Python 3.12 and install the dependencies once.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open `Group09_final.ipynb` and select **Restart Kernel and Run All**. Allow about **1–2 minutes** on a typical machine after setup. The notebook reads the files in the project folder and writes `predictions.csv` beside it. It runs without network access after the dependencies are installed.

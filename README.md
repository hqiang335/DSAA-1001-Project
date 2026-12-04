# Chicago Food Inspections · Group 09

[Group09_final.ipynb](Group09_final.ipynb) is the submission notebook for this revision. It links data quality and five EDA figures to the rolling validation, model decision, retrospective evaluation and [official prediction export](predictions.csv). [REVISION_REVIEW.md](REVISION_REVIEW.md) records how this revision relates to the initial submission and lists its results and limitations.

## Reproduce the notebook

Use Python 3.12. Install the exact versions below once, then run the notebook entirely from the repository root. The Linux x86-64 wheel bundle distributed with this review permits a fresh offline installation and requires a compatible host and Python. It contains only software dependencies. The frozen snapshot, its checksum metadata, and the unlabeled course CSV are tracked in this repository.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements_rolling.lock.txt
jupyter lab
```

Open the notebook and select **Restart Kernel and Run All**. By default it loads the saved development report, checks the report's source fingerprints, refits the five-model feature ladder on 2026 Q2, reproduces the archived freeze, fits and evaluates the revised freeze, and writes the official CSV. Set `RERUN_FULL_STUDY = True` to run the complete search and save it separately. The official prediction cell accepts only the provided unlabeled input and leaves the archived CSV intact.

Full development rerun, with optional row-level prediction logs written outside tracked files:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python rolling_revision.py \
  --output rolling_results_rerun.json --oof-dir /path/to/local/evidence --jobs 3
```

Locked inference from the command line:

```bash
python predict_official.py test_input.csv --lock rolling_model.json --output predictions.csv
```

## Evidence and provenance

| Item | Purpose |
| --- | --- |
| [Source metadata](data/snapshot_metadata.json) | October 12 historical snapshot with 197,882 inspections, observed dates ending October 9, and CSV SHA-256. |
| [Rolling experiment report](rolling_results.json) | All configurations and per-window metrics, decisions, thresholds, short-window comparisons, paired intervals and model explanations. |
| [New frozen configuration](rolling_model.json) | Model parameters, feature list, policy and threshold fixed from development data through June 2026. |
| [Original deliverables](archive/group09_initial/) | Byte-identical initial Notebook, frozen model, predictions and README at commit `d8a0d0b`. |
| [Annual evidence](lab8_results.json.gz) and [prior final evidence](final_evidence_public.json) | Previous experiment records retained at their original paths. The original scripts and full reproducibility instructions are described in the archived README. |

The archived and revised scores for July–October 2026 are retrospective. The earlier EDA included summaries from 2026, and the original frozen results were already examined. Official hidden outcomes, scores and errors are excluded from all selection and experimental inputs.

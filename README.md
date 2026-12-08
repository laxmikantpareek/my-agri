# Crop Recommendation System

A Flask dashboard that recommends a dataset crop from seven soil and environmental inputs using a supervised Random Forest classifier. It is an educational decision-support prototype, not agronomic advice. It cannot establish yield or suitability for a particular farm; consult local agricultural experts.

## Dataset and provenance

The included `data/Crop_recommendation.csv` is the publicly mirrored **Crop Recommendation Dataset** published on [Kaggle by Atharva Ingle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset), downloaded without modification from [this GitHub mirror](https://github.com/dipanshuuydv/crop-recommendation-ml/blob/main/Crop_recommendation.csv). Its upstream collection and generation methodology is not adequately documented in the mirror; it should not be assumed to contain independently verified field measurements. Review the original dataset's terms before redistribution or production use. No rows were fabricated by this project.

To replace it, download the CSV from the source, place it at `data/Crop_recommendation.csv`, and retrain. Required headers are `N,P,K,temperature,humidity,ph,rainfall,label`; label is the crop class. Blank, nonnumeric and nonfinite feature values and missing labels are dropped during training. At least two classes with enough samples for a stratified split are required. N/P/K are dataset nutrient ratios/indices; the source does not establish a reliably transferable unit, so do not assume your laboratory readings use the same scale. Temperature is °C, relative humidity is %, pH is on the 0–14 scale, and rainfall is in mm; the source does not clearly establish the rainfall period. Use compatible measurements and interpret predictions with caution.

## Run locally

Requires Python 3.10 or newer. From the project directory:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
python app.py
```

Visit http://127.0.0.1:5000. An alternative dataset can be used with `python train.py --dataset path/to/file.csv`. Run `python -m unittest discover -s tests -v` for training, route, prediction, missing-model and input-validation tests. Training must be run before prediction; if the model is absent, the form gives a helpful error. The server binds locally by default; use `HOST=0.0.0.0 PORT=5000 python app.py` if required in a trusted preview environment. The Flask development server is not intended for production.

## Evaluation and artifacts

Training uses an 80/20 stratified holdout split, random seed 42, and 200 trees. `models/metrics.json` contains test accuracy, macro precision, macro recall, per-class metrics, matrix, dataset SHA-256, and library version. `models/confusion_matrix.csv` has actual classes as rows and predicted classes as columns. `models/crop_model.joblib` includes the model and training-set ranges and per-crop descriptive statistics. The home page reads the actual generated metrics. A fixed split is not a substitute for external validation; no real-world performance is implied. The confidence is the forest's uncalibrated average class probability, not a guarantee of a successful harvest. Values outside observed training ranges trigger a warning. Per-crop summaries are observed training data, not agronomic growing requirements.

Only load joblib files from trusted sources (deserialization can execute code). Retrain with the installed scikit-learn version when moving environments. Do not deploy this development app exposed to the internet without a production WSGI server, threat assessment, request limits and monitoring.

## Structure

- `app.py` — Flask routes and server-side validation
- `train.py` — data cleaning, training, evaluation and serialization
- `templates/`, `static/` — dashboard pages, responsive CSS and JavaScript
- `data/` — source dataset
- `models/` — generated classifier and evaluation results
- `tests/test_app.py` — end-to-end Flask test-client and training checks

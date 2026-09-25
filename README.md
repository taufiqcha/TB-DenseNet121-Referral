# Confidence-guided DenseNet121 for three-class TB screening

Code for *A confidence-guided DenseNet121 web tool for three-class tuberculosis
screening on chest radiographs: Multi-source evaluation and radiologist referral*.

`code/referral.py` holds the method itself, namely the confidence-guided referral rule
of Eq. (1), the referral share and retained accuracy of Eq. (2), the expected
calibration error of Eq. (3), and Algorithm 1, which applies these three equations
overall and per source. `code/train.py` holds the DenseNet121 pipeline of Sections 2.2
to 2.4, with the preprocessing, the seeded split, the augmentation, the frozen
backbone with the classification head, the five-fold cross-validation, the repeated
final runs, and the backbone comparison. `code/app.py` is the Gradio web tool of
Section 2.6, which applies the referral rule at a threshold of 0.70 and shows a
Grad-CAM map. `code/heldout_analysis.py`, `code/label_audit.py`, and
`code/hypothesis_tests.py` recompute every value in Sections 3.2 to 3.5 from the
archived per-image predictions. `results/` holds these predictions, the Darwin tag of
every held-out Non-TB image, and the computed results.

## Data

The four public collections are the [Montgomery County and Shenzhen
sets](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/index.html)
(NLM), the [TB Chest X-ray
Database](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset)
(Kaggle), and the [Darwin COVID-19 X-ray
dataset](https://github.com/v7labs/covid-19-xray-dataset) (V7 Labs). `train.py` reads
PNG images under the original filenames from three folders, `Normal/`,
`Tuberculosis/`, and `NonTuberculosis/`.

## Run

Python 3.11.

```bash
pip install -r requirements.txt
cd code
python3 heldout_analysis.py
python3 label_audit.py
python3 hypothesis_tests.py
python3 train.py --data /path/to/dataset --mode cv --quick
python3 train.py --data /path/to/dataset --mode cv
python3 train.py --data /path/to/dataset --mode final --runs 12 --heldout ../results/heldout_predictions.csv
python3 train.py --data /path/to/dataset --mode final --backbone DenseNet169 --heldout ../results/heldout_predictions.csv
python3 app.py --model ../runs/DenseNet121_run01/final_model.keras
```

The three analysis scripts need only `results/` and finish within seconds. The
bootstrap in these scripts uses seed 42, so each run rewrites the JSON files in
`results/` with the same values. `--quick` runs every code path of `train.py` at toy
size first. `--heldout` reuses the exact held-out partition of the article. `train.py`
writes the models, the training histories, and the per-image held-out predictions of
each run to `runs/`. `heldout_analysis.py` reads a new run after the
`heldout_predictions.csv` of that run is copied into `results/`. The trained model of
the article is available from the corresponding author on reasonable request.

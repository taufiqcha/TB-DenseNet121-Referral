# Three-class TB screening on chest radiographs

Code and results for *An experimental deep learning web tool for three-class tuberculosis screening on chest radiographs: Multi-source evaluation, external validation, and radiologist referral*. The tool is experimental, not clinically validated, and not for diagnosis.

`data/data_list.csv` lists the 16,089 images with label, original study label (`old_label`), fold, patient unit, and age band. `results/` holds the result files. Not included are the radiographs, the clinical readings and the findings per image derived from them, the pair lists of `duplicate_check.py` (its summary is in `results/duplicate_check/summary.json`), the class probabilities of the 50 models, and the trained models. The models are available from the corresponding author on reasonable request.

## Data

Place the Kaggle copies in `data/raw/` (or in the folder named by `CXR_RAW`) under these paths. The random draws follow the file order, so the folder names must stay the same.

| Dataset | Folder |
|---|---|
| Montgomery, Shenzhen | `datasets/kmader/pulmonary-chest-xray-abnormalities` |
| TB Chest X-ray Database | `datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset` |
| Kermany et al. | `datasets/paultimothymooney/chest-xray-pneumonia` |
| TBX11K | `datasets/usmanshams/tbx-11` |
| RSNA Pneumonia Detection Challenge | `competitions/rsna-pneumonia-detection-challenge` |

## Run

Python 3.11. The models were trained on Kaggle with Keras 3.13.2 on two NVIDIA T4 GPUs.

```bash
pip install -r requirements.txt
cd code
for s in duplicate_check data_list match_findings train evaluate correct_findings binomial_test repeated_patients \
         gradcam gradcam_intervals tables figure_2; do python3 $s.py; done
python3 app.py --target 0.95
```

`binomial_test.py`, `repeated_patients.py`, `gradcam_intervals.py`, `tables.py`, and `figure_2.py` need only `data/` and `results/`. `train.py --worker k --workers n` splits the 50 runs over n GPUs, and `--quick` tests the code without ImageNet weights. `data_list.py` downloads the RSNA-to-NIH mapping, and `train.py` downloads the ImageNet weights. Each script overwrites its own output files.

| Script | Output | Paper |
|---|---|---|
| `duplicate_check.py` | `results/duplicate_check/` | Section 3.1 |
| `data_list.py` | `data/data_list.csv`, `data_summary.json` | Table 1 |
| `match_findings.py`, `correct_findings.py` | `findings.csv`, `findings_corrected.csv` | Table 5 |
| `train.py` | `results/predictions/`, `work/models/` | Table 2 |
| `evaluate.py` | `selection.csv`, `metrics.csv`, `differences.csv`, `confusion_chosen.csv`, `groups.csv`, `missed_tb.csv`, `operating_points.csv`, `tb_thresholds_chosen.csv`, `evaluation.json` | Sections 3.2–3.6 |
| `binomial_test.py` | `binomial_missed.json` | Section 3.5 |
| `repeated_patients.py` | `repeated_patients.json` | Section 3.3 |
| `gradcam.py`, `gradcam_intervals.py` | `gradcam_images.csv`, `gradcam_summary.json`, `gradcam_ci.json` | Section 3.7, Fig. 3b |
| `tables.py` | `tables.txt` | Tables 3–6 and S1 |
| `figure_2.py` | `figure_2.pdf` | Fig. 2 |
| `app.py` | Local web tool | Section 2.9 |

`common.py`, `radiograph.py`, `readings.py`, and `cam.py` are shared modules. The finding rows of `groups.csv` precede the 11 manual corrections in `data/finding_corrections.csv`.

## Sources

The radiographs must be obtained from the original providers, and their terms apply. The NIH Clinical Center provided the [ChestX-ray](https://nihcc.app.box.com/v/ChestXray-NIHCC) images behind the [RSNA challenge](https://www.rsna.org/rsnai/ai-image-challenge/rsna-pneumonia-detection-challenge-2018) (Wang et al., CVPR 2017, pp. 3462-3471; Shih et al., Radiol Artif Intell 2019, doi:10.1148/ryai.2019180041). The National Library of Medicine and Shenzhen No. 3 People's Hospital provided the Montgomery and Shenzhen sets (Jaeger et al., doi:10.1109/TMI.2013.2284099; Candemir et al., doi:10.1109/TMI.2013.2290491). The paper cites all six datasets.

License: CC BY 4.0

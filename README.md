# Diabetic retinopathy benchmark: Kaggle methods, YOLO26 and vision transformers

A reproducible benchmark for binary diabetic retinopathy (DR) detection, run on the Kaggle dataset
[Diagnosis of Diabetic Retinopathy](https://www.kaggle.com/datasets/pkdarabi/diagnosis-of-diabetic-retinopathy)
(Parisa Karimi Darabi, MIT licence). The dataset holds 2,838 APTOS-2019 fundus photographs at 224×224 pixels, with fixed
train/valid/test splits. The positive class is DR (APTOS grades 1–4).

The full write-up is in [`report/`](report/) (LaTeX, ready to upload to Overleaf).

## What was done

1. **Data analysis.** The training split was described with 34 handcrafted image features. The frame shape left
   by the camera and the export pipeline turned out to be a strong *acquisition shortcut*: eight
   field-of-view geometry features alone reach a test AUC of 0.958.
2. **Phase 1 benchmark (20 models).** The Kaggle notebook architectures (VGG16/19, ResNet18/50/152, DenseNet121,
   InceptionV3, Xception, MobileNetV2, EfficientNet-B0/B3, the dataset owner's CNN, and a from-scratch ViT-B), YOLO26n/s/m-cls,
   and pretrained ViT-S/B and Swin-T/S were all trained under one protocol on CPU.
3. **Phase 2 improvement arms.** ResNet18, ViT-S/16 and YOLO26m-cls were each retrained with one change at a time:
   Ben Graham preprocessing, CLAHE, frame normalisation, frame normalisation plus Ben Graham, strong augmentation with label
   smoothing, or 384 px input. The best arm per backbone, chosen on the validation set, was then rerun with
   three seeds, and mean-probability ensembles were evaluated.

Every model was evaluated on the test set three ways:
- standard metrics: AUC with DeLong CI, plus accuracy, sensitivity, specificity, F1 and MCC with bootstrap CIs;
- shortcut-controlled views: AUC on the full-frame subset, and the AUC gained over the geometry-only score;
- sensitivity broken down by APTOS grade.

## Main results

- All pretrained models reach a test AUC of 0.987–0.995 and 96–98% accuracy, and none differs significantly
  from the reference (DenseNet121). The from-scratch models score lower (0.981 and 0.970).
- Every pretrained model carries significant information beyond frame geometry (ΔAUC +0.029 to +0.038).
- No Phase 2 change, seed or ensemble improves significantly on the benchmark. Seed-to-seed variation
  (up to 0.011 AUC) is as large as any arm effect.
- Frame normalisation removes most of the shortcut without losing accuracy. Ben Graham preprocessing and
  384 px upsampling do not help.
- The best ensembles reach 97.8% accuracy. Their only errors are five test images that nearly every model
  misclassifies: three mild-DR and two blurred no-DR images.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | Feature analysis (`01`–`04`), Kaggle notebook survey (`06`–`07`), preprocessing (`preprocess.py`, `08`), training (`train_timm.py`, `train_yolo_cls.py`), evaluation (`evaluate.py`), Phase 2 selection, ensembles and summary (`select_finalists.py`, `09`, `10`), CPU job scheduling (`queue_runner.py`, `launch_when_idle.sh`), report assets (`make_report_assets.py`) |
| `results/` | Result tables (TSV/CSV): EDA, Phase 1, Phase 2, and per-image test predictions of every model |
| `figures/` | All figures (PNG at 600 dpi, plus PDF) |
| `report/` | LaTeX report (`main.tex`, `references.bib`, `figures/`, `tables/`) |
| `env/environment.yml` | Conda environment (Python 3.11, CPU PyTorch, timm, Ultralytics) |
| `DESIGN.md` | Study design and the decisions taken at each step |

Model checkpoints, pretrained weights, preprocessed images and logs are not included because of their size.
The dataset itself is not included; download it from Kaggle.

## Reproducing

```bash
conda env create -f env/environment.yml        # creates the dr_retina environment
# Edit the data and project paths at the top of the scripts / job lists (they point to the original server).
python scripts/01_eda_features.py ...          # see each script's docstring for its arguments
python scripts/evaluate.py --runs runs --registry results/registry_phase1.tsv --eda results/eda \
       --out results/phase1 --figdir figures/phase1
python scripts/make_report_assets.py <project_dir> <data_dir>
```

Training jobs are listed in `scripts/jobs_phase*.tsv` and were run on CPU with `scripts/queue_runner.py`.

# DR vs No_DR benchmark — design (draft for confirmation, 2026-11-06)

## Data (verified)
- Kaggle "Diagnosis of Diabetic Retinopathy" (pkdarabi, Parisa Karimi Darabi; ID 4046394, MIT, v2).
  Roboflow 224x224 JPG export of 2,838 / 3,662 APTOS-2019 training images.
- No_DR = APTOS grade 0; DR = grades 1-4 (verified for all 2,838 images against APTOS train.csv).
- Fixed splits: train 2,076 (1,050 DR) / valid 531 (245) / test 231 (113). Test DR grades 1/2/3/4 = 20/65/8/20.
- **Positive class = DR (label 1)** everywhere (the dataset author and alphabetical loaders code DR = 0).

## Dataset findings that shape the design
1. Strong acquisition shortcut: 8 FOV-geometry numbers alone -> test AUC 0.958, accuracy 89.6%.
   Frame shapes are almost pure DR (215x224, 191x224, ...) or pure No_DR (151x201, 208x224, ...);
   only full-frame 224x224 images are mixed (train 27% DR).
2. 10 exact duplicate pairs (17 images, all DR, no label conflict); 2 test + 2 valid images also in train.
3. Lesion proxies are informative (dark compact blobs AUC 0.85, bright blobs 0.73 on train).
4. Mild DR (grade 1) is concentrated in non-full-frame images (train 181/217).

## Common protocol (all timm models)
- Input 224x224, ImageNet normalisation from each checkpoint, ImageNet-1k weights as in Keras applications
  (tv_in1k / tf ports) for the Kaggle-style CNNs.
- AdamW, lr 3e-4 backbone / 3e-3 head, wd 1e-4, 1-epoch warm-up + cosine, batch 32, max 30 epochs,
  early stopping on valid AUC (patience 7), BCE loss, augmentation "basic" (flips, rot 15, mild crop).
- Test-time: horizontal-flip TTA. Seed 42. Valid used only for model selection and threshold choice.
- Transformers (ViT/Swin) use the standard ViT fine-tuning optimiser settings (AdamW lr 1e-4, wd 0.05);
  everything else is identical to the CNN protocol.
- CPU (user approved up to 180 cores for this analysis): jobs pinned to idle physical cores on NUMA node 0
  (0-63, hyperthread siblings 128-191 for data loading) plus 240-255; 16 threads for ViT-B / Swin-S,
  8 threads otherwise (measured: >16 threads or cores shared with other users' jobs slow training down), nice 10.

## User decisions (2026-11-06)
- Kaggle notebook list: user will provide a Kaggle API token; Kaggle-style CNN set finalised after listing notebooks.
- Transformers: ViT-S/16, ViT-B/16, Swin-T, Swin-S.
- Improvement judged on both standard test metrics and shortcut-controlled views.
- 1 seed for Phase 1, 3 seeds for finalists; up to 180 cores.

## Phase 1 — benchmark (Kaggle methods, YOLO, transformers)
| Group | Model | Notes |
|---|---|---|
| Kaggle (verified) | Owner's custom CNN (4 conv 8/16/32/64, FC100, dropout 0.15) | Adam 1e-4, batch 64, 60 epochs, 255 px, flip+rot30, NLL; bugs fixed (no aug/dropout at eval) |
| Kaggle-style TL | VGG16, ResNet50, DenseNet121, InceptionV3, Xception, MobileNetV2, EfficientNet-B0 | typical Kaggle DR transfer-learning backbones; same protocol |
| Newest YOLO | YOLO26n-cls, YOLO26s-cls, YOLO26m-cls | ultralytics 8.4.203, 224 px, 50 epochs, patience 10, flipud+fliplr |
| Transformers | ViT-S/16 (in21k->in1k), Swin-T (in22k->in1k) | optional larger: ViT-B/16, Swin-S |

## Phase 1 result (2026-11-07, all 20 runs)
- Pretrained models: test AUC 0.987-0.995, none significantly different from the reference (DenseNet121,
  best VALID AUC in the Kaggle group); owner CNN 0.981; ViT-B/16 from scratch 0.970; geometry only 0.958.
- 5 test images are wrong in nearly every model (3 grade-1 full-frame DR, 2 blurry other-frame No_DR) -> ceiling.

## Phase 2 — improvement arms (user-confirmed 2026-11-07)
- Backbones, one per family, chosen on VALID: among models within 0.001 of the family's best valid AUC, the
  cheapest -> ResNet18 (CNN), ViT-S/16 (transformer), YOLO26m-cls (YOLO).
- Arms (single seed 42), everything else identical to Phase 1:
  Ben Graham, CLAHE, frame-normalisation (fovnorm), fovnorm + Ben, strong augmentation + label smoothing 0.1
  (timm only; YOLO's default pipeline already has RandAugment + erasing), 384 px upsampled input.
  -> 17 runs (scripts/jobs_phase2.tsv). YOLO reads preprocessed copies in data_preproc/<mode> (same functions).
- Frame-normalisation check: geometry-only AUC 0.958 -> 0.61 (test, all), 0.835 -> 0.50 (test, full-frame).
- Finalist rule (VALID only, scripts/select_finalists.py): per backbone rank baseline + arms by valid full-frame
  AUC (n=233); within 0.001 = tie, broken by overall valid AUC. Winner and baseline re-run with seeds 43, 44.
- Then: Youden threshold vs 0.5, ensemble (mean probability) of the finalists, all views reported on test.
- Compute: <= 176 logical CPUs (88 physical cores + HT siblings), queue_runner slots.

## Phase 2 result, seed 42 (2026-11-07, 17 runs finished 22:19)
- No arm differs significantly from its own baseline on test (paired DeLong, all p > 0.1; dAUC -0.009..+0.005,
  full-frame -0.036..+0.024). Direction: frame-norm and CLAHE slightly up (ResNet18, ViT-S), Ben Graham down for all
  backbones, 384 px down / no gain at 2-8x CPU time. Hard cases unchanged (each fixed by <= 1 of 20 runs).
- Selected on VALID: ResNet18 + 384 px, ViT-S/16 + strong aug + LS, YOLO26m-cls baseline (all YOLO arms lower).
  Valid vs test arm effects: Spearman 0.62 (p 0.008, 17 arms) - agreement driven by the harmful arms.
- Seeds 43/44 (10 jobs, scripts/jobs_phase2_seeds.tsv) launched via scripts/launch_when_idle.sh (waits for cores
  0-87 to be < 30% busy, max 4 h) because other users' unpinned jobs were saturating the server.
- Seeds result (2026-11-08 03:17): seed SD of test AUC 0.002-0.006 (range up to 0.011; full-frame up to 0.035) =
  as large as any arm effect (ResNet18 baseline 0.987-0.996). Selected arm - baseline per seed: ResNet18+384
  -0.001/+0.005/-0.002, ViT-S+strongls +0.002/+0.005/-0.002 (3-seed ens. +0.005, p 0.18). YOLO26m seeds 43/44
  stopped at epoch 11 keeping epoch-1 weights (Ultralytics top-1 early stopping). Ensembles: finalists 0.992 vs
  DenseNet121 0.990 (p 0.25), vs baselines ensemble +0.002 (p 0.19); at 0.5 both make exactly the 5 hard-case
  errors (acc 97.8%). Youden threshold no better than 0.5. Phase 2 compute 53.9 CPU-job-hours.
- Report: report/ (22 pages, compiles with tectonic), report_overleaf.zip for upload.
- After seeds: 09_phase2_ensembles.py (3-seed and cross-backbone mean-probability ensembles; baselines ensemble as
  control) -> evaluate.py on results/registry_phase2_final.tsv (per-row ref_run) -> 10_phase2_summary.py ->
  make_report_assets.py.

## Evaluation (test set, DR positive)
- AUC with DeLong 95% CI; accuracy, sensitivity, specificity, precision, F1, MCC, kappa at 0.5 and at the
  valid-Youden threshold, stratified-bootstrap 95% CI (2,000 reps); Brier score.
- Paired tests vs reference (best Kaggle-style model): DeLong (AUC), exact McNemar (accuracy).
- **Shortcut-controlled views:** (a) metrics on the full-frame 224x224 test subset (n=107, 27 DR);
  (b) incremental value over the geometry-only model: combined logistic model (geometry score + model score)
  fitted on valid, applied to test; delta AUC.
- Sensitivity by DR grade 1-4.
- Sensitivity analysis excluding the 2 test images that duplicate training images.
- Literature reference points (not comparable splits): Islam et al. 2022 Xception+SCL 98.36% acc / 98.50 AUC;
  Ahmed 2025 preprint ResNet34 98.9% / 99.4.

## Estimated compute (measured throughput, ~20 epochs average with early stopping)
- Phase 1: ~15 job-hours (+5.4 h with ViT-B and Swin-S) -> ~4-6 h wall on 4 slots.
- Phase 2: ~16 job-hours -> ~4-5 h wall.

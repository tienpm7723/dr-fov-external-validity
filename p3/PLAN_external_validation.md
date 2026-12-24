# Analysis plan: confirmation on five unused external datasets (Round 4)

Written and pushed to the public repository on 2026-12-22, **before any image or label of the five datasets was
downloaded** and before any Round 4 model was trained. The commit timestamp is the record.
What was known at this point: public metadata only (file names and sizes, licences, published grade counts), and
all results of Rounds 1-3 on APTOS, Messidor-2 and IDRiD.

## Why
Rounds 1-3 found that cropping to the retinal field of view plus a second training source (DDR) raised Messidor-2 AUC
by 0.094 but did not change IDRiD AUC. Those two test sets were consulted in three rounds. This study tests the same,
now frozen, recipe on data that played no part in choosing it.

## Datasets (official sources only)
| Name | Source | Images | Referable label (grade >= 2) |
|---|---|---|---|
| EyePACS | Kaggle competition `diabetic-retinopathy-detection`, training part (public labels) | 35,126 | level >= 2 |
| DeepDRiD | GitHub `deepdrdoc/DeepDRiD`, regular fundus images, all three parts | 2,000 | grade of the photographed eye >= 2 |
| SUSTech-SYSU | figshare 12570770 | 1,219 | International Clinical DR scale >= 2 |
| Paraguay | Zenodo 4891308 | 1,437 | categories 3-7 (moderate NPDR or worse) |
| FDR26 (Morocco) | Zenodo 23101200 | 3,000 | stage >= 2 |

Not used: FGADR (needs a signed request; only an unofficial re-upload is openly available), mBRSET/BRSET (credentialed
access), ultra-widefield images of DeepDRiD.
Exclusions, fixed now: unreadable files; labels outside the scale (ungradable); near-duplicates by the rule of Rounds 1-3
(correlation > 0.90, one image kept, groups with conflicting labels dropped); any image matching an APTOS or DDR image by
the same rule. No exclusion for image quality. A dataset is dropped only if labels cannot be linked to images or either
class has fewer than 30 images; this would be reported.

## Models
The Round 3 weights of these configurations were not stored, so the recipes are retrained unchanged on new seeds 31-40:
2 x 2 factorial, {whole frame, crop} x {APTOS, APTOS + DDR}, for EfficientNet-B0, ResNet-50 and Swin-T at 224 px
(120 runs). "Crop" is the variant without any mask. Hyperparameters as in Round 3. From this round augmentation is seeded,
so runs that share a seed are reproducible and paired. The external datasets are scored once, after all 120 runs finish.
Two checkpoints per run: `best` (the Round 1-3 rule: validation within-camera AUC, patience 6) and `last` (epoch 25).

## Primary analysis (one test)
Contrast: crop + DDR minus baseline, `best` checkpoint. Endpoint: AUC for referable DR, averaged over the five datasets
with equal weight. Estimate: mean of the 30 paired differences (3 architectures x 10 seeds).
Uncertainty: se = sqrt(se_run^2 + se_image^2); se_run from the paired differences within architecture; se_image from 1000
bootstrap resamples of images (patients for EyePACS and DeepDRiD) within each dataset, common to all runs.
**The finding is confirmed if the lower limit of the 95% CI is above 0.**

## Secondary analyses
1. The same contrast per dataset, Holm-adjusted over the five.
2. Random-effects meta-analysis over the five datasets (Hartung-Knapp interval), which asks about new datasets.
3. Components: crop alone, DDR alone, and their interaction.
4. Mechanism. Prediction: cropping helps more where the retina fills less of the frame width.
   (a) Within EyePACS, images are split into thirds of retina width fraction; test: crop effect (mean of its two factorial
   contrasts) in the lowest third minus the highest third > 0. (b) Crop effect against median width fraction across
   datasets, including Messidor-2 and IDRiD, shown descriptively.
5. Checkpoint sensitivity: the primary analysis repeated with `last`.
6. Clinical use: sensitivity at 90% specificity within each dataset, and sensitivity and specificity at the threshold
   that gives 90% specificity on the APTOS validation set.
7. Sensitivity: primary analysis without duplicate removal.

## Further runs (Stage B, after the primary runs)
* 512 px crop + DDR for all three architectures, seeds 31-35 (15 runs), contrast with the 224 px runs of the same seeds on
  all external datasets. Previously done with EfficientNet-B0 only.
* Swin-T baseline grid, learning rate {3e-5, 1e-4, 3e-4} x weight decay {0.01, 0.05}, seeds 1-3, scored on the APTOS
  validation set only. If a setting beats the default by more than one standard error, the baseline and crop + DDR are
  rerun with it (5 seeds) as a sensitivity analysis.

## Reporting
All results are reported whatever their direction. If the primary analysis is not confirmed, the headline claim of the
manuscript will be restricted to Messidor-2 and the null result stated in the abstract. Deviations from this plan are
listed as such.

## Log of notes and deviations (no external score had been computed when these were written, unless stated)
* 2026-12-22. SUSTech-SYSU prepared: 1,219 listed, 1,144 kept (40 duplicates, 35 in label-conflict groups, none matching
  training images). The 35 images form one chained group of different eyes, mostly low-contrast, that match on the shared
  frame outline; they are not true duplicates. The pre-specified rule is kept for the primary analysis; the
  pre-specified analysis without duplicate removal shows the effect of this choice.
* 2026-12-22. SUSTech-SYSU grade 5 (laser scars, 68 images) uses the authors' own regrading on the same scale.
* 2026-12-22. The retina fills 99% of the frame width in SUSTech-SYSU, so the stated mechanism predicts little or no benefit
  from cropping there.
* 2026-12-22. EyePACS could not be downloaded yet: the Kaggle competition rules must be accepted by the account holder.
* 2026-12-22. DeepDRiD prepared: 2,000 listed, 11 without a grade 0-4, 1,832 kept by the pre-specified rule (23 duplicates,
  121 in label-conflict groups, 88 "matching" a training image; categories overlap). Checked on the central retina, none of
  the 88 is a true match (highest correlation 0.65), and the large groups (101 and 18 images) are different eyes with similar
  illumination. The rule therefore removes valid, mostly low-quality images.
* 2026-12-22. **Added sensitivity analysis** (`p3_04b_strict_dups.py`, written before any external score): a match must also
  exceed 0.90 on the central retina. Under it 1,181 SUSTech-SYSU and 1,959 DeepDRiD images are kept, groups have at most
  3 images, and no image matches the training data. The primary analysis keeps the pre-specified rule; if the two rules lead
  to different conclusions, this will be stated with the primary result.
* 2026-12-22. 20 DeepDRiD images have a white background, so the crop leaves them unchanged. They are kept; the recipe is frozen.
* 2026-12-22. EyePACS: competition rules accepted by the account holder; official training archive downloaded from Kaggle.
* 2026-12-22. FDR26 image names contain a patient code (3,000 images, 1,918 patients; sex, age and diabetes type agree within
  every code). Its bootstrap therefore resamples patients, not images (the plan named only EyePACS and DeepDRiD).
* 2026-12-22. Paraguay prepared: 1,437 listed, 1,236 kept by the pre-specified rule (118 duplicates, 75 in label-conflict
  groups, 74 "matching" training images; categories overlap), 1,327 by the strict rule. The largest pre-specified group (69
  images) is different eyes; no strict match with the training images. The retina fills 100% of the frame width, so the stated
  mechanism predicts little or no benefit from cropping.
* 2026-12-22. FDR26 prepared: 3,000 listed, 1 unreadable file, 2,298 kept by the pre-specified rule (125 duplicates, 568 in
  label-conflict groups, 321 "matching" training images; categories overlap), 2,794 by the strict rule. The largest
  pre-specified group (479 images) is different eyes; no strict match with the training images. The rule keeps 73% of the
  2576-pixel-wide images (retina width 0.74), 86% of the 1960-pixel-wide (0.97) and 66% of the 3600-pixel-wide (0.96), so it
  changes the camera mix. The mechanism predicts a cropping benefit mainly in the 2576-pixel-wide images.
* 2026-12-22. The strict rule was checked by eye on 24 of its groups (8 Paraguay, 8 FDR26, 8 FDR26 3600-pixel-wide): in each,
  the two images shown were the same photograph. In FDR26 about half of the strict groups join different patient codes, and 80
  images are in groups with conflicting referable labels, so its patient codes and grades contain some errors.
* 2026-12-23. EyePACS prepared: 35,126 images of 17,563 patients, 31,721 kept by the pre-specified rule (73 duplicates, 3,303
  in label-conflict groups, 1,002 "matching" training images; categories overlap), 34,979 by the strict rule. The largest
  pre-specified group (3,189 images) is different eyes. No strict match with the training images. The retina fills a median
  81% of the frame width (5th to 95th percentile 62% to 90%).
* 2026-12-23. By eye, the strict rule still makes false matches in EyePACS among images with a bright rim (its largest group
  has 95 images of different eyes). It removes 147 of 35,126 images (0.4%), so it is left unchanged.
* 2026-12-23. The duplicate search was rewritten to be faster (sparse connected components). On the four datasets prepared
  earlier it gives exactly the same groups for both rules.
* 2026-12-23. The EyePACS split table (image names and labels) is not published, because of the Kaggle competition rules; it
  can be rebuilt with `p3_04_ext_prepare.py eyepacs` and `p3_04b_strict_dups.py eyepacs`.
* 2026-12-23. **Added exploratory analysis**, before any external score: FDR26 mixes a camera with a narrow retina (width 0.74)
  and cameras with a wide one (0.96-0.97). The crop effect in its narrow images (width <= 0.85) minus that in its wide images
  will be reported next to the EyePACS thirds. Prediction: above 0.
* 2026-12-23. The analysis script was tested on simulated scores with the real image tables. The AUC routine was made faster
  and exact (largest change in any result 0.000005), and width strata are limited to EyePACS and FDR26.
* 2026-12-24. Scoring started at 16:02 after all 120 runs finished. It was slow on the busy server, so the scoring program was
  replaced during scoring by a faster one (`p3_08_score_fast.py`: one thread per worker, batches of 8; same models, images and
  preprocessing). On IDRiD it reproduces the stored scores (largest difference 0.00004). No external score or label had been
  looked at when this was written, and files already completed are kept.

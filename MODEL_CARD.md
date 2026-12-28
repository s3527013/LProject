# Lumbar MRI Multi-Task Research Model Card

## Summary

This repository contains research software for multi-view lumbar MRI analysis. A PyTorch/MONAI model processes five 2D images from one study and jointly predicts anatomical segmentation masks, spatial centroids, and report-derived pathology labels at L3-L4, L4-L5, and L5-S1.

**Status:** Research prototype. This model card describes the code and experiments in this repository; it is not evidence of clinical validation, regulatory clearance, or readiness for patient care.

## Intended use

### Appropriate use

* Reproducing the repository's MRI preparation, model training, architecture-ablation, and inference experiments.
* Research into multi-view segmentation, centroid localization, and report-derived multi-label classification.
* Generating outputs for review by qualified researchers and radiologists under an approved research protocol.

### Not appropriate

* Diagnosing, ruling out, or treating a patient's condition.
* Replacing radiologist interpretation or using predictions as the sole basis for triage or care.
* Making claims about performance on scanners, protocols, sites, or populations not represented in the evaluation cohort.
* Treating local LLM-generated text as verified clinical advice.

## System components

| Component | Role |
| :--- | :--- |
| `lumbar_nlp` with local MedGemma-4B-IT | Extracts nine binary labels from radiologist reports: three pathologies at each of three levels. |
| `lumbar_mtl` | Loads five MRI views, trains/evaluates the multi-task vision models, and provides checkpoint-based inference. |
| `lumbar_mtl.models` | Provides Residual UNet, Attention U-Net, Hybrid, and Reverse Hybrid backends. |
| `local_llm` | Uses a separately configured local GGUF model to summarize structured outputs and engineering metrics. |

In the standalone inference notebook, the reporting model is loaded separately from the MedGemma extraction model. The vision model's predictions are the source for screening findings; clinician notes are saved for comparison rather than supplied as a vision-model input.

## Inputs and outputs

### Inputs

One patient study requires five grayscale 2D MRI images:

1. T1 sagittal
2. T2 sagittal
3. T2 axial at L3-L4
4. T2 axial at L4-L5
5. T2 axial at L5-S1

Training additionally uses optional segmentation masks and nine binary pathology labels. Image and mask paths are resolved through the prepared cohort manifest. Axial segmentation masks use pixel values `50`, `100`, `150`, and `200` for the four anatomical classes.

### Outputs

* Sagittal masks for `LDB`, `Normal IVD`, and `SS`.
* Four axial anatomical masks and normalized `(y, x)` centroid coordinates at each level.
* A probability, validation-derived threshold, and `POSITIVE` / `NEGATIVE` decision for each of the nine level/pathology combinations.
* Optional JSON findings, image overlays, and a local LLM-generated text summary.

The decision threshold is selected to maximize F1 on validation data. The probability is not guaranteed to be calibrated. Confidence labels are heuristic bands on distance from the threshold, not uncertainty estimates.

## Data and label provenance

The project combines prepared lumbar MRI images and segmentation archives with pathology labels extracted from the source radiologist reports. The documented workflow currently uses 515 patient studies and a patient-disjoint 80/10/10 train/validation/test split (412/51/52 with the current cohort and seed).

The text-extraction prompt maps findings that are not mentioned, uncertain, or ruled out to `ABSENT`. Consequently, an unmentioned finding can be encoded as a negative label. This may introduce label noise and bias tied to report-writing style. Extraction errors and a sample of positive and negative labels should be reviewed against the original reports.

Segmentation annotations are incomplete. Missing annotation channels are masked out of the corresponding training loss rather than treated as confirmed background. Axial channels with no foreground pixels are marked unavailable by the loader. Reported segmentation Dice therefore reflects annotated, non-empty masks and should not be read as performance on all images.

The notebooks report a single cohort and do not establish external-site, scanner, protocol, demographic, or prospective clinical validity. Subgroup coverage and fairness have not been established in this repository.

## Model development and evaluation

The training notebook compares four backends under balanced and unbalanced training settings. Its overall candidate score for the four balanced backends is:

```text
0.35 × axial macro Dice
+ 0.15 × sagittal macro Dice
+ 0.25 × pathology macro AUROC
+ 0.25 × pathology macro F1
```

This weighting is a project-specific engineering choice; it is not a clinical utility function. It does not account for different harms of false positives and false negatives or include centroid error.

Nine level-specific F1 thresholds are tuned on validation predictions from a grid between `0.10` and `0.95`. When a level/pathology cell has no validation positives, calibration falls back to the pooled threshold for that pathology; if there are no positives for that pathology anywhere in validation, the fallback is `0.50`.

**Important evaluation caveat:** the notebook uses held-out test metrics to rank and select the overall balanced backend. The test cohort is separate from gradient training and threshold calibration, but is not untouched for model selection. Bootstrap confidence intervals resample patients within that same cohort and do not correct for this selection. The sample-efficiency experiments also reuse the same validation/test patients across training sizes. Treat these comparisons as exploratory; use a locked external cohort or nested model selection for a less biased final estimate.

No single performance number is provided here because results vary by checkpoint and experiment. Consult that checkpoint's stored `test_metrics`, its validation thresholds, the generated comparison tables, and the evaluation split definition. LLM-generated prose is not a substitute for these structured sources.

## Key limitations and risks

* **Report-derived labels:** absent mentions can become negative labels; extraction is not independent radiologist adjudication.
* **Small, source-specific cohort:** the current split is one cohort; external generalization is unknown.
* **Fixed 2D input:** each study is represented by five selected images, not a full 3D volume or all available sequences.
* **Incomplete masks:** segmentation metrics cover only the mask channels and cases eligible for scoring.
* **Threshold and ranking dependence:** F1 cutoffs depend on the validation cohort; the selected model ranking uses test results.
* **Heuristic confidence:** threshold margin is not calibrated uncertainty, and the sigmoid output is not proven to be a calibrated probability.
* **Generated narrative:** a local LLM may omit or misstate structured findings. Verify narrative statements against `findings.json` and source metrics.
* **Clinical consequence:** false positives and false negatives can cause harm if mistaken for medical conclusions. Require independent expert review.

## Use and review safeguards

Before interpreting a run:

1. Confirm patient IDs, MRI sequence/level mapping, and all five required image paths.
2. Confirm mask encodings and review mask-completeness audits.
3. Inspect `error` fields and manually audit extracted pathology labels against source notes.
4. Identify the exact checkpoint/backend and its saved per-level thresholds.
5. Review structured predictions, overlays, and relevant source images; do not rely on the narrative alone.

Before any clinical study, obtain appropriate governance approval, validate on a locked external cohort, have qualified radiologists review labels and outputs, predefine clinically relevant operating points, and assess calibration, sensitivity, specificity, subgroup performance, and workflow impact.

## References within this repository

* [End-to-end pipeline and evaluation guide](ARCHITECTURE_AND_PIPELINE.md)
* [Pipeline data-flow diagram](docs/pipeline-data-flow.svg)
* [Model development process diagram](docs/model-development-process.svg)
* [Root README and run instructions](README.md)

**Architecture Comparison Report**

**Selected Architecture & Executive Verdict**

The winning variant is **AttentionUnet (Both Views)**, with a composite score of 0.7052. This model achieves the strongest balance between anatomical segmentation Dice, landmark localization error, and multi-label pathology AUROC/F1.

**Segmentation & Landmark Localization Trade-Offs**

| Metric | AttentionUnet (Both Views) | Residual UNet (Both Views) | Hybrid (UNet Sag + Attn Ax) | Reverse Hybrid (Attn Sag + UNet Ax) |
| --- | --- | --- | --- | --- |
| Sagittal Dice | 0.7052 | 0.6982 | 0.6930 | 0.7047 |
| Axial Dice | 0.8101 | 0.6881 | 0.7525 | 0.6441 |
| AAP Dice | 0.5894 | 0.5161 | 0.6008 | 0.5121 |
| Coord. Dist. | 0.0156 | 0.0202 | 0.0182 | 0.0198 |
| Macro Auroc | 0.8247 | 0.7821 | 0.7836 | 0.7682 |
| Macro F1 | 0.4261 | 0.3965 | 0.3859 | 0.3424 |
| Herniation | 0.3427 | 0.2525 | 0.2880 | 0.1998 |
| LSS | 0.2940 | 0.3140 | 0.2306
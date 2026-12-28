# `lumbar_mtl.models`

Modular multi-view, multi-task learning (MTL) model architectures for lumbar spine MRI analysis built on [MONAI](https://monai.io).

Each model processes paired **sagittal (`[T1, T2]`)** and **multi-level axial (`T2`)** MRI slices to jointly perform:
1. **Sagittal Region Segmentation** (`LDB`, `Normal IVD`, `SS`) across T1 and T2 sequences.
2. **Axial Anatomical Segmentation** (`IVD`, `Posterior Element`, `Thecal Sac`, `AAP`) across spinal levels (`L3-L4`, `L4-L5`, `L5-S1`).
3. **Differentiable Spatial Centroid Localization** via 2D spatial soft-argmax (`(y, x)` coordinates in `[0, 1]`).
4. **Cross-View Pathology Classification** (`herniation`, `lss`, `bulge`) per spinal level.

For the full data-to-model workflow, see the [model development process diagram](../../docs/model-development-process.svg) and [end-to-end pipeline guide](../../ARCHITECTURE_AND_PIPELINE.md).

---

## Package Structure

```text
lumbar_mtl/models/
├── __init__.py       # Package exports, MODEL_REGISTRY, and build_model() factories
├── base.py           # BaseLumbarMTLModel (ABC), HookedUNetBranch, and SoftArgmax2D
├── unet.py           # ResidualUNetMTL ("unet" backend)
├── attention.py      # AttentionUNetMTL ("attention" backend)
├── hybrid.py         # HybridUNetMTL ("hybrid" backend)
└── README.md         # Architecture and extension documentation
```

---

## Available Model Backends

| Registry Key | Class | Sagittal Branch (`[T1, T2]`) | Axial Branch (`T2`) | Design Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `"unet"` | `ResidualUNetMTL` | MONAI 2D Residual `UNet` | MONAI 2D Residual `UNet` | Preserves subtle intensity gradients across both views via residual blocks. |
| `"attention"` | `AttentionUNetMTL` | MONAI 2D `AttentionUnet` | MONAI 2D `AttentionUnet` | Uses gated decoder skip connections on both views to sharpen mask boundaries. |
| `"hybrid"` | `HybridUNetMTL` | MONAI 2D Residual `UNet` | MONAI 2D `AttentionUnet` | Balances sagittal intensity preservation with sharp axial anatomical gating. |
| `"reverse_hybrid"` | `ReverseHybridUNetMTL` | MONAI 2D `AttentionUnet` | MONAI 2D Residual `UNet` | Reverses the hybrid branches to isolate the effect of attention by view. |

---

## Quick Start

### 1. Direct Instantiation
```python
from lumbar_mtl.models import AttentionUNetMTL, HybridUNetMTL, ResidualUNetMTL

unet_model = ResidualUNetMTL(channels=(32, 64, 128, 256))
attn_model = AttentionUNetMTL(channels=(32, 64, 128, 256))
hybrid_model = HybridUNetMTL(channels=(32, 64, 128, 256))

print(hybrid_model.get_model_info())
```

### 2. Factory Instantiation via Registry
```python
from lumbar_mtl.models import MODEL_REGISTRY, build_model

print("Available backends:", list(MODEL_REGISTRY.keys()))
model = build_model("attention", channels=(32, 64, 128, 256), dropout=0.25)
```

### 3. Training & Cross-Backend Task Comparison
Training logic is decoupled from model definitions in `lumbar_mtl.train`:

```python
import pandas as pd
from lumbar_mtl.config import TrainConfig
from lumbar_mtl.models import AttentionUNetMTL, HybridUNetMTL, ResidualUNetMTL
from lumbar_mtl.train import summarize_task_winners, train

models = [
    ResidualUNetMTL(),
    AttentionUNetMTL(),
    HybridUNetMTL(),
]

results = []
for model in models:
    cfg = TrainConfig(
        ckpt_path=f"checkpoints/{model.BACKEND_NAME}_best.pt",
        exp_name=model.BACKEND_NAME,
    )
    exp_result = train(model, cfg)
    results.append(exp_result)

# Compare held-out test metrics across all tasks
df = pd.DataFrame([r.to_task_row() for r in results]).set_index("backend")
print(df)

# Identify the best backend per task
winners = summarize_task_winners(results)
for task, summary in winners.items():
    print(f"{task}: {summary['best_backend']} ({summary['best_value']:.4f})")
```

---

## Model Input / Output Contract

All subclasses of `BaseLumbarMTLModel` accept and return standardized dictionary tensors:

### Input `batch` Dictionary
* `sag_t1_img`: `torch.Tensor` of shape `(B, 1, H_sag, W_sag)`
* `sag_t2_img`: `torch.Tensor` of shape `(B, 1, H_sag, W_sag)`
* `ax_imgs`: `torch.Tensor` of shape `(B, num_levels, 1, H_ax, W_ax)`

### Output Dictionary
* `sag_t1_logits`: `(B, num_sag_classes, H_sag, W_sag)`
* `sag_t2_logits`: `(B, num_sag_classes, H_sag, W_sag)`
* `sag_region_coords`: `(B, num_sag_classes, 2)` — normalized `(y, x)` centroids
* `ax_logits`: `(B, num_levels, num_ax_classes, H_ax, W_ax)`
* `ax_coords`: `(B, num_levels, num_ax_classes, 2)` — normalized `(y, x)` centroids
* `pathology_logits`: `(B, num_levels, num_targets)` — logits for `[herniation, lss, bulge]`

---

## Adding a New Model Backend

1. **Create a new module** in `lumbar_mtl/models/` (e.g., `segresnet.py`).
2. **Subclass `BaseLumbarMTLModel`** and implement:
   * `BACKEND_NAME`: Unique string identifier (e.g., `"segresnet"`).
   * `architecture_description`: Human-readable summary property.
   * `_build_sag_branch()`: Returns an `nn.Module` mapping `(B, 2, H, W) -> (seg_logits, bottleneck_feat)`.
   * `_build_ax_branch()`: Returns an `nn.Module` mapping `(B*L, 1, H, W) -> (seg_logits, bottleneck_feat)`.
   *(Tip: Wrap any MONAI encoder-decoder with `HookedUNetBranch(net, bottleneck_channels=self.channels[-1])` to automatically extract bottleneck features.)*
3. **Register the class** in `lumbar_mtl/models/__init__.py` inside `MODEL_REGISTRY` and `__all__`.

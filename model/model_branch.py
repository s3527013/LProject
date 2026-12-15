import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Standard 2x (Conv2d -> BatchNorm -> GELU) block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet2DBranch(nn.Module):
    """2D U-Net returning both pixel-wise segmentation logits and bottleneck features."""

    def __init__(self, in_ch: int, out_ch: int, base_ch: int = 32) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        # Encoder
        self.enc1 = DoubleConv(in_ch, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.bottleneck = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(2)

        # Decoder
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c4, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c3, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c2, c1)

        self.seg_head = nn.Conv2d(c1, out_ch, kernel_size=1)
        self.bottleneck_dim = c4

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        seg_logits = self.seg_head(d1)
        return seg_logits, b


class SoftArgmax2D(nn.Module):
    """Differentiable 2D spatial centroid extractor returning normalized (y, x) in [0, 1]."""

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        # logits: (B, C, H, W) -> coords: (B, C, 2) as (y, x)
        b, c, h, w = logits.shape
        probs = F.softmax(logits.view(b, c, -1), dim=-1).view(b, c, h, w)

        ys = torch.linspace(0.0, 1.0, h, device=logits.device, dtype=logits.dtype)
        xs = torch.linspace(0.0, 1.0, w, device=logits.device, dtype=logits.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        exp_y = (probs * grid_y).sum(dim=(-2, -1))
        exp_x = (probs * grid_x).sum(dim=(-2, -1))
        return torch.stack([exp_y, exp_x], dim=-1)


class LumbarSpineMTLModel(nn.Module):
    """Multi-View, Multi-Task Model for Lumbar Spine Segmentation, Localization & Pathology."""

    def __init__(self, base_ch: int = 32, num_levels: int = 3, num_targets: int = 3) -> None:
        super().__init__()
        self.num_levels = num_levels

        # 1. Sagittal U-Net: takes [T1, T2] (2 ch), outputs 8 mask channels (4 T1 + 4 T2)
        self.sag_unet = UNet2DBranch(in_ch=2, out_ch=8, base_ch=base_ch)

        # 2. Axial U-Net: shared across L3-L4, L4-L5, L5-S1; outputs 1 region mask per slice
        self.ax_unet = UNet2DBranch(in_ch=1, out_ch=1, base_ch=base_ch)

        # 3. Spatial Localization Head (predicts normalized [y, x] pathology/disc position)
        self.soft_argmax = SoftArgmax2D()
        # Also predicts sagittal disc/pathology centroids for the 4 T2 region channels
        self.sag_locator = SoftArgmax2D()

        # 4. Cross-View Pathology Classifier (per spinal level)
        feat_dim = self.sag_unet.bottleneck_dim  # e.g., 256 when base_ch=32
        self.level_embed = nn.Embedding(num_levels, 32)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim * 2 + 32 + 2, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_targets),  # [herniation, lss, bulge]
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # --- A. Sagittal Branch ---
        # Concatenate T1 and T2 along channel dim -> (B, 2, H_sag, W_sag)
        sag_in = torch.cat([batch["sag_t1_img"], batch["sag_t2_img"]], dim=1)
        sag_logits, sag_bottleneck = self.sag_unet(sag_in)

        sag_t1_logits = sag_logits[:, :4]  # (B, 4, H_sag, W_sag)
        sag_t2_logits = sag_logits[:, 4:]  # (B, 4, H_sag, W_sag)
        sag_global = F.adaptive_avg_pool2d(sag_bottleneck, 1).flatten(1)  # (B, D)

        # Normalized (y, x) centroids of the 4 sagittal regions on T2: (B, 4, 2)
        sag_region_coords = self.sag_locator(sag_t2_logits)

        # --- B. Axial Branch (All 3 Levels in Parallel) ---
        ax_imgs = batch["ax_imgs"]  # (B, 3, 1, H_ax, W_ax)
        b, l, c, h, w = ax_imgs.shape
        ax_flat = ax_imgs.view(b * l, c, h, w)

        ax_logits_flat, ax_bottleneck = self.ax_unet(ax_flat)
        ax_logits = ax_logits_flat.view(b, l, 1, h, w)  # (B, 3, 1, H_ax, W_ax)

        # Normalized (y, x) position of the target region on each axial slice: (B, 3, 2)
        ax_coords = self.soft_argmax(ax_logits_flat).view(b, l, 2)

        # Mask-guided pooling: weight axial bottleneck features by predicted region probability
        attn_weights = F.interpolate(
            torch.sigmoid(ax_logits_flat),
            size=ax_bottleneck.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        ax_pooled = (ax_bottleneck * (1.0 + attn_weights)).mean(dim=(-2, -1)).view(b, l, -1)

        # --- C. Per-Level Pathology Prediction ---
        level_ids = torch.arange(l, device=ax_imgs.device).unsqueeze(0).expand(b, l)
        lvl_emb = self.level_embed(level_ids)                  # (B, 3, 32)
        sag_ctx = sag_global.unsqueeze(1).expand(b, l, -1)     # (B, 3, D)

        fused = torch.cat([ax_pooled, sag_ctx, lvl_emb, ax_coords], dim=-1)
        pathology_logits = self.classifier(fused)              # (B, 3, 3)

        return {
            "sag_t1_logits": sag_t1_logits,         # (B, 4, H_sag, W_sag)
            "sag_t2_logits": sag_t2_logits,         # (B, 4, H_sag, W_sag)
            "sag_region_coords": sag_region_coords, # (B, 4, 2) -> (y, x) per sagittal class
            "ax_logits": ax_logits,                 # (B, 3, 1, H_ax, W_ax)
            "ax_coords": ax_coords,                 # (B, 3, 2) -> (y, x) per axial level
            "pathology_logits": pathology_logits,   # (B, 3, 3) -> [herniation, lss, bulge]
        }

from typing import Dict, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=(1, 1), padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1))
    return torch.minimum(p1, p2)


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))


def soft_open(img: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img: torch.Tensor, num_iter: int = 4) -> torch.Tensor:
    skel = F.relu(img - soft_open(img))
    for _ in range(num_iter):
        img = soft_erode(img)
        delta = F.relu(img - soft_open(img))
        skel = skel + F.relu(delta - skel * delta)
    return skel


class OrientationConsistencyLoss(nn.Module):
    """Cosine alignment of Sobel spatial gradients along ground-truth road edges."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 8.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3) / 8.0
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        px = F.conv2d(probs, self.kx, padding=1)
        py = F.conv2d(probs, self.ky, padding=1)
        tx = F.conv2d(targets, self.kx, padding=1)
        ty = F.conv2d(targets, self.ky, padding=1)

        mag_p = torch.sqrt(px * px + py * py + 1e-6)
        mag_t = torch.sqrt(tx * tx + ty * ty + 1e-6)

        edge_mask = (mag_t > 0.05).float()
        cos_sim = (px * tx + py * ty) / (mag_p * mag_t + 1e-6)
        return ((1.0 - cos_sim) * edge_mask).sum() / (edge_mask.sum() + 1.0)


class HybridTopoRoadLoss(nn.Module):
    """
    Training objective supporting two modes:
      - 'bce_dice': standard BCE + soft Dice (used for baselines and controlled ablations)
      - 'hybrid_topo': corridor-weighted BCE + Dice/Tversky + centerline recall
                       + boundary orientation alignment + auxiliary skeleton & orthogonality terms
    """

    def __init__(
        self,
        mode: str = "hybrid_topo",
        w_corridor: float = 1.0,
        w_ori: float = 0.08,
        w_aux_skel: float = 0.08,
        w_orth: float = 0.03,
        w_skel_recall: float = 0.12,
        w_cldice: float = 0.0,
        tversky_alpha: float = 0.45,
        tversky_beta: float = 0.55,
        skel_iter: int = 4,
    ):
        super().__init__()
        self.mode = mode
        self.w_corridor = w_corridor
        self.w_ori = w_ori
        self.w_aux_skel = w_aux_skel
        self.w_orth = w_orth
        self.w_skel_recall = w_skel_recall
        self.w_cldice = w_cldice
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.skel_iter = skel_iter

        self.bce_none = nn.BCEWithLogitsLoss(reduction="none")
        self.bce_mean = nn.BCEWithLogitsLoss()
        self.ori = OrientationConsistencyLoss()

    @staticmethod
    def soft_dice_loss(probs: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
        p = probs.flatten(1)
        t = targets.flatten(1)
        inter = (p * t).sum(dim=1)
        dice = (2.0 * inter + smooth) / (p.sum(dim=1) + t.sum(dim=1) + smooth)
        return (1.0 - dice).mean()

    @staticmethod
    def tversky_loss(
        probs: torch.Tensor,
        targets: torch.Tensor,
        alpha: float = 0.45,
        beta: float = 0.55,
        smooth: float = 1.0,
    ) -> torch.Tensor:
        p = probs.flatten(1)
        t = targets.flatten(1)
        tp = (p * t).sum(dim=1)
        fp = (p * (1.0 - t)).sum(dim=1)
        fn = ((1.0 - p) * t).sum(dim=1)
        tv = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
        return (1.0 - tv).mean()

    def forward(
        self, outputs: Union[torch.Tensor, Dict[str, torch.Tensor]], targets: torch.Tensor
    ) -> torch.Tensor:
        if isinstance(outputs, dict):
            logits = outputs["logits"]
            skel_logits = outputs.get("skel_logits", None)
            orth_loss = outputs.get("orth_loss", None)
        else:
            logits = outputs
            skel_logits = None
            orth_loss = None

        logits_f = logits.float()
        targets_f = targets.float()
        probs = torch.sigmoid(logits_f)

        if self.mode == "bce_dice":
            loss = self.bce_mean(logits_f, targets_f) + self.soft_dice_loss(probs, targets_f)
            if orth_loss is not None and self.w_orth > 0:
                loss = loss + self.w_orth * orth_loss.float()
            return loss

        with torch.no_grad():
            gt_skel = soft_skeletonize(targets_f, num_iter=self.skel_iter).clamp(0.0, 1.0)
            gt_corridor = soft_dilate(gt_skel)
            pix_weight = 1.0 + self.w_corridor * gt_corridor

        wbce = (self.bce_none(logits_f, targets_f) * pix_weight).mean()
        region = 0.5 * self.soft_dice_loss(probs, targets_f) + 0.5 * self.tversky_loss(
            probs, targets_f, alpha=self.tversky_alpha, beta=self.tversky_beta
        )
        skel_recall = 1.0 - ((probs * gt_skel).sum(dim=(1, 2, 3)) + 1.0) / (
            gt_skel.sum(dim=(1, 2, 3)) + 1.0
        )

        total = (
            wbce
            + region
            + self.w_skel_recall * skel_recall.mean()
            + self.w_ori * self.ori(probs, targets_f)
        )

        if self.w_cldice > 0:
            skel_p = soft_skeletonize(probs, num_iter=self.skel_iter).clamp(0.0, 1.0)
            with torch.no_grad():
                dil_g = soft_dilate(targets_f)
            dil_p = soft_dilate(probs)
            tprec = ((skel_p * dil_g).sum(dim=(1, 2, 3)) + 1.0) / (skel_p.sum(dim=(1, 2, 3)) + 1.0)
            tsens = ((gt_skel * dil_p).sum(dim=(1, 2, 3)) + 1.0) / (gt_skel.sum(dim=(1, 2, 3)) + 1.0)
            cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-6)
            total = total + self.w_cldice * (1.0 - cl_dice).mean()

        if skel_logits is not None and self.w_aux_skel > 0:
            skel_f = skel_logits.float()
            loss_skel = self.bce_mean(skel_f, gt_skel) + self.soft_dice_loss(
                torch.sigmoid(skel_f), gt_skel
            )
            total = total + self.w_aux_skel * loss_skel

        if orth_loss is not None and self.w_orth > 0:
            total = total + self.w_orth * orth_loss.float()

        return total

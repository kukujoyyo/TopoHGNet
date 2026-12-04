import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .losses import HybridTopoRoadLoss
from .metrics import PixelMetricAccumulator, evaluate_topology_batch


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def _gaussian_window(win_size: int, device: torch.device) -> torch.Tensor:
    coords = torch.linspace(-1.0, 1.0, steps=win_size, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    sigma = 0.55
    w = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma)).clamp_min(0.05)
    return w.unsqueeze(0).unsqueeze(0)


def _grid_positions(length: int, win_size: int, overlap_ratio: float = 0.28) -> List[int]:
    if length <= win_size:
        return [0]
    stride = win_size * (1.0 - overlap_ratio)
    n_steps = int(np.ceil((length - win_size) / max(stride, 1.0))) + 1
    positions = np.linspace(0, length - win_size, num=max(2, n_steps))
    return sorted({int(round(p)) for p in positions})


@torch.no_grad()
def sliding_window_predict(
    model: nn.Module,
    image: torch.Tensor,
    win_size: int = 512,
    use_amp: bool = True,
    max_batch: int = 16,
    overlap_ratio: float = 0.28,
) -> torch.Tensor:
    """Gaussian-weighted sliding-window probability prediction for full-resolution tiles."""
    _, _, h, w = image.shape
    device = image.device
    amp_enabled = use_amp and device.type == "cuda"

    if h <= win_size and w <= win_size:
        pad_h = win_size - h
        pad_w = win_size - w
        inp = (
            torch.nn.functional.pad(image, (0, pad_w, 0, pad_h), mode="reflect")
            if (pad_h > 0 or pad_w > 0)
            else image
        )
        with torch.amp.autocast(device.type, enabled=amp_enabled):
            logits = model(inp)
            if isinstance(logits, dict):
                logits = logits["logits"]
        return torch.sigmoid(logits.float())[0, 0, :h, :w]

    ys = _grid_positions(h, win_size, overlap_ratio=overlap_ratio)
    xs = _grid_positions(w, win_size, overlap_ratio=overlap_ratio)
    coords = [(y, x) for y in ys for x in xs]
    patches = torch.cat([image[:, :, y : y + win_size, x : x + win_size] for (y, x) in coords], dim=0)

    weight_patch = _gaussian_window(win_size, device)
    prob_canvas = torch.zeros((1, 1, h, w), dtype=torch.float32, device=device)
    weight_canvas = torch.zeros((1, 1, h, w), dtype=torch.float32, device=device)

    for start in range(0, len(coords), max_batch):
        sub_patches = patches[start : start + max_batch]
        with torch.amp.autocast(device.type, enabled=amp_enabled):
            logits = model(sub_patches)
            if isinstance(logits, dict):
                logits = logits["logits"]
        sub_probs = torch.sigmoid(logits.float()) * weight_patch
        for k_idx, (y, x) in enumerate(coords[start : start + max_batch]):
            prob_canvas[:, :, y : y + win_size, x : x + win_size] += sub_probs[k_idx : k_idx + 1]
            weight_canvas[:, :, y : y + win_size, x : x + win_size] += weight_patch

    return (prob_canvas / weight_canvas.clamp_min(1e-6))[0, 0]


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    loader,
    device: torch.device,
    compute_topology: bool = True,
    threshold: float = 0.5,
    win_size: int = 512,
    max_topo_images: Optional[int] = None,
    per_domain_breakdown: bool = False,
) -> Dict:
    model.eval()
    pix_acc = PixelMetricAccumulator()
    domain_accs: Dict[str, PixelMetricAccumulator] = {}

    preds_for_topo: List[np.ndarray] = []
    gts_for_topo: List[np.ndarray] = []

    total_len = len(loader.dataset)
    if compute_topology and max_topo_images is not None and total_len > max_topo_images:
        rng = np.random.default_rng(42)
        topo_indices = set(rng.choice(total_len, size=max_topo_images, replace=False).tolist())
    else:
        topo_indices = None

    for idx, batch in enumerate(loader):
        img = batch["image"].to(device, non_blocking=True)
        gt = batch["mask"][0, 0].numpy().astype(np.uint8)
        dom = batch["domain"][0]

        prob = sliding_window_predict(model, img, win_size=win_size, use_amp=True)
        pred_bin = (prob.cpu().numpy() >= threshold).astype(np.uint8)

        pix_acc.update(pred_bin, gt)
        if per_domain_breakdown:
            domain_accs.setdefault(dom, PixelMetricAccumulator()).update(pred_bin, gt)

        if compute_topology and (topo_indices is None or idx in topo_indices):
            preds_for_topo.append(pred_bin)
            gts_for_topo.append(gt)

    results = pix_acc.compute()
    results["per_image_iou"] = pix_acc.per_image_iou
    results["per_image_f1"] = pix_acc.per_image_f1

    if compute_topology and len(preds_for_topo) > 0:
        results.update(evaluate_topology_batch(preds_for_topo, gts_for_topo, max_workers=8))

    if per_domain_breakdown and len(domain_accs) > 0:
        results["domains"] = {d: acc.compute() for d, acc in sorted(domain_accs.items())}

    return results


def train_and_evaluate(
    model: nn.Module,
    model_name: str,
    train_loader,
    val_loader,
    test_loader,
    out_dir: str,
    epochs: int = 32,
    lr: float = 1.2e-3,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 3,
    loss_mode: str = "bce_dice",
    use_aux_head: bool = False,
    val_interval: int = 5,
    seed: int = 42,
    max_topo_images: Optional[int] = None,
    per_domain_breakdown: bool = False,
    return_orth: bool = False,
    loss_kwargs: Optional[Dict] = None,
    device: Optional[torch.device] = None,
) -> Dict:
    seed_everything(seed)
    save_dir = Path(out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    summary_path = save_dir / "metrics_test.json"
    ckpt_path = save_dir / "best_model.pth"

    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    amp_enabled = device.type == "cuda"

    if summary_path.exists() and ckpt_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    criterion = HybridTopoRoadLoss(mode=loss_mode, **(loss_kwargs or {})).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if warmup_epochs > 0 and epochs > warmup_epochs:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=1e-5
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    best_val_iou = -1.0
    history = []
    t_start = time.time()

    print(
        f"Training {model_name} | loss={loss_mode} | epochs={epochs} | "
        f"batches={len(train_loader)} | out={save_dir}"
    )
    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled):
                if use_aux_head:
                    outputs = model(imgs, return_aux=True)
                elif return_orth and hasattr(model, "get_orthogonality_loss"):
                    outputs = {"logits": model(imgs), "orth_loss": model.get_orthogonality_loss()}
                else:
                    outputs = model(imgs)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())

        scheduler.step()
        avg_loss = running_loss / max(len(train_loader), 1)
        ep_sec = time.time() - ep_t0

        should_val = (epoch % val_interval == 0) or (epoch == epochs) or (epoch >= epochs - 2)
        if should_val:
            val_res = evaluate_dataset(model, val_loader, device, compute_topology=False)
            val_iou = val_res["road_iou"]
            val_f1 = val_res["f1"]
            is_best = val_iou > best_val_iou
            if is_best:
                best_val_iou = val_iou
                torch.save(model.state_dict(), ckpt_path)
            tag = " *" if is_best else ""
            print(
                f"Epoch {epoch:03d}/{epochs:03d}  loss={avg_loss:.4f}  "
                f"val_iou={val_iou:.2f}%  val_f1={val_f1:.2f}%  "
                f"lr={optimizer.param_groups[0]['lr']:.2e}  ({ep_sec:.1f}s){tag}"
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": avg_loss,
                    "val_road_iou": val_iou,
                    "val_f1": val_f1,
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )
        elif epoch == 1 or epoch % 2 == 0:
            print(f"Epoch {epoch:03d}/{epochs:03d}  loss={avg_loss:.4f}  ({ep_sec:.1f}s)")

    total_train_min = (time.time() - t_start) / 60.0
    with open(save_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    print(f"Evaluating best checkpoint on test split ({len(test_loader.dataset)} tiles)...")
    test_res = evaluate_dataset(
        model,
        test_loader,
        device,
        compute_topology=True,
        max_topo_images=max_topo_images,
        per_domain_breakdown=per_domain_breakdown,
    )

    per_img_data = {
        "per_image_iou": test_res.pop("per_image_iou", []),
        "per_image_f1": test_res.pop("per_image_f1", []),
        "per_image_apls": test_res.pop("per_image_apls", []),
        "per_image_cldice": test_res.pop("per_image_cldice", []),
    }
    with open(save_dir / "per_image_scores.json", "w", encoding="utf-8") as f:
        json.dump(per_img_data, f)

    test_res["model_name"] = model_name
    test_res["loss_mode"] = loss_mode
    test_res["seed"] = seed
    test_res["best_val_iou"] = best_val_iou
    test_res["train_minutes"] = round(total_train_min, 2)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(test_res, f, indent=2)

    print(
        f"Test [{model_name}]  IoU={test_res['road_iou']:.2f}%  F1={test_res['f1']:.2f}%  "
        f"clDice={test_res.get('cldice', 0):.2f}%  APLS={test_res.get('apls', 0):.2f}%  "
        f"TOPO={test_res.get('topo_f1', 0):.2f}%  dB0={test_res.get('betti0_err', 0):.2f}"
    )
    return test_res


def benchmark_runtime_and_vram(
    model_fn: Callable[[], nn.Module],
    resolutions: Tuple[int, ...] = (512, 768, 1024, 1500, 2048),
) -> Dict:
    """Measures parameter count, 512x512 FLOPs, CUDA event latency, and peak VRAM."""
    from thop import profile

    device = torch.device("cuda:0")
    model = model_fn().to(device).eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    # Run thop on a separate instance so profiling hooks do not affect latency timing
    m_flops = model_fn().to(device).eval()
    with torch.no_grad():
        flops, _ = profile(m_flops, inputs=(torch.randn(1, 3, 512, 512, device=device),), verbose=False)
    del m_flops
    torch.cuda.empty_cache()

    out = {"params_m": round(params_m, 3), "flops_512_g": round(flops / 1e9, 3), "resolutions": {}}

    for r in resolutions:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            x = torch.randn(1, 3, r, r, device=device)
            with torch.no_grad():
                for _ in range(4):
                    _ = model(x)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)

                starter = torch.cuda.Event(enable_timing=True)
                ender = torch.cuda.Event(enable_timing=True)
                times = []
                n_runs = 15 if r <= 1024 else 8
                for _ in range(n_runs):
                    starter.record()
                    _ = model(x)
                    ender.record()
                    torch.cuda.synchronize()
                    times.append(starter.elapsed_time(ender))

                peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                mean_ms = float(np.mean(times))
                out["resolutions"][str(r)] = {
                    "latency_ms": round(mean_ms, 2),
                    "fps": round(1000.0 / mean_ms, 2),
                    "peak_vram_mb": round(peak_mb, 1),
                    "status": "ok",
                }
            del x
        except RuntimeError as exc:
            out["resolutions"][str(r)] = {"status": "oom", "error": str(exc)[:120]}
            torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    return out

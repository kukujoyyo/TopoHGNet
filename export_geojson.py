import argparse
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from topohgnet.models import MODEL_REGISTRY, build_model
from topohgnet.vectorize import (
    bgr_to_tensor,
    compute_junction_metrics,
    compute_vector_apls,
    evaluate_cross_seam_breaks,
    evaluate_od_routing,
    export_rfc7946_geojson,
    mask_to_vector_network,
    predict_hard_tiling,
    predict_seamless_mosaic,
    sample_gt_od_pairs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run orthophoto road extraction, RFC 7946 GeoJSON export, and OD routing evaluation."
    )
    parser.add_argument("--model", type=str, default="topohgnet", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--ckpt", type=str, required=True, help="Trained .pth checkpoint.")
    parser.add_argument("--image", type=str, default=None, help="Single orthophoto image path.")
    parser.add_argument("--gt-mask", type=str, default=None, help="Optional reference road mask.")
    parser.add_argument(
        "--massachusetts-test-dir",
        type=str,
        default=None,
        help="Path to data/massachusetts/test for full 49-tile + stitched corridor benchmark.",
    )
    parser.add_argument("--output-dir", type=str, default="./outputs/geojson")
    parser.add_argument("--mode", type=str, default="seamless", choices=["seamless", "hard"])
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--gsd", type=float, default=1.0, help="Ground sample distance in meters/pixel.")
    parser.add_argument("--lon0", type=float, default=-71.116500)
    parser.add_argument("--lat0", type=float, default=42.293500)
    parser.add_argument("--dlon", type=float, default=1.21410e-5)
    parser.add_argument("--dlat", type=float, default=-9.00270e-6)
    return parser.parse_args()


def _infer_prob(model: torch.nn.Module, bgr: np.ndarray, device: torch.device, mode: str) -> np.ndarray:
    tensor = bgr_to_tensor(bgr, device)
    if mode == "hard":
        return predict_hard_tiling(model, tensor, win_size=512)
    return predict_seamless_mosaic(model, tensor, win_size=512, stride=256)


def run_single_image(args: argparse.Namespace, model: torch.nn.Module, device: torch.device) -> None:
    bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")

    prob = _infer_prob(model, bgr, device, args.mode)
    pred_bin = (prob >= args.threshold).astype(np.uint8)
    vec_net = mask_to_vector_network(pred_bin, prob_map=prob, gsd_m=args.gsd)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    geojson_path = out_dir / f"{stem}_{args.model}.geojson"
    geotransform = {
        "crs": "EPSG:4326",
        "lon0": args.lon0,
        "lat0": args.lat0,
        "dlon_dx": args.dlon,
        "dlat_dy": args.dlat,
    }
    export_rfc7946_geojson(vec_net, geojson_path, geotransform=geotransform, model_name=args.model)
    print(
        f"Saved {geojson_path}  "
        f"(segments={len(vec_net['edge_records'])}, junctions={len(vec_net['junctions_yx'])})"
    )

    if args.gt_mask:
        gt_raw = cv2.imread(args.gt_mask, cv2.IMREAD_GRAYSCALE)
        if gt_raw is None:
            raise FileNotFoundError(f"Cannot read mask: {args.gt_mask}")
        gt_net = mask_to_vector_network((gt_raw >= 128).astype(np.uint8), gsd_m=args.gsd)
        tp, fp, fn = compute_junction_metrics(gt_net["junctions_yx"], vec_net["junctions_yx"])
        jf1 = 100.0 * (2.0 * tp) / max(2 * tp + fp + fn, 1)
        vapls = compute_vector_apls(gt_net, vec_net)
        od_pairs = sample_gt_od_pairs(gt_net, max_pairs=80, min_dist_m=500.0, max_dist_m=2800.0)
        od_res = evaluate_od_routing(gt_net, vec_net, od_pairs)
        reach = 100.0 * float(np.mean([r["reachable"] for r in od_res])) if od_res else 0.0
        spl = 100.0 * float(np.mean([r["spl"] for r in od_res])) if od_res else 0.0
        print(
            f"Vector metrics: Junction_F1={jf1:.2f}%  Vec_APLS={vapls:.2f}%  "
            f"OD_Reach={reach:.2f}%  OD_SPL={spl:.2f}%"
        )


def run_massachusetts_benchmark(
    args: argparse.Namespace, model: torch.nn.Module, device: torch.device
) -> None:
    test_dir = Path(args.massachusetts_test_dir)
    imgs_sorted = sorted((test_dir / "images").glob("*.jpg"))
    msks_sorted = sorted((test_dir / "masks").glob("*.png"))
    if len(imgs_sorted) != 49:
        raise RuntimeError(f"Expected 49 test orthophotos in {test_dir}, found {len(imgs_sorted)}")

    stitched_specs = [
        ("boston_30_29", "vstack", 30, 29, [512, 1024, 1500, 2048, 2560], [512, 1024]),
        ("corridor_13_16", "hstack", 13, 16, [512, 1024], [512, 1024, 1500, 2048, 2560]),
        ("corridor_12_14", "hstack", 12, 14, [512, 1024], [512, 1024, 1500, 2048, 2560]),
    ]
    used_indices = {30, 29, 13, 16, 12, 14}

    scenes = []
    for name, stack_mode, ia, ib, h_seams, v_seams in stitched_specs:
        im_a, im_b = cv2.imread(str(imgs_sorted[ia])), cv2.imread(str(imgs_sorted[ib]))
        mk_a = cv2.imread(str(msks_sorted[ia]), cv2.IMREAD_GRAYSCALE)
        mk_b = cv2.imread(str(msks_sorted[ib]), cv2.IMREAD_GRAYSCALE)
        bgr = np.vstack([im_a, im_b]) if stack_mode == "vstack" else np.hstack([im_a, im_b])
        gt = ((np.vstack([mk_a, mk_b]) if stack_mode == "vstack" else np.hstack([mk_a, mk_b])) > 127).astype(
            np.uint8
        )
        gt_net = mask_to_vector_network(gt, gsd_m=1.0)
        od = sample_gt_od_pairs(gt_net, max_pairs=160, min_dist_m=500.0, max_dist_m=2800.0, seed=2026 + ia)
        scenes.append((name, bgr, gt_net, od, h_seams, v_seams))

    for idx in range(49):
        if idx in used_indices:
            continue
        bgr = cv2.imread(str(imgs_sorted[idx]))
        gt = (cv2.imread(str(msks_sorted[idx]), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        gt_net = mask_to_vector_network(gt, gsd_m=1.0)
        od = sample_gt_od_pairs(gt_net, max_pairs=35, min_dist_m=500.0, max_dist_m=2100.0, seed=3000 + idx)
        scenes.append((f"mass_test_{idx:04d}", bgr, gt_net, od, [512, 1024], [512, 1024]))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    boston_gt = {
        "crs": "EPSG:4326",
        "lon0": args.lon0,
        "lat0": args.lat0,
        "dlon_dx": args.dlon,
        "dlat_dy": args.dlat,
    }

    j_tp, j_fp, j_fn = 0, 0, 0
    seam_brk, seam_tot = 0, 0
    vec_apls_list = []
    od_all = []

    for name, bgr, gt_net, od_pairs, h_seams, v_seams in scenes:
        prob = _infer_prob(model, bgr, device, args.mode)
        pred_bin = (prob >= args.threshold).astype(np.uint8)
        pr_net = mask_to_vector_network(pred_bin, prob_map=prob, gsd_m=1.0)

        if name == "boston_30_29":
            export_rfc7946_geojson(
                pr_net,
                out_dir / f"{args.model}_{args.mode}_boston_corridor.geojson",
                geotransform=boston_gt,
                model_name=args.model,
            )

        tp, fp, fn = compute_junction_metrics(gt_net["junctions_yx"], pr_net["junctions_yx"], match_tol_px=10.0)
        j_tp += tp
        j_fp += fp
        j_fn += fn

        brk, tot = evaluate_cross_seam_breaks(gt_net, pr_net, h_seams, v_seams)
        seam_brk += brk
        seam_tot += tot

        vec_apls_list.append(compute_vector_apls(gt_net, pr_net))
        od_all.extend(evaluate_od_routing(gt_net, pr_net, od_pairs))

    jf1 = 100.0 * (2.0 * j_tp) / max(2 * j_tp + j_fp + j_fn, 1)
    seam_rate = 100.0 * seam_brk / max(seam_tot, 1)
    vapls = float(np.mean(vec_apls_list))
    reach = 100.0 * float(np.mean([r["reachable"] for r in od_all]))
    spl = 100.0 * float(np.mean([r["spl"] for r in od_all]))
    err = 100.0 * float(np.mean([r["rel_err"] for r in od_all]))

    summary = {
        "model": args.model,
        "mode": args.mode,
        "area_km2": 110.25,
        "num_od_pairs": len(od_all),
        "seam_break_rate_pct": round(seam_rate, 2),
        "junction_f1_pct": round(jf1, 2),
        "vector_apls_pct": round(vapls, 2),
        "od_reachability_pct": round(reach, 2),
        "od_spl_pct": round(spl, 2),
        "od_route_error_pct": round(err, 2),
    }
    summary_file = out_dir / f"routing_summary_{args.model}_{args.mode}.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[{args.model} ({args.mode})]  SeamBreak={seam_rate:.2f}%  JuncF1={jf1:.2f}%  "
        f"VecAPLS={vapls:.2f}%  OD_Reach={reach:.2f}%  SPL={spl:.2f}%  RouteErr={err:.2f}%"
    )


def main() -> None:
    args = parse_args()
    if not args.image and not args.massachusetts_test_dir:
        raise ValueError("Provide either --image or --massachusetts-test-dir.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    model.eval()

    if args.image:
        run_single_image(args, model, device)
    if args.massachusetts_test_dir:
        run_massachusetts_benchmark(args, model, device)


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from topohgnet.data import RoadDataset, ThreadedPrefetchLoader
from topohgnet.engine import evaluate_dataset
from topohgnet.models import MODEL_REGISTRY, build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained road extraction checkpoint (standard, cross-domain, or occlusion)."
    )
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--ckpt", type=str, required=True, help="Path to .pth checkpoint.")
    parser.add_argument("--dataset", type=str, default="massachusetts")
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--domains", type=str, nargs="*", default=None)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--win-size", type=int, default=512)
    parser.add_argument("--occlusion-ratios", type=float, nargs="+", default=[0.0])
    parser.add_argument("--max-topo-images", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-json", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = build_model(args.model).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    manifest = Path(args.data_root) / args.dataset / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest}")

    all_outputs = {}
    for occ in args.occlusion_ratios:
        ds = RoadDataset(
            str(manifest),
            split=args.split,
            domains=args.domains,
            occlusion_ratio=occ,
            seed=42,
        )
        if args.num_workers > 0:
            loader = ThreadedPrefetchLoader(
                ds, batch_size=1, shuffle=False, drop_last=False, num_threads=args.num_workers
            )
        else:
            loader = DataLoader(ds, batch_size=1, shuffle=False)

        res = evaluate_dataset(
            model=model,
            loader=loader,
            device=device,
            compute_topology=True,
            threshold=args.threshold,
            win_size=args.win_size,
            max_topo_images=args.max_topo_images,
            per_domain_breakdown=(args.dataset == "spacenet" and args.domains is None),
        )
        res.pop("per_image_iou", None)
        res.pop("per_image_f1", None)
        res.pop("per_image_apls", None)
        res.pop("per_image_cldice", None)

        tag = f"occ_{int(round(occ * 100))}pct"
        all_outputs[tag] = res
        print(
            f"[{args.model} | {args.dataset}/{args.split} | occ={occ:.2f}]  "
            f"IoU={res['road_iou']:.2f}%  F1={res['f1']:.2f}%  "
            f"clDice={res.get('cldice', 0):.2f}%  APLS={res.get('apls', 0):.2f}%  "
            f"TOPO={res.get('topo_f1', 0):.2f}%  dB0={res.get('betti0_err', 0):.2f}  "
            f"dB1={res.get('betti1_err', 0):.2f}"
        )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_outputs, f, indent=2)


if __name__ == "__main__":
    main()

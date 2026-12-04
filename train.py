import argparse
import gc
from pathlib import Path

import torch

from topohgnet.data import build_dataloaders, clear_byte_cache
from topohgnet.engine import train_and_evaluate
from topohgnet.models import MODEL_REGISTRY, build_model, build_topohgnet

DEFAULT_EPOCHS = {
    "massachusetts": 32,
    "spacenet": 26,
    "deepglobe": 15,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train road extraction models.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="massachusetts",
        choices=["massachusetts", "spacenet", "deepglobe"],
    )
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument(
        "--model",
        type=str,
        default="topohgnet",
        choices=list(MODEL_REGISTRY.keys()),
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--val-interval", type=int, default=5)
    parser.add_argument(
        "--loss",
        type=str,
        default=None,
        choices=["hybrid_topo", "bce_dice"],
        help="Defaults to 'hybrid_topo' for TopoHGNet variants and 'bce_dice' for baselines.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])

    # Optional architectural overrides for TopoHGNet variants
    parser.add_argument(
        "--graph-mode",
        type=str,
        default=None,
        choices=["bdgc", "bdgc_unidir", "unidir_hard", "svga", "dagc", "none"],
    )
    parser.add_argument(
        "--hypergraph-mode",
        type=str,
        default=None,
        choices=["phb", "proxy_attn", "fcm", "none"],
    )
    parser.add_argument(
        "--decoder-mode",
        type=str,
        default=None,
        choices=["adsd", "basic", "plain"],
    )
    parser.add_argument("--num-hyperedges", type=int, default=None)
    parser.add_argument("--bottleneck-k", type=int, default=None)
    parser.add_argument("--w-orth", type=float, default=0.03)
    return parser.parse_args()


def _make_model(args: argparse.Namespace) -> torch.nn.Module:
    overrides = {}
    if args.graph_mode is not None:
        overrides["graph_mode"] = args.graph_mode
    if args.hypergraph_mode is not None:
        overrides["hypergraph_mode"] = args.hypergraph_mode
    if args.decoder_mode is not None:
        overrides["decoder_mode"] = args.decoder_mode
    if args.num_hyperedges is not None:
        overrides["num_hyperedges"] = args.num_hyperedges
    if args.bottleneck_k is not None:
        overrides["bottleneck_k"] = args.bottleneck_k

    if args.model in ("topohgnet", "topohgnet_tiny") and overrides:
        variant = "tiny" if args.model == "topohgnet_tiny" else "base"
        return build_topohgnet(variant, **overrides)
    return build_model(args.model)


def main() -> None:
    args = parse_args()
    epochs = args.epochs or DEFAULT_EPOCHS[args.dataset]
    is_topohgnet = args.model.startswith("topohgnet")
    loss_mode = args.loss or ("hybrid_topo" if is_topohgnet else "bce_dice")
    use_aux = is_topohgnet and (loss_mode == "hybrid_topo")

    max_topo = None if args.dataset == "massachusetts" else 240
    per_domain = args.dataset == "spacenet"

    clear_byte_cache()
    train_loader, val_loader, test_loader = build_dataloaders(
        dataset_root=args.data_root,
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        crop_size=args.crop_size,
        num_workers=args.num_workers,
    )

    for seed in args.seeds:
        run_dir = Path(args.output_dir) / args.dataset / f"{args.model}_s{seed}"
        model = _make_model(args)
        train_and_evaluate(
            model=model,
            model_name=args.model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            out_dir=str(run_dir),
            epochs=epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_epochs=args.warmup_epochs,
            loss_mode=loss_mode,
            use_aux_head=use_aux,
            val_interval=args.val_interval,
            seed=seed,
            max_topo_images=max_topo,
            per_domain_breakdown=per_domain,
            loss_kwargs={"w_orth": args.w_orth},
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

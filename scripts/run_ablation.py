import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from topohgnet.data import build_dataloaders, clear_byte_cache
from topohgnet.engine import train_and_evaluate
from topohgnet.models import build_topohgnet
from topohgnet.models.topohgnet import (
    BidirectionalDiagonalGraphConv,
    ConvBNAct,
    DepthwiseSeparableConv,
    PrototypeHypergraphBlock,
)


class LocalStage2Block(nn.Module):
    def __init__(self, channels: int, use_bdgc: bool = False):
        super().__init__()
        self.local = DepthwiseSeparableConv(channels, channels, kernel_size=3, stride=1)
        self.graph = BidirectionalDiagonalGraphConv(channels, bidirectional=True) if use_bdgc else None
        self.fuse = ConvBNAct(channels * 2, channels, kernel_size=1, act="gelu") if use_bdgc else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_loc = self.local(x)
        if self.graph is not None:
            return x + self.fuse(torch.cat([f_loc, self.graph(x)], dim=1))
        return x + f_loc


class LocalStage3Block(nn.Module):
    def __init__(
        self,
        channels: int,
        use_phb: bool = False,
        bottleneck_k: int = 24,
        num_hyperedges: int = 24,
    ):
        super().__init__()
        self.local = DepthwiseSeparableConv(channels, channels, kernel_size=3, stride=1)
        self.hgnn = (
            PrototypeHypergraphBlock(channels, bottleneck_k=bottleneck_k, num_hyperedges=num_hyperedges)
            if use_phb
            else None
        )
        self.fuse = (
            ConvBNAct(channels + bottleneck_k, channels, kernel_size=1, act="gelu")
            if use_phb
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_loc = self.local(x)
        if self.hgnn is not None:
            return x + self.fuse(torch.cat([f_loc, self.hgnn(x)], dim=1))
        return x + f_loc


class Controlled1x8Net(nn.Module):
    """Non-dilated 1/8-stride local CNN + FPN baseline for isolating BDGC and PHB."""

    def __init__(
        self,
        use_bdgc: bool = False,
        use_phb: bool = False,
        stem_ch: int = 32,
        s2_ch: int = 64,
        s3_ch: int = 128,
        m_blocks: int = 3,
        n_blocks: int = 9,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(3, stem_ch, kernel_size=3, stride=2, act="gelu"),
            ConvBNAct(stem_ch, stem_ch, kernel_size=3, stride=1, act="gelu"),
        )
        self.down1 = ConvBNAct(stem_ch, s2_ch, kernel_size=3, stride=2, act="gelu")
        self.stage2 = nn.ModuleList([LocalStage2Block(s2_ch, use_bdgc=use_bdgc) for _ in range(m_blocks)])

        self.down2 = ConvBNAct(s2_ch, s3_ch, kernel_size=3, stride=2, act="gelu")
        self.stage3 = nn.ModuleList([LocalStage3Block(s3_ch, use_phb=use_phb) for _ in range(n_blocks)])

        self.lat3 = ConvBNAct(s3_ch, s2_ch, kernel_size=1, act="gelu")
        self.lat2 = ConvBNAct(s2_ch, s2_ch, kernel_size=1, act="gelu")
        self.fpn_fuse = DepthwiseSeparableConv(s2_ch, s2_ch, kernel_size=3, stride=1)

        self.seg_head = nn.Sequential(
            ConvBNAct(s2_ch, s2_ch // 2, kernel_size=3, act="gelu"),
            nn.Conv2d(s2_ch // 2, 1, kernel_size=1),
        )
        self.skel_head = nn.Sequential(
            ConvBNAct(s2_ch, s2_ch // 2, kernel_size=3, act="gelu"),
            nn.Conv2d(s2_ch // 2, 1, kernel_size=1),
        )

    def get_orthogonality_loss(self) -> torch.Tensor:
        loss = torch.tensor(0.0, device=next(self.parameters()).device)
        cnt = 0
        for blk in self.stage3:
            if blk.hgnn is not None:
                loss = loss + blk.hgnn.orthogonality_loss()
                cnt += 1
        return loss / max(cnt, 1)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        in_size = x.shape[2:]
        x1 = self.stem(x)
        x2 = self.down1(x1)
        for blk in self.stage2:
            x2 = blk(x2)
        x3 = self.down2(x2)
        for blk in self.stage3:
            x3 = blk(x3)

        p3 = F.interpolate(self.lat3(x3), size=x2.shape[2:], mode="bilinear", align_corners=False)
        dec = self.fpn_fuse(p3 + self.lat2(x2))
        logits = F.interpolate(self.seg_head(dec), size=in_size, mode="bilinear", align_corners=False)
        if return_aux:
            dec_skel = 0.25 * dec + 0.75 * dec.detach()
            skel = F.interpolate(self.skel_head(dec_skel), size=in_size, mode="bilinear", align_corners=False)
            return {"logits": logits, "skel_logits": skel, "orth_loss": self.get_orthogonality_loss()}
        return logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run module decoupling and mechanism ablations on Massachusetts.")
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs/ablation")
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["decouple", "mechanisms", "sensitivity", "all"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1024, 2025])
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    clear_byte_cache()
    tr, va, te = build_dataloaders(
        dataset_root=args.data_root,
        dataset_name="massachusetts",
        batch_size=args.batch_size,
        crop_size=512,
        num_workers=args.num_workers,
    )
    out_root = Path(args.output_dir)

    if args.suite in ("decouple", "all"):
        decouple_specs = [
            ("c1_base_cnn", lambda: Controlled1x8Net(False, False), "bce_dice", False, False),
            ("c2_bdgc_only", lambda: Controlled1x8Net(True, False), "bce_dice", False, False),
            ("c3_phb_only", lambda: Controlled1x8Net(False, True), "bce_dice", False, True),
            ("c4_bdgc_phb", lambda: Controlled1x8Net(True, True), "bce_dice", False, True),
            ("c5_full_arch_bcedice", lambda: build_topohgnet("base"), "bce_dice", False, True),
            ("c6_base_cnn_hybrid", lambda: Controlled1x8Net(False, False), "hybrid_topo", True, False),
            ("c7_full_topohgnet", lambda: build_topohgnet("base"), "hybrid_topo", True, True),
        ]
        for key, builder, l_mode, use_aux, ret_orth in decouple_specs:
            for seed in args.seeds:
                model = builder()
                train_and_evaluate(
                    model=model,
                    model_name=key,
                    train_loader=tr,
                    val_loader=va,
                    test_loader=te,
                    out_dir=str(out_root / "decouple" / f"{key}_s{seed}"),
                    epochs=args.epochs,
                    loss_mode=l_mode,
                    use_aux_head=use_aux,
                    return_orth=ret_orth,
                    seed=seed,
                    max_topo_images=None,
                )
                del model
                gc.collect()
                torch.cuda.empty_cache()

    if args.suite in ("mechanisms", "all"):
        mech_specs = [
            ("s2_svga", dict(graph_mode="svga"), 0.03),
            ("s2_dagc", dict(graph_mode="dagc"), 0.03),
            ("s2_unidir_hard", dict(graph_mode="unidir_hard"), 0.03),
            ("s2_bdgc_unidir", dict(graph_mode="bdgc_unidir"), 0.03),
            ("s3_fcm", dict(hypergraph_mode="fcm"), 0.0),
            ("s3_proxy_attn", dict(hypergraph_mode="proxy_attn"), 0.0),
            ("s3_phb_no_orth", dict(hypergraph_mode="phb"), 0.0),
        ]
        for key, kw, w_orth in mech_specs:
            model = build_topohgnet("base", **kw)
            train_and_evaluate(
                model=model,
                model_name=key,
                train_loader=tr,
                val_loader=va,
                test_loader=te,
                out_dir=str(out_root / "mechanisms" / f"{key}_s42"),
                epochs=args.epochs,
                loss_mode="hybrid_topo",
                use_aux_head=True,
                seed=42,
                max_topo_images=None,
                loss_kwargs={"w_orth": w_orth},
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()

    if args.suite in ("sensitivity", "all"):
        sens_specs = [
            ("phb_e12_k24", dict(num_hyperedges=12, bottleneck_k=24)),
            ("phb_e36_k24", dict(num_hyperedges=36, bottleneck_k=24)),
            ("phb_e24_k16", dict(num_hyperedges=24, bottleneck_k=16)),
            ("phb_e24_k32", dict(num_hyperedges=24, bottleneck_k=32)),
        ]
        for key, kw in sens_specs:
            model = build_topohgnet("base", **kw)
            train_and_evaluate(
                model=model,
                model_name=key,
                train_loader=tr,
                val_loader=va,
                test_loader=te,
                out_dir=str(out_root / "sensitivity" / f"{key}_s42"),
                epochs=args.epochs,
                loss_mode="hybrid_topo",
                use_aux_head=True,
                seed=42,
                max_topo_images=None,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

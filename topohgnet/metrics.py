from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import cv2
import networkx as nx
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from skimage.morphology import skeletonize


class PixelMetricAccumulator:
    """Dataset-level confusion matrix accumulator with per-tile IoU/F1 records."""

    def __init__(self):
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0
        self.per_image_iou: List[float] = []
        self.per_image_f1: List[float] = []

    def update(self, pred_bin: np.ndarray, gt_bin: np.ndarray) -> None:
        p = (pred_bin > 0).astype(np.uint8).ravel()
        g = (gt_bin > 0).astype(np.uint8).ravel()
        tp = float(np.sum((p == 1) & (g == 1)))
        fp = float(np.sum((p == 1) & (g == 0)))
        fn = float(np.sum((p == 0) & (g == 1)))
        tn = float(len(p) - tp - fp - fn)

        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.tn += tn

        iou_i = tp / (tp + fp + fn + 1e-8)
        f1_i = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
        self.per_image_iou.append(iou_i * 100.0)
        self.per_image_f1.append(f1_i * 100.0)

    def compute(self) -> Dict[str, float]:
        eps = 1e-8
        road_iou = self.tp / (self.tp + self.fp + self.fn + eps)
        bg_iou = self.tn / (self.tn + self.fp + self.fn + eps)
        miou = 0.5 * (road_iou + bg_iou)
        prec = self.tp / (self.tp + self.fp + eps)
        rec = self.tp / (self.tp + self.fn + eps)
        f1 = (2.0 * prec * rec) / (prec + rec + eps)
        oa = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)
        return {
            "road_iou": road_iou * 100.0,
            "miou": miou * 100.0,
            "precision": prec * 100.0,
            "recall": rec * 100.0,
            "f1": f1 * 100.0,
            "oa": oa * 100.0,
        }


def betti_numbers_2d(binary_mask: np.ndarray) -> Tuple[int, int]:
    """2D digital Betti numbers (beta_0, beta_1) under (8, 4)-adjacency duality."""
    fg = (binary_mask > 0).astype(np.uint8)
    lbl_fg, n_fg = ndimage.label(fg, structure=np.ones((3, 3), dtype=np.int32))
    if n_fg > 0:
        sizes = np.bincount(lbl_fg.ravel())
        keep = sizes >= 9
        keep[0] = False
        fg = keep[lbl_fg].astype(np.uint8)
        _, beta_0 = ndimage.label(fg, structure=np.ones((3, 3), dtype=np.int32))
    else:
        beta_0 = 0

    padded = np.pad(fg, pad_width=1, mode="constant", constant_values=0)
    bg = 1 - padded
    cross_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    _, n_bg = ndimage.label(bg, structure=cross_4)
    beta_1 = max(int(n_bg) - 1, 0)
    return int(beta_0), int(beta_1)


def skeleton_to_graph(skel: np.ndarray) -> Tuple[nx.Graph, np.ndarray]:
    """Builds an 8-connected weighted planar pixel graph from a 1-pixel skeleton."""
    ys, xs = np.nonzero(skel)
    n_pts = len(ys)
    graph = nx.Graph()
    if n_pts == 0:
        return graph, np.zeros((0, 2), dtype=np.float32)

    coords = np.stack([ys, xs], axis=1).astype(np.float32)
    idx_map = -np.ones(skel.shape, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n_pts, dtype=np.int32)

    for i in range(n_pts):
        graph.add_node(i, pos=(float(ys[i]), float(xs[i])))

    h, w = skel.shape
    for dy, dx, dist in [(0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.41421356), (1, -1, 1.41421356)]:
        ny = ys + dy
        nx_c = xs + dx
        valid = (ny >= 0) & (ny < h) & (nx_c >= 0) & (nx_c < w)
        src = np.nonzero(valid)[0]
        dst = idx_map[ny[valid], nx_c[valid]]
        ok = dst >= 0
        for u, v in zip(src[ok].tolist(), dst[ok].tolist()):
            graph.add_edge(u, v, weight=dist)

    return graph, coords


def _directional_apls(
    g_src: nx.Graph,
    coords_src: np.ndarray,
    g_dst: nx.Graph,
    coords_dst: np.ndarray,
    snap_tol: float = 8.0,
    min_path_len: float = 20.0,
    max_pairs: int = 25,
    rng_seed: int = 42,
) -> float:
    if len(coords_src) < 2:
        return 1.0
    if len(coords_dst) < 2:
        return 0.0

    tree_dst = cKDTree(coords_dst)
    rng = np.random.default_rng(rng_seed)

    degrees = np.array([g_src.degree(i) for i in range(len(coords_src))])
    key_nodes = np.nonzero(degrees != 2)[0]
    strided_nodes = np.arange(0, len(coords_src), 12)
    candidates = np.unique(np.concatenate([key_nodes, strided_nodes]))
    if len(candidates) < 2:
        candidates = np.arange(len(coords_src))
    if len(candidates) > 60:
        candidates = rng.choice(candidates, size=60, replace=False)

    errors = []
    anchors = candidates[: min(len(candidates), 12)]
    for u in anchors:
        lengths_src = nx.single_source_dijkstra_path_length(
            g_src, int(u), cutoff=220.0, weight="weight"
        )
        targets = [
            v
            for v, d in lengths_src.items()
            if d >= min_path_len and v != int(u) and (v in candidates)
        ]
        if not targets:
            continue
        if len(targets) > 4:
            targets = rng.choice(targets, size=4, replace=False).tolist()

        d_u, u_dst = tree_dst.query(coords_src[int(u)])
        if d_u > snap_tol:
            errors.extend([1.0] * len(targets))
            continue

        lengths_dst = nx.single_source_dijkstra_path_length(
            g_dst, int(u_dst), cutoff=350.0, weight="weight"
        )
        for v in targets:
            l_src = lengths_src[int(v)]
            d_v, v_dst = tree_dst.query(coords_src[int(v)])
            if d_v > snap_tol or int(v_dst) not in lengths_dst:
                errors.append(1.0)
            else:
                l_dst = lengths_dst[int(v_dst)]
                if l_dst < 1e-4:
                    errors.append(1.0)
                else:
                    errors.append(min(1.0, abs(l_src - l_dst) / l_src))
            if len(errors) >= max_pairs:
                break
        if len(errors) >= max_pairs:
            break

    if len(errors) == 0:
        dists, _ = tree_dst.query(coords_src[candidates])
        return float((dists <= snap_tol).mean())

    return float(1.0 - np.mean(errors))


def _compute_topo_f1(
    g_gt: nx.Graph,
    coords_gt: np.ndarray,
    g_pr: nx.Graph,
    coords_pr: np.ndarray,
    snap_tol: float = 6.0,
    radius: float = 40.0,
    num_seeds: int = 16,
) -> Tuple[float, float, float]:
    """Subgraph reachability TOPO metric (Biagioni and Eriksson, 2012)."""
    if len(coords_gt) == 0 and len(coords_pr) == 0:
        return 1.0, 1.0, 1.0
    if len(coords_gt) == 0 or len(coords_pr) == 0:
        return 0.0, 0.0, 0.0

    tree_pr = cKDTree(coords_pr)
    step = max(1, len(coords_gt) // num_seeds)
    seeds = list(range(0, len(coords_gt), step))[:num_seeds]

    precs, recs = [], []
    for s_gt in seeds:
        d_snap, s_pr = tree_pr.query(coords_gt[s_gt])
        sub_gt = list(
            nx.single_source_dijkstra_path_length(
                g_gt, int(s_gt), cutoff=radius, weight="weight"
            ).keys()
        )
        if len(sub_gt) < 3:
            continue
        if d_snap > snap_tol:
            precs.append(0.0)
            recs.append(0.0)
            continue

        sub_pr = list(
            nx.single_source_dijkstra_path_length(
                g_pr, int(s_pr), cutoff=radius, weight="weight"
            ).keys()
        )
        if len(sub_pr) == 0:
            precs.append(0.0)
            recs.append(0.0)
            continue

        pts_gt = coords_gt[sub_gt]
        pts_pr = coords_pr[sub_pr]
        t_gt = cKDTree(pts_gt)
        t_pr = cKDTree(pts_pr)

        d_p2g, _ = t_gt.query(pts_pr)
        d_g2p, _ = t_pr.query(pts_gt)
        precs.append(float((d_p2g <= snap_tol).mean()))
        recs.append(float((d_g2p <= snap_tol).mean()))

    if len(precs) == 0:
        return 0.0, 0.0, 0.0
    tp = float(np.mean(precs))
    tr = float(np.mean(recs))
    tf1 = (2.0 * tp * tr) / (tp + tr + 1e-8)
    return tp, tr, tf1


def compute_single_image_topology(args) -> Dict[str, float]:
    pred_bin, gt_bin = args
    p = (pred_bin > 0).astype(np.uint8)
    g = (gt_bin > 0).astype(np.uint8)

    if g.sum() == 0:
        empty_ok = 100.0 if p.sum() < 25 else 0.0
        b0_p, b1_p = betti_numbers_2d(p)
        return {
            "cldice": empty_ok,
            "apls": empty_ok,
            "topo_f1": empty_ok,
            "topo_prec": empty_ok,
            "topo_rec": empty_ok,
            "betti0_err": float(b0_p),
            "betti1_err": float(b1_p),
            "valid_road_tile": 0.0,
        }

    skel_p = skeletonize(p > 0).astype(np.uint8)
    skel_g = skeletonize(g > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    p_buf = cv2.dilate(p, kernel)
    g_buf = cv2.dilate(g, kernel)

    if skel_p.sum() == 0:
        cldice = 0.0
    else:
        tprec = float((skel_p & g_buf).sum()) / float(skel_p.sum() + 1e-8)
        tsens = float((skel_g & p_buf).sum()) / float(skel_g.sum() + 1e-8)
        cldice = 100.0 * (2.0 * tprec * tsens) / (tprec + tsens + 1e-8)

    h, w = g.shape
    if max(h, w) > 600:
        scale = 512.0 / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        p_s = cv2.resize(p, (nw, nh), interpolation=cv2.INTER_NEAREST)
        g_s = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_NEAREST)
    else:
        p_s, g_s = p, g

    b0_p, b1_p = betti_numbers_2d(p_s)
    b0_g, b1_g = betti_numbers_2d(g_s)
    b0_err = float(abs(b0_p - b0_g))
    b1_err = float(abs(b1_p - b1_g))

    sk_p_s = skeletonize(p_s > 0).astype(np.uint8)
    sk_g_s = skeletonize(g_s > 0).astype(np.uint8)
    g_gt, c_gt = skeleton_to_graph(sk_g_s)
    g_pr, c_pr = skeleton_to_graph(sk_p_s)

    apls_g2p = _directional_apls(g_gt, c_gt, g_pr, c_pr, snap_tol=8.0, min_path_len=20.0)
    apls_p2g = _directional_apls(g_pr, c_pr, g_gt, c_gt, snap_tol=8.0, min_path_len=20.0)
    if (apls_g2p + apls_p2g) > 1e-8:
        apls = 100.0 * (2.0 * apls_g2p * apls_p2g) / (apls_g2p + apls_p2g)
    else:
        apls = 0.0

    tp, tr, tf1 = _compute_topo_f1(g_gt, c_gt, g_pr, c_pr, snap_tol=6.0, radius=40.0)

    return {
        "cldice": cldice,
        "apls": apls,
        "topo_f1": tf1 * 100.0,
        "topo_prec": tp * 100.0,
        "topo_rec": tr * 100.0,
        "betti0_err": b0_err,
        "betti1_err": b1_err,
        "valid_road_tile": 1.0,
    }


def evaluate_topology_batch(
    preds_bin: List[np.ndarray], gts_bin: List[np.ndarray], max_workers: int = 8
) -> Dict[str, float]:
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        res_list = list(ex.map(compute_single_image_topology, zip(preds_bin, gts_bin)))

    valid = [r for r in res_list if r["valid_road_tile"] > 0.5] or res_list
    keys = ["cldice", "apls", "topo_f1", "topo_prec", "topo_rec", "betti0_err", "betti1_err"]
    out = {k: float(np.mean([r[k] for r in valid])) for k in keys}
    out["per_image_apls"] = [r["apls"] for r in res_list]
    out["per_image_cldice"] = [r["cldice"] for r in res_list]
    return out


def paired_wilcoxon_pvalue(scores_a: List[float], scores_b: List[float]) -> float:
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) != len(b) or len(a) < 5 or np.allclose(a, b):
        return 1.0
    try:
        _, pval = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return float(pval)
    except Exception:
        return 1.0

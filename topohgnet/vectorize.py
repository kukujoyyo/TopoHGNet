import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import networkx as nx
import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .data import IMAGENET_MEAN, IMAGENET_STD


def bgr_to_tensor(bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = (rgb.transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(chw).unsqueeze(0).to(device)


def _gaussian_2d(win_size: int, device: torch.device) -> torch.Tensor:
    coords = torch.linspace(-1.0, 1.0, steps=win_size, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    sigma = 0.55
    w = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma)).clamp_min(0.05)
    return w.unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def predict_hard_tiling(
    model: torch.nn.Module,
    image: torch.Tensor,
    win_size: int = 512,
    max_batch: int = 16,
) -> np.ndarray:
    """Non-overlapping window prediction with reflect padding at right/bottom borders."""
    _, _, h, w = image.shape
    device = image.device
    amp_enabled = device.type == "cuda"
    pad_h = (win_size - (h % win_size)) % win_size
    pad_w = (win_size - (w % win_size)) % win_size
    inp = (
        torch.nn.functional.pad(image, (0, pad_w, 0, pad_h), mode="reflect")
        if (pad_h or pad_w)
        else image
    )
    _, _, hp, wp = inp.shape

    coords = [(y, x) for y in range(0, hp, win_size) for x in range(0, wp, win_size)]
    patches = torch.cat([inp[:, :, y : y + win_size, x : x + win_size] for (y, x) in coords], dim=0)
    canvas = torch.zeros((hp, wp), dtype=torch.float32, device=device)

    for s in range(0, len(coords), max_batch):
        sub = patches[s : s + max_batch]
        with torch.amp.autocast(device.type, enabled=amp_enabled):
            out = model(sub)
            if isinstance(out, dict):
                out = out["logits"]
        probs = torch.sigmoid(out.float())[:, 0]
        for k, (y, x) in enumerate(coords[s : s + max_batch]):
            canvas[y : y + win_size, x : x + win_size] = probs[k]

    return canvas[:h, :w].cpu().numpy()


@torch.no_grad()
def predict_seamless_mosaic(
    model: torch.nn.Module,
    image: torch.Tensor,
    win_size: int = 512,
    stride: int = 256,
    max_batch: int = 16,
) -> np.ndarray:
    """50%-overlapping 2D Gaussian-blended probability mosaicking."""
    _, _, h, w = image.shape
    device = image.device
    amp_enabled = device.type == "cuda"

    ys = (
        sorted(
            {
                int(round(p))
                for p in np.linspace(
                    0, max(0, h - win_size), max(2, math.ceil((h - win_size) / stride) + 1)
                )
            }
        )
        if h > win_size
        else [0]
    )
    xs = (
        sorted(
            {
                int(round(p))
                for p in np.linspace(
                    0, max(0, w - win_size), max(2, math.ceil((w - win_size) / stride) + 1)
                )
            }
        )
        if w > win_size
        else [0]
    )

    coords = [(y, x) for y in ys for x in xs]
    patches = torch.cat([image[:, :, y : y + win_size, x : x + win_size] for (y, x) in coords], dim=0)
    w_patch = _gaussian_2d(win_size, device)
    p_canvas = torch.zeros((1, 1, h, w), dtype=torch.float32, device=device)
    w_canvas = torch.zeros((1, 1, h, w), dtype=torch.float32, device=device)

    for s in range(0, len(coords), max_batch):
        sub = patches[s : s + max_batch]
        with torch.amp.autocast(device.type, enabled=amp_enabled):
            out = model(sub)
            if isinstance(out, dict):
                out = out["logits"]
        probs = torch.sigmoid(out.float()) * w_patch
        for k, (y, x) in enumerate(coords[s : s + max_batch]):
            p_canvas[:, :, y : y + win_size, x : x + win_size] += probs[k : k + 1]
            w_canvas[:, :, y : y + win_size, x : x + win_size] += w_patch

    return (p_canvas / w_canvas.clamp_min(1e-6))[0, 0].cpu().numpy()


def mask_to_vector_network(
    binary_mask: np.ndarray,
    prob_map: Optional[np.ndarray] = None,
    gsd_m: float = 1.0,
    min_speckle_px: int = 16,
    spur_len_m: float = 8.0,
    dp_eps_m: float = 1.5,
    route_step_m: float = 5.0,
) -> Dict:
    """
    Converts a binary road mask into a planar centerline graph:
      speckle removal -> 3x3 morphological closing -> medial-axis skeletonization
      -> junction supernode clustering -> terminal spur pruning
      -> Douglas-Peucker simplification -> routing graph construction.
    """
    fg = (binary_mask > 0).astype(np.uint8)
    lbl, n_cc = ndimage.label(fg, structure=np.ones((3, 3), dtype=np.int32))
    if n_cc > 0:
        sizes = np.bincount(lbl.ravel())
        keep = sizes >= min_speckle_px
        keep[0] = False
        fg = keep[lbl].astype(np.uint8)

    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    edt = ndimage.distance_transform_edt(fg > 0).astype(np.float32)
    skel = skeletonize(fg > 0)
    ys, xs = np.nonzero(skel)
    n_pix = len(ys)

    if n_pix == 0:
        return {
            "skel": skel,
            "junctions_yx": np.zeros((0, 2), dtype=np.float32),
            "junction_degrees": [],
            "polylines_yx": [],
            "edge_records": [],
            "G_route": nx.Graph(),
            "route_coords_yx": np.zeros((0, 2), dtype=np.float32),
        }

    h, w = skel.shape
    idx_map = -np.ones((h, w), dtype=np.int32)
    idx_map[ys, xs] = np.arange(n_pix, dtype=np.int32)

    adj: List[List[int]] = [[] for _ in range(n_pix)]
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        ny = ys + dy
        nx_c = xs + dx
        valid = (ny >= 0) & (ny < h) & (nx_c >= 0) & (nx_c < w)
        src = np.nonzero(valid)[0]
        dst = idx_map[ny[valid], nx_c[valid]]
        ok = dst >= 0
        for u, v in zip(src[ok].tolist(), dst[ok].tolist()):
            adj[u].append(v)
            adj[v].append(u)

    deg = np.array([len(a) for a in adj], dtype=np.int32)

    junc_mask = np.zeros((h, w), dtype=np.uint8)
    junc_pix = np.nonzero(deg >= 3)[0]
    junc_mask[ys[junc_pix], xs[junc_pix]] = 1
    j_lbl, n_junc_clusters = ndimage.label(junc_mask, structure=np.ones((3, 3), dtype=np.int32))

    pix_to_super = -np.ones(n_pix, dtype=np.int32)
    super_coords: List[Tuple[float, float]] = []

    if n_junc_clusters > 0:
        super_coords = [(0.0, 0.0)] * n_junc_clusters
        sums_y = np.zeros(n_junc_clusters, dtype=np.float64)
        sums_x = np.zeros(n_junc_clusters, dtype=np.float64)
        cnts = np.zeros(n_junc_clusters, dtype=np.int32)
        for p in junc_pix:
            cid = int(j_lbl[ys[p], xs[p]]) - 1
            pix_to_super[p] = cid
            sums_y[cid] += float(ys[p])
            sums_x[cid] += float(xs[p])
            cnts[cid] += 1
        for cid in range(n_junc_clusters):
            super_coords[cid] = (sums_y[cid] / cnts[cid], sums_x[cid] / cnts[cid])

    for p in np.nonzero(deg <= 1)[0]:
        sid = len(super_coords)
        pix_to_super[p] = sid
        super_coords.append((float(ys[p]), float(xs[p])))

    visited_edge = set()
    raw_chains = []

    for p in range(n_pix):
        u_sup = pix_to_super[p]
        if u_sup < 0:
            continue
        for nb in adj[p]:
            ekey = (min(p, nb), max(p, nb))
            if ekey in visited_edge:
                continue
            nb_sup = pix_to_super[nb]
            if nb_sup >= 0:
                visited_edge.add(ekey)
                if u_sup != nb_sup:
                    raw_chains.append((u_sup, nb_sup, [super_coords[u_sup], super_coords[nb_sup]], [p, nb]))
                continue

            chain_pix = [p, nb]
            visited_edge.add(ekey)
            prev, curr = p, nb
            while pix_to_super[curr] < 0:
                nbs = [x for x in adj[curr] if x != prev]
                if not nbs:
                    break
                nxt = nbs[0]
                visited_edge.add((min(curr, nxt), max(curr, nxt)))
                chain_pix.append(nxt)
                prev, curr = curr, nxt

            v_sup = pix_to_super[curr]
            if v_sup < 0:
                v_sup = len(super_coords)
                pix_to_super[curr] = v_sup
                super_coords.append((float(ys[curr]), float(xs[curr])))

            pts = (
                [super_coords[u_sup]]
                + [(float(ys[k]), float(xs[k])) for k in chain_pix[1:-1]]
                + [super_coords[v_sup]]
            )
            raw_chains.append((u_sup, v_sup, pts, chain_pix))

    # Closed degree-2 loops with no junction or terminal endpoint
    for p in range(n_pix):
        if pix_to_super[p] >= 0:
            continue
        unvis = [nb for nb in adj[p] if (min(p, nb), max(p, nb)) not in visited_edge]
        if not unvis:
            continue
        u_sup = len(super_coords)
        pix_to_super[p] = u_sup
        super_coords.append((float(ys[p]), float(xs[p])))
        nb = unvis[0]
        visited_edge.add((min(p, nb), max(p, nb)))
        chain_pix = [p, nb]
        curr = nb
        while curr != p:
            nbs = [x for x in adj[curr] if (min(curr, x), max(curr, x)) not in visited_edge]
            if not nbs:
                break
            nxt = nbs[0]
            visited_edge.add((min(curr, nxt), max(curr, nxt)))
            chain_pix.append(nxt)
            curr = nxt
        pts = [(float(ys[k]), float(xs[k])) for k in chain_pix] + [super_coords[u_sup]]
        raw_chains.append((u_sup, u_sup, pts, chain_pix))

    def _arc_len_m(pts_yx: List[Tuple[float, float]]) -> float:
        if len(pts_yx) < 2:
            return 0.0
        arr = np.asarray(pts_yx, dtype=np.float64)
        diffs = np.diff(arr, axis=0)
        return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum() * gsd_m)

    node_inc: Dict[int, List[int]] = {}
    for cid, (u, v, _, _) in enumerate(raw_chains):
        node_inc.setdefault(u, []).append(cid)
        if v != u:
            node_inc.setdefault(v, []).append(cid)

    keep_chain = np.ones(len(raw_chains), dtype=bool)
    for cid, (u, v, pts, _) in enumerate(raw_chains):
        if u == v:
            if _arc_len_m(pts) < spur_len_m:
                keep_chain[cid] = False
            continue
        du = len(node_inc.get(u, []))
        dv = len(node_inc.get(v, []))
        if ((du == 1 and dv >= 3) or (dv == 1 and du >= 3)) and _arc_len_m(pts) < spur_len_m:
            keep_chain[cid] = False

    active_deg: Dict[int, int] = {}
    for cid, (u, v, _, _) in enumerate(raw_chains):
        if not keep_chain[cid]:
            continue
        active_deg[u] = active_deg.get(u, 0) + 1
        active_deg[v] = active_deg.get(v, 0) + 1

    true_juncs_yx = (
        np.array(
            [super_coords[nid] for nid, d in sorted(active_deg.items()) if d >= 3],
            dtype=np.float32,
        )
        if any(d >= 3 for d in active_deg.values())
        else np.zeros((0, 2), dtype=np.float32)
    )

    polylines_yx: List[np.ndarray] = []
    edge_records: List[Dict] = []
    dp_px = dp_eps_m / gsd_m

    for cid, (u, v, pts, _) in enumerate(raw_chains):
        if not keep_chain[cid] or len(pts) < 2:
            continue
        arr_xy = np.array([[p[1], p[0]] for p in pts], dtype=np.float32).reshape(-1, 1, 2)
        simp_xy = cv2.approxPolyDP(arr_xy, epsilon=dp_px, closed=False).reshape(-1, 2)
        simp_yx = np.stack([simp_xy[:, 1], simp_xy[:, 0]], axis=1).astype(np.float32)
        simp_yx[0] = np.array(super_coords[u], dtype=np.float32)
        simp_yx[-1] = np.array(super_coords[v], dtype=np.float32)

        diffs = np.diff(simp_yx.astype(np.float64), axis=0)
        len_m = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum() * gsd_m)
        if len_m < 2.0:
            continue

        ys_c = np.clip(np.round([pt[0] for pt in pts]).astype(int), 0, h - 1)
        xs_c = np.clip(np.round([pt[1] for pt in pts]).astype(int), 0, w - 1)
        width_m = float(np.mean(2.0 * edt[ys_c, xs_c]) * gsd_m)
        conf = float(np.mean(prob_map[ys_c, xs_c])) if prob_map is not None else 1.0

        polylines_yx.append(simp_yx)
        edge_records.append(
            {
                "edge_id": len(edge_records),
                "u": int(u),
                "v": int(v),
                "length_m": round(len_m, 2),
                "est_width_m": round(width_m, 2),
                "mean_conf": round(conf, 4),
                "num_vertices": int(len(simp_yx)),
                "raw_vertices": int(len(pts)),
            }
        )

    g_route = nx.Graph()
    super_to_rnode: Dict[int, int] = {}
    r_coords: List[Tuple[float, float]] = []

    def _get_rnode(sid: int) -> int:
        if sid not in super_to_rnode:
            rid = len(r_coords)
            super_to_rnode[sid] = rid
            y0, x0 = super_coords[sid]
            r_coords.append((float(y0), float(x0)))
            g_route.add_node(rid, pos=(float(y0), float(x0)))
        return super_to_rnode[sid]

    step_px = route_step_m / gsd_m
    for rec, poly in zip(edge_records, polylines_yx):
        u_rid = _get_rnode(rec["u"])
        v_rid = _get_rnode(rec["v"])
        chain_rids = [u_rid]

        for k in range(len(poly) - 1):
            p0 = poly[k]
            p1 = poly[k + 1]
            seg_len_px = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            n_sub = max(1, int(math.ceil(seg_len_px / step_px)))
            for s_idx in range(1, n_sub):
                alpha = s_idx / n_sub
                py = float(p0[0] + alpha * (p1[0] - p0[0]))
                px = float(p0[1] + alpha * (p1[1] - p0[1]))
                rid = len(r_coords)
                r_coords.append((py, px))
                g_route.add_node(rid, pos=(py, px))
                chain_rids.append(rid)
            if k < len(poly) - 2:
                rid = len(r_coords)
                r_coords.append((float(p1[0]), float(p1[1])))
                g_route.add_node(rid, pos=(float(p1[0]), float(p1[1])))
                chain_rids.append(rid)

        chain_rids.append(v_rid)
        for a, b in zip(chain_rids[:-1], chain_rids[1:]):
            if a == b:
                continue
            ya, xa = r_coords[a]
            yb, xb = r_coords[b]
            w_m = float(math.hypot(yb - ya, xb - xa) * gsd_m)
            if g_route.has_edge(a, b):
                if w_m < g_route[a][b]["weight"]:
                    g_route[a][b]["weight"] = w_m
            else:
                g_route.add_edge(a, b, weight=w_m)

    return {
        "skel": skel,
        "junctions_yx": true_juncs_yx,
        "junction_degrees": [int(active_deg[nid]) for nid in sorted(active_deg.keys()) if active_deg[nid] >= 3],
        "polylines_yx": polylines_yx,
        "edge_records": edge_records,
        "G_route": g_route,
        "route_coords_yx": np.array(r_coords, dtype=np.float32) if r_coords else np.zeros((0, 2), dtype=np.float32),
    }


def export_rfc7946_geojson(
    vec_net: Dict,
    out_path: Path,
    geotransform: Optional[Dict] = None,
    model_name: str = "topohgnet",
) -> None:
    """Writes simplified road centerlines and intersection nodes as RFC 7946 GeoJSON."""
    if geotransform is None:
        geotransform = {"crs": "EPSG:4326", "lon0": 0.0, "lat0": 0.0, "dlon_dx": 1e-5, "dlat_dy": -1e-5}

    lon0 = geotransform["lon0"]
    lat0 = geotransform["lat0"]
    dlon = geotransform["dlon_dx"]
    dlat = geotransform["dlat_dy"]

    def yx_to_lonlat(y: float, x: float) -> List[float]:
        return [round(lon0 + x * dlon, 7), round(lat0 + y * dlat, 7)]

    features = []
    for rec, poly in zip(vec_net["edge_records"], vec_net["polylines_yx"]):
        coords = [yx_to_lonlat(float(pt[0]), float(pt[1])) for pt in poly]
        if len(coords) < 2:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {"feature_type": "road_centerline", "model": model_name, **rec},
            }
        )

    juncs = vec_net["junctions_yx"]
    jdegs = vec_net.get("junction_degrees", [3] * len(juncs))
    for jid, (pt, deg_val) in enumerate(zip(juncs, jdegs)):
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": yx_to_lonlat(float(pt[0]), float(pt[1]))},
                "properties": {
                    "feature_type": "road_intersection",
                    "model": model_name,
                    "junction_id": jid,
                    "degree": int(deg_val),
                },
            }
        )

    fc = {
        "type": "FeatureCollection",
        "metadata": {
            "crs_epsg": 4326,
            "num_road_segments": len(vec_net["edge_records"]),
            "num_intersections": int(len(juncs)),
            "total_road_length_km": round(
                sum(r["length_m"] for r in vec_net["edge_records"]) / 1000.0, 3
            ),
        },
        "features": features,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fc, f, indent=2)


def compute_junction_metrics(
    gt_juncs: np.ndarray, pr_juncs: np.ndarray, match_tol_px: float = 10.0
) -> Tuple[int, int, int]:
    n_gt, n_pr = len(gt_juncs), len(pr_juncs)
    if n_gt == 0 or n_pr == 0:
        return 0, n_pr, n_gt

    dmat = np.hypot(
        gt_juncs[:, None, 0] - pr_juncs[None, :, 0],
        gt_juncs[:, None, 1] - pr_juncs[None, :, 1],
    )
    pairs = np.argwhere(dmat <= match_tol_px)
    if len(pairs) == 0:
        return 0, n_pr, n_gt

    order = np.argsort(dmat[pairs[:, 0], pairs[:, 1]])
    used_gt, used_pr = set(), set()
    tp = 0
    for idx in order:
        gi, pi = int(pairs[idx, 0]), int(pairs[idx, 1])
        if gi not in used_gt and pi not in used_pr:
            used_gt.add(gi)
            used_pr.add(pi)
            tp += 1
    return tp, n_pr - tp, n_gt - tp


def compute_vector_apls(
    gt_net: Dict, pr_net: Dict, snap_tol_m: float = 12.0, rng_seed: int = 42
) -> float:
    def _one_way(g_a: nx.Graph, c_a: np.ndarray, g_b: nx.Graph, c_b: np.ndarray, seed: int) -> float:
        if len(c_a) < 2:
            return 1.0
        if len(c_b) < 2:
            return 0.0
        tree_b = cKDTree(c_b)
        rng = np.random.default_rng(seed)
        degs = np.array([g_a.degree(i) for i in range(len(c_a))])
        keys = np.nonzero(degs != 2)[0]
        strided = np.arange(0, len(c_a), 6)
        cands = np.unique(np.concatenate([keys, strided]))
        if len(cands) > 80:
            cands = rng.choice(cands, size=80, replace=False)
        anchors = cands[: min(len(cands), 18)]
        errs = []
        for u in anchors:
            lens_a = nx.single_source_dijkstra_path_length(g_a, int(u), cutoff=450.0, weight="weight")
            tgts = [v for v, d in lens_a.items() if d >= 40.0 and v != int(u) and (v in cands)]
            if not tgts:
                continue
            if len(tgts) > 5:
                tgts = rng.choice(tgts, size=5, replace=False).tolist()
            du, ub = tree_b.query(c_a[int(u)])
            if du > snap_tol_m:
                errs.extend([1.0] * len(tgts))
                continue
            lens_b = nx.single_source_dijkstra_path_length(g_b, int(ub), cutoff=750.0, weight="weight")
            for v in tgts:
                la = lens_a[int(v)]
                dv, vb = tree_b.query(c_a[int(v)])
                if dv > snap_tol_m or int(vb) not in lens_b:
                    errs.append(1.0)
                else:
                    lb = lens_b[int(vb)]
                    errs.append(min(1.0, abs(la - lb) / max(la, 1e-4)))
        if not errs:
            dists, _ = tree_b.query(c_a[cands])
            return float((dists <= snap_tol_m).mean())
        return float(1.0 - np.mean(errs))

    s_g2p = _one_way(gt_net["G_route"], gt_net["route_coords_yx"], pr_net["G_route"], pr_net["route_coords_yx"], rng_seed)
    s_p2g = _one_way(pr_net["G_route"], pr_net["route_coords_yx"], gt_net["G_route"], gt_net["route_coords_yx"], rng_seed + 7)
    if s_g2p + s_p2g < 1e-8:
        return 0.0
    return 100.0 * (2.0 * s_g2p * s_p2g) / (s_g2p + s_p2g)


def sample_gt_od_pairs(
    gt_net: Dict,
    max_pairs: int = 80,
    min_dist_m: float = 500.0,
    max_dist_m: float = 2800.0,
    seed: int = 2026,
) -> List[Tuple[int, int, float]]:
    g = gt_net["G_route"]
    coords = gt_net["route_coords_yx"]
    if len(coords) < 10:
        return []
    rng = np.random.default_rng(seed)
    degs = np.array([g.degree(i) for i in range(len(coords))])
    nodes = np.nonzero(degs >= 2)[0]
    if len(nodes) < 4:
        return []

    anchors = rng.choice(nodes, size=min(len(nodes), 45), replace=False)
    candidates = []
    seen = set()
    for u in anchors:
        dists = nx.single_source_dijkstra_path_length(g, int(u), cutoff=max_dist_m, weight="weight")
        far = [
            (int(v), float(d))
            for v, d in dists.items()
            if min_dist_m <= d <= max_dist_m and int(v) != int(u)
        ]
        if not far:
            continue
        rng.shuffle(far)
        for v, d in far[:6]:
            key = (min(int(u), v), max(int(u), v))
            if key not in seen:
                seen.add(key)
                candidates.append((int(u), v, d))
    rng.shuffle(candidates)
    return candidates[:max_pairs]


def evaluate_od_routing(
    gt_net: Dict,
    pr_net: Dict,
    od_pairs: List[Tuple[int, int, float]],
    snap_tol_m: float = 12.0,
) -> List[Dict]:
    if not od_pairs:
        return []
    c_gt = gt_net["route_coords_yx"]
    c_pr = pr_net["route_coords_yx"]
    g_pr = pr_net["G_route"]

    if len(c_pr) < 2:
        return [
            {"gt_len_m": d, "reachable": False, "spl": 0.0, "rel_err": 1.0, "detour_err": None}
            for (_, _, d) in od_pairs
        ]

    tree_pr = cKDTree(c_pr)
    by_origin: Dict[int, List[Tuple[int, float]]] = {}
    for u, v, d in od_pairs:
        by_origin.setdefault(u, []).append((v, d))

    records = []
    for u, targets in by_origin.items():
        du, u_pr = tree_pr.query(c_gt[u])
        if du > snap_tol_m:
            for _, d in targets:
                records.append(
                    {"gt_len_m": d, "reachable": False, "spl": 0.0, "rel_err": 1.0, "detour_err": None}
                )
            continue
        dists_pr = nx.single_source_dijkstra_path_length(g_pr, int(u_pr), weight="weight")
        for v, l_gt in targets:
            dv, v_pr = tree_pr.query(c_gt[v])
            if dv > snap_tol_m or int(v_pr) not in dists_pr:
                records.append(
                    {"gt_len_m": l_gt, "reachable": False, "spl": 0.0, "rel_err": 1.0, "detour_err": None}
                )
            else:
                l_pr = float(dists_pr[int(v_pr)])
                records.append(
                    {
                        "gt_len_m": l_gt,
                        "reachable": True,
                        "spl": l_gt / max(l_gt, l_pr, 1e-4),
                        "rel_err": min(1.0, abs(l_pr - l_gt) / max(l_gt, 1e-4)),
                        "detour_err": abs(l_pr - l_gt) / max(l_gt, 1e-4),
                    }
                )
    return records


def evaluate_cross_seam_breaks(
    gt_net: Dict,
    pr_net: Dict,
    h_seams: List[int],
    v_seams: List[int],
    band_px: float = 16.0,
    snap_tol_m: float = 10.0,
) -> Tuple[int, int]:
    g_gt = gt_net["G_route"]
    c_gt = gt_net["route_coords_yx"]
    g_pr = pr_net["G_route"]
    c_pr = pr_net["route_coords_yx"]
    if len(c_gt) < 4:
        return 0, 0

    crossings = []
    for hs in h_seams:
        above = np.nonzero((c_gt[:, 0] >= hs - band_px) & (c_gt[:, 0] < hs - 4.0))[0]
        for a in above:
            d_local = nx.single_source_dijkstra_path_length(g_gt, int(a), cutoff=48.0, weight="weight")
            below = [
                int(b)
                for b, d in d_local.items()
                if hs + 4.0 < c_gt[int(b), 0] <= hs + band_px and d >= 10.0
            ]
            if below:
                b = below[0]
                crossings.append((int(a), b, float(d_local[b])))

    for vs in v_seams:
        left = np.nonzero((c_gt[:, 1] >= vs - band_px) & (c_gt[:, 1] < vs - 4.0))[0]
        for a in left:
            d_local = nx.single_source_dijkstra_path_length(g_gt, int(a), cutoff=48.0, weight="weight")
            right = [
                int(b)
                for b, d in d_local.items()
                if vs + 4.0 < c_gt[int(b), 1] <= vs + band_px and d >= 10.0
            ]
            if right:
                b = right[0]
                crossings.append((int(a), b, float(d_local[b])))

    if not crossings:
        return 0, 0
    if len(c_pr) < 2:
        return len(crossings), len(crossings)

    tree_pr = cKDTree(c_pr)
    broken = 0
    for a, b, l_gt in crossings:
        da, ap = tree_pr.query(c_gt[a])
        db, bp = tree_pr.query(c_gt[b])
        if da > snap_tol_m or db > snap_tol_m:
            broken += 1
            continue
        d_pr = nx.single_source_dijkstra_path_length(
            g_pr, int(ap), cutoff=max(90.0, 2.5 * l_gt), weight="weight"
        )
        if int(bp) not in d_pr:
            broken += 1
    return broken, len(crossings)

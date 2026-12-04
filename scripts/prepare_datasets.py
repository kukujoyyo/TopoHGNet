import argparse
import glob
import io
import json
import os
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image


def write_manifest(rows: List[Dict[str, str]], csv_path: Path, base_dir: Path) -> None:
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("split,image_path,mask_path,graph_path,domain\n")
        for r in rows:
            im_rel = os.path.relpath(r["image_path"], base_dir).replace("\\", "/")
            mk_rel = os.path.relpath(r["mask_path"], base_dir).replace("\\", "/")
            gr_rel = (
                os.path.relpath(r["graph_path"], base_dir).replace("\\", "/")
                if r.get("graph_path")
                else ""
            )
            dom = r.get("domain", "default")
            f.write(f"{r['split']},{im_rel},{mk_rel},{gr_rel},{dom}\n")


def prepare_massachusetts(root: Path) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    out_dir = root / "massachusetts"
    done_flag = out_dir / ".done"
    if done_flag.exists():
        print(f"[massachusetts] Found {done_flag}, skipping.")
        return

    print("[massachusetts] Downloading 1108/14/49 split...")
    api = HfApi()
    repo = "asolodin/massachusetts_roads_dataset"
    files = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")]

    split_map = {"train": "train", "validation": "val", "test": "test"}
    rows = []
    counters = {"train": 0, "val": 0, "test": 0}

    for sp_name in split_map.values():
        (out_dir / sp_name / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / sp_name / "masks").mkdir(parents=True, exist_ok=True)

    for rel_file in sorted(files):
        sp_key = os.path.basename(rel_file).split("-")[0]
        if sp_key not in split_map:
            continue
        sp_name = split_map[sp_key]
        local_pq = hf_hub_download(repo, rel_file, repo_type="dataset")
        pf = pq.ParquetFile(local_pq)

        def save_item(task):
            idx_str, im_bytes, lb_bytes, sp = task
            im_p = out_dir / sp / "images" / f"mass_{sp}_{idx_str}.jpg"
            mk_p = out_dir / sp / "masks" / f"mass_{sp}_{idx_str}.png"
            if not im_p.exists():
                Image.open(io.BytesIO(im_bytes)).convert("RGB").save(im_p, quality=95)
            if not mk_p.exists():
                lbl = np.array(Image.open(io.BytesIO(lb_bytes)).convert("L"))
                Image.fromarray(((lbl >= 128).astype(np.uint8)) * 255).save(mk_p)
            arr = np.array(Image.open(im_p))
            blank_ratio = float(((arr.max(axis=-1) < 5) | (arr.min(axis=-1) > 250)).mean())
            dom = "clean" if blank_ratio < 0.25 else "border_artifact"
            return {
                "split": sp,
                "image_path": str(im_p),
                "mask_path": str(mk_p),
                "graph_path": "",
                "domain": dom,
            }

        tasks = []
        for rg in range(pf.num_row_groups):
            tb = pf.read_row_group(rg)
            for im_d, lb_d in zip(tb["image"].to_pylist(), tb["label"].to_pylist()):
                c = counters[sp_name]
                counters[sp_name] += 1
                tasks.append((f"{c:04d}", im_d["bytes"], lb_d["bytes"], sp_name))

        with ThreadPoolExecutor(max_workers=8) as ex:
            rows.extend(ex.map(save_item, tasks))

    write_manifest(rows, out_dir / "manifest.csv", out_dir)
    done_flag.write_text(json.dumps(counters))
    print(f"[massachusetts] Prepared {counters}")


def prepare_deepglobe(root: Path) -> None:
    from huggingface_hub import hf_hub_download

    out_dir = root / "deepglobe"
    done_flag = out_dir / ".done"
    if done_flag.exists():
        print(f"[deepglobe] Found {done_flag}, skipping.")
        return

    print("[deepglobe] Downloading archive...")
    zip_path = hf_hub_download("k4nnguyen/deepglobe-roads", "datasetdg.zip", repo_type="dataset")
    raw_dir = out_dir / "raw"
    if not (raw_dir / ".extracted").exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
        (raw_dir / ".extracted").write_text("ok")

    all_files = [
        Path(p) for p in glob.glob(str(raw_dir / "**" / "*.*"), recursive=True) if Path(p).is_file()
    ]
    img_files = [
        p
        for p in all_files
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif")
        and "mask" not in p.name.lower()
        and "masks" not in [pt.lower() for pt in p.parts]
    ]
    mask_files = [
        p
        for p in all_files
        if p.suffix.lower() in (".png", ".jpg", ".tif")
        and ("mask" in p.name.lower() or "masks" in [pt.lower() for pt in p.parts])
    ]

    def _stem_id(p: Path) -> str:
        s = p.stem.lower()
        for suf in ("_sat", "_mask", "_img", "_label", "_gt"):
            if s.endswith(suf):
                return s[: -len(suf)]
        return s

    mask_by_key = {}
    for mp in mask_files:
        is_eval = "eval" in [pt.lower() for pt in mp.parts]
        mask_by_key[(is_eval, _stem_id(mp))] = mp

    train_pool, test_pool = [], []
    for ip in sorted(img_files):
        is_eval = "eval" in [pt.lower() for pt in ip.parts]
        mp = mask_by_key.get((is_eval, _stem_id(ip))) or mask_by_key.get((not is_eval, _stem_id(ip)))
        if mp is None:
            continue
        if is_eval:
            test_pool.append((str(ip), str(mp)))
        else:
            train_pool.append((str(ip), str(mp)))

    rng = random.Random(42)
    rng.shuffle(train_pool)
    if len(test_pool) == 0:
        n_total = len(train_pool)
        n_test = int(0.2 * n_total)
        n_val = int(0.1 * n_total)
        test_pool = train_pool[:n_test]
        val_pool = train_pool[n_test : n_test + n_val]
        tr_pool = train_pool[n_test + n_val :]
    else:
        n_val = min(500, max(200, int(0.1 * len(train_pool))))
        val_pool = train_pool[:n_val]
        tr_pool = train_pool[n_val:]

    rows = []
    for sp, pool in (("train", tr_pool), ("val", val_pool), ("test", test_pool)):
        for ip, mp in pool:
            rows.append(
                {
                    "split": sp,
                    "image_path": ip,
                    "mask_path": mp,
                    "graph_path": "",
                    "domain": "deepglobe",
                }
            )

    counts = {"train": len(tr_pool), "val": len(val_pool), "test": len(test_pool)}
    write_manifest(rows, out_dir / "manifest.csv", out_dir)
    done_flag.write_text(json.dumps(counts))
    print(f"[deepglobe] Prepared {counts}")


def _rasterize_spacenet_mask(h: int, w: int, prim_types, prim_coords, line_width: int = 9):
    mask = np.zeros((h, w), dtype=np.uint8)
    edges = []
    for t, c in zip(prim_types, prim_coords):
        x1, y1, x2, y2 = float(c[0]), float(c[1]), float(c[2]), float(c[3])
        if t == 1:
            cx, cy = float(c[4]), float(c[5])
            ts = np.linspace(0.0, 1.0, 9)
            xs = (1 - ts) ** 2 * x1 + 2 * (1 - ts) * ts * cx + ts**2 * x2
            ys = (1 - ts) ** 2 * y1 + 2 * (1 - ts) * ts * cy + ts**2 * y2
            pts = np.stack([xs * w, ys * h], axis=-1).astype(np.int32)
            cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=line_width, lineType=cv2.LINE_AA)
            for k in range(len(ts) - 1):
                edges.append([float(xs[k] * w), float(ys[k] * h), float(xs[k + 1] * w), float(ys[k + 1] * h)])
        else:
            p1 = (int(round(x1 * w)), int(round(y1 * h)))
            p2 = (int(round(x2 * w)), int(round(y2 * h)))
            cv2.line(mask, p1, p2, color=255, thickness=line_width, lineType=cv2.LINE_AA)
            edges.append([x1 * w, y1 * h, x2 * w, y2 * h])
    return ((mask >= 128).astype(np.uint8)) * 255, edges


def _parse_city(file_id: str) -> str:
    fid = file_id.lower()
    for city in ("vegas", "paris", "shanghai", "khartoum"):
        if city in fid:
            return city.capitalize()
    return "Other"


def prepare_spacenet(root: Path) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    out_dir = root / "spacenet"
    done_flag = out_dir / ".done"
    if done_flag.exists():
        print(f"[spacenet] Found {done_flag}, skipping.")
        return

    print("[spacenet] Downloading and rasterizing multi-city tiles...")
    api = HfApi()
    repo = "micahter/spacenet-road-dataset"
    files = sorted([f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")])

    for sub in ("images", "masks", "graphs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    all_items = []
    for rel_file in files:
        local_pq = hf_hub_download(repo, rel_file, repo_type="dataset")
        pf = pq.ParquetFile(local_pq)

        def proc_row(task):
            fid, im_bytes, pt, pc = task
            city = _parse_city(fid)
            im_p = out_dir / "images" / f"{fid}.jpg"
            mk_p = out_dir / "masks" / f"{fid}.png"
            gr_p = out_dir / "graphs" / f"{fid}.json"
            if not (im_p.exists() and mk_p.exists() and gr_p.exists()):
                img = Image.open(io.BytesIO(im_bytes)).convert("RGB")
                w, h = img.size
                img.save(im_p, quality=95)
                mask, edges = _rasterize_spacenet_mask(h, w, pt, pc, line_width=9)
                Image.fromarray(mask).save(mk_p)
                with open(gr_p, "w", encoding="utf-8") as gf:
                    json.dump({"H": h, "W": w, "city": city, "edges": edges}, gf)
            return {
                "file_id": fid,
                "image_path": str(im_p),
                "mask_path": str(mk_p),
                "graph_path": str(gr_p),
                "domain": city,
            }

        tasks = []
        for rg in range(pf.num_row_groups):
            tb = pf.read_row_group(rg)
            for fid, im_d, pt, pc in zip(
                tb["file_id"].to_pylist(),
                tb["image"].to_pylist(),
                tb["primitive_types"].to_pylist(),
                tb["primitive_coords"].to_pylist(),
            ):
                tasks.append((fid, im_d["bytes"], pt, pc))

        with ThreadPoolExecutor(max_workers=8) as ex:
            all_items.extend(ex.map(proc_row, tasks))

    by_city: Dict[str, List[Dict]] = {}
    for it in sorted(all_items, key=lambda x: x["file_id"]):
        by_city.setdefault(it["domain"], []).append(it)

    rng = random.Random(42)
    rows = []
    counts = {"train": 0, "val": 0, "test": 0, "cities": {}}
    for city, items in sorted(by_city.items()):
        rng.shuffle(items)
        n = len(items)
        n_test = int(round(0.20 * n))
        n_val = int(round(0.10 * n))
        for idx, it in enumerate(items):
            if idx < n_test:
                sp = "test"
            elif idx < n_test + n_val:
                sp = "val"
            else:
                sp = "train"
            it["split"] = sp
            rows.append(it)
            counts[sp] += 1
            counts["cities"][city] = counts["cities"].get(city, 0) + 1

    write_manifest(rows, out_dir / "manifest.csv", out_dir)
    done_flag.write_text(json.dumps(counts))
    print(f"[spacenet] Prepared {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare road extraction benchmarks.")
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["massachusetts", "deepglobe", "spacenet"],
        choices=["massachusetts", "deepglobe", "spacenet"],
    )
    args = parser.parse_args()

    root = Path(args.data_root)
    root.mkdir(parents=True, exist_ok=True)

    if "massachusetts" in args.datasets:
        prepare_massachusetts(root)
    if "deepglobe" in args.datasets:
        prepare_deepglobe(root)
    if "spacenet" in args.datasets:
        prepare_spacenet(root)


if __name__ == "__main__":
    main()

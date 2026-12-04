import csv
import queue
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

_RAW_BYTES_CACHE: Dict[str, bytes] = {}
_CACHE_LOCK = threading.Lock()
_MAX_CACHE_FILES = 9500


def clear_byte_cache() -> None:
    with _CACHE_LOCK:
        _RAW_BYTES_CACHE.clear()


def _read_bytes(path: str) -> bytes:
    buf = _RAW_BYTES_CACHE.get(path)
    if buf is not None:
        return buf
    with open(path, "rb") as f:
        buf = f.read()
    if len(_RAW_BYTES_CACHE) < _MAX_CACHE_FILES:
        with _CACHE_LOCK:
            if len(_RAW_BYTES_CACHE) < _MAX_CACHE_FILES:
                _RAW_BYTES_CACHE[path] = buf
    return buf


def read_manifest(
    manifest_csv: Path,
    split: str,
    domains: Optional[List[str]] = None,
    exclude_domains: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    base_dir = manifest_csv.parent
    rows = []
    with open(manifest_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            dom = row.get("domain", "default")
            if domains is not None and dom not in domains:
                continue
            if exclude_domains is not None and dom in exclude_domains:
                continue
            # Resolve relative paths against the manifest directory if needed
            for key in ("image_path", "mask_path", "graph_path"):
                val = row.get(key, "")
                if val and not Path(val).is_absolute():
                    row[key] = str((base_dir / val).resolve())
            rows.append(row)
    return rows


class RoadDataset(Dataset):
    def __init__(
        self,
        manifest_csv: str,
        split: str = "train",
        crop_size: int = 512,
        domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        max_samples: Optional[int] = None,
        occlusion_ratio: float = 0.0,
        seed: int = 42,
    ):
        super().__init__()
        self.manifest_csv = Path(manifest_csv)
        self.split = split
        self.crop_size = crop_size
        self.occlusion_ratio = occlusion_ratio
        self.seed = seed

        items = read_manifest(
            self.manifest_csv,
            split=split,
            domains=domains,
            exclude_domains=exclude_domains,
        )
        if max_samples is not None and len(items) > max_samples:
            rng = random.Random(seed)
            items = rng.sample(items, max_samples)
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    @staticmethod
    def _load_pair(im_path: str, mk_path: str) -> Tuple[np.ndarray, np.ndarray]:
        im_buf = np.frombuffer(_read_bytes(im_path), dtype=np.uint8)
        bgr = cv2.imdecode(im_buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to decode image: {im_path}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        mk_buf = np.frombuffer(_read_bytes(mk_path), dtype=np.uint8)
        mk_raw = cv2.imdecode(mk_buf, cv2.IMREAD_GRAYSCALE)
        if mk_raw is None:
            raise FileNotFoundError(f"Failed to decode mask: {mk_path}")
        mask = (mk_raw >= 128).astype(np.uint8)
        return img, mask

    def _road_aware_crop(
        self, img: np.ndarray, mask: np.ndarray, rng: random.Random
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = mask.shape
        cs = self.crop_size
        if h <= cs or w <= cs:
            pad_h = max(0, cs - h)
            pad_w = max(0, cs - w)
            if pad_h > 0 or pad_w > 0:
                img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            h, w = mask.shape

        if rng.random() < 0.45:
            scale = rng.uniform(0.85, 1.15)
            sc_size = int(round(cs / scale))
            if sc_size <= min(h, w):
                y0, x0 = self._sample_origin(mask, h, w, sc_size, rng)
                img_c = cv2.resize(
                    img[y0 : y0 + sc_size, x0 : x0 + sc_size],
                    (cs, cs),
                    interpolation=cv2.INTER_LINEAR,
                )
                mk_c = cv2.resize(
                    mask[y0 : y0 + sc_size, x0 : x0 + sc_size],
                    (cs, cs),
                    interpolation=cv2.INTER_NEAREST,
                )
                return img_c, mk_c

        y0, x0 = self._sample_origin(mask, h, w, cs, rng)
        return img[y0 : y0 + cs, x0 : x0 + cs], mask[y0 : y0 + cs, x0 : x0 + cs]

    @staticmethod
    def _sample_origin(
        mask: np.ndarray, h: int, w: int, cs: int, rng: random.Random
    ) -> Tuple[int, int]:
        if h == cs and w == cs:
            return 0, 0
        if rng.random() < 0.65:
            ys, xs = np.nonzero(mask[::8, ::8])
            if len(ys) > 0:
                idx = rng.randrange(len(ys))
                cy, cx = int(ys[idx] * 8), int(xs[idx] * 8)
                y0 = min(max(0, cy - rng.randint(cs // 4, 3 * cs // 4)), h - cs)
                x0 = min(max(0, cx - rng.randint(cs // 4, 3 * cs // 4)), w - cs)
                return y0, x0
        return rng.randint(0, h - cs), rng.randint(0, w - cs)

    @staticmethod
    def _augment(
        img: np.ndarray, mask: np.ndarray, rng: random.Random
    ) -> Tuple[np.ndarray, np.ndarray]:
        if rng.random() < 0.5:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)
        if rng.random() < 0.5:
            img = cv2.flip(img, 0)
            mask = cv2.flip(mask, 0)
        k = rng.randint(0, 3)
        if k > 0:
            img = np.rot90(img, k)
            mask = np.rot90(mask, k)
        if rng.random() < 0.5:
            alpha = rng.uniform(0.85, 1.15)
            beta = rng.uniform(-18.0, 18.0)
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        return np.ascontiguousarray(img), np.ascontiguousarray(mask)

    @staticmethod
    def inject_road_occlusions(
        img: np.ndarray, mask: np.ndarray, ratio: float, rng_seed: int
    ) -> np.ndarray:
        if ratio <= 0.0:
            return img
        out = img.copy()
        ys, xs = np.nonzero(mask)
        if len(ys) < 50:
            return out

        rng = np.random.default_rng(rng_seed)
        h, w, _ = out.shape
        num_patches = max(1, int(round(ratio * 24)))
        for p_idx in range(num_patches):
            pick = int(rng.integers(0, len(ys)))
            cy, cx = int(ys[pick]), int(xs[pick])
            ph = int(rng.integers(24, 68))
            pw = int(rng.integers(24, 68))
            y1, y2 = max(0, cy - ph // 2), min(h, cy + ph // 2)
            x1, x2 = max(0, cx - pw // 2), min(w, cx + pw // 2)
            if p_idx % 2 == 0:
                patch = out[y1:y2, x1:x2].astype(np.float32)
                patch[:, :, 0] *= 0.15
                patch[:, :, 1] *= 0.17
                patch[:, :, 2] *= 0.22
                out[y1:y2, x1:x2] = np.clip(patch, 0, 255).astype(np.uint8)
            else:
                noise = rng.normal(0.0, 12.0, size=(y2 - y1, x2 - x1, 3))
                canopy = np.array([34.0, 58.0, 28.0], dtype=np.float32) + noise
                out[y1:y2, x1:x2] = np.clip(canopy, 0, 255).astype(np.uint8)
        return out

    def __getitem__(self, index: int) -> Dict:
        item = self.items[index]
        img, mask = self._load_pair(item["image_path"], item["mask_path"])

        if self.split == "train":
            rng = random.Random()
            img, mask = self._road_aware_crop(img, mask, rng)
            img, mask = self._augment(img, mask, rng)
        elif self.occlusion_ratio > 0.0:
            img = self.inject_road_occlusions(
                img, mask, self.occlusion_ratio, rng_seed=self.seed + index
            )

        img_f = (img.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)
        img_f = (img_f - IMAGENET_MEAN) / IMAGENET_STD
        mask_f = mask.astype(np.float32)[None, :, :]

        return {
            "image": torch.from_numpy(img_f),
            "mask": torch.from_numpy(mask_f),
            "name": Path(item["image_path"]).stem,
            "domain": item.get("domain", "default"),
            "image_path": item["image_path"],
            "mask_path": item["mask_path"],
        }


# Backwards-compatible alias
RoadExtractionDataset = RoadDataset


class ThreadedPrefetchLoader:
    """Thread-pool prefetch loader using OpenCV's GIL-free decoding."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 16,
        shuffle: bool = True,
        drop_last: bool = True,
        num_threads: int = 8,
        prefetch_batches: int = 4,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.num_threads = max(1, num_threads)
        self.prefetch_batches = prefetch_batches
        self._pin = torch.cuda.is_available()

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def _collate(self, samples: List[Dict]) -> Dict:
        imgs = torch.stack([s["image"] for s in samples], dim=0)
        masks = torch.stack([s["mask"] for s in samples], dim=0)
        if self._pin:
            imgs = imgs.pin_memory()
            masks = masks.pin_memory()
        return {
            "image": imgs,
            "mask": masks,
            "name": [s["name"] for s in samples],
            "domain": [s["domain"] for s in samples],
            "image_path": [s["image_path"] for s in samples],
            "mask_path": [s["mask_path"] for s in samples],
        }

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)

        batches = []
        for start in range(0, len(indices), self.batch_size):
            chunk = indices[start : start + self.batch_size]
            if len(chunk) < self.batch_size and self.drop_last:
                continue
            batches.append(chunk)

        q = queue.Queue(maxsize=self.prefetch_batches)
        stop_event = threading.Event()

        def _worker():
            try:
                with ThreadPoolExecutor(max_workers=self.num_threads) as pool:
                    pending = []
                    for chunk in batches:
                        if stop_event.is_set():
                            break
                        pending.append([pool.submit(self.dataset.__getitem__, idx) for idx in chunk])
                        if len(pending) >= self.prefetch_batches + 2:
                            done = pending.pop(0)
                            q.put(self._collate([f.result() for f in done]))
                    for done in pending:
                        if stop_event.is_set():
                            break
                        q.put(self._collate([f.result() for f in done]))
            except Exception as exc:
                q.put(exc)
            finally:
                q.put(None)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop_event.set()


def build_dataloaders(
    dataset_root: str,
    dataset_name: str,
    batch_size: int = 16,
    crop_size: int = 512,
    num_workers: int = 8,
    train_domains: Optional[List[str]] = None,
    test_domains: Optional[List[str]] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
):
    manifest = Path(dataset_root) / dataset_name / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(
            f"Manifest not found at {manifest}. Run scripts/prepare_datasets.py first."
        )

    train_ds = RoadDataset(
        str(manifest),
        split="train",
        crop_size=crop_size,
        domains=train_domains,
        max_samples=max_train_samples,
    )
    val_ds = RoadDataset(
        str(manifest),
        split="val",
        crop_size=crop_size,
        domains=test_domains,
        max_samples=max_val_samples,
    )
    test_ds = RoadDataset(
        str(manifest),
        split="test",
        crop_size=crop_size,
        domains=test_domains,
    )

    if num_workers > 0:
        train_loader = ThreadedPrefetchLoader(
            train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_threads=num_workers
        )
        val_loader = ThreadedPrefetchLoader(
            val_ds, batch_size=1, shuffle=False, drop_last=False, num_threads=min(4, num_workers)
        )
        test_loader = ThreadedPrefetchLoader(
            test_ds, batch_size=1, shuffle=False, drop_last=False, num_threads=min(4, num_workers)
        )
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    return train_loader, val_loader, test_loader

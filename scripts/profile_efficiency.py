import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from topohgnet.engine import benchmark_runtime_and_vram
from topohgnet.models import MODEL_REGISTRY, build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Params, FLOPs, VRAM, and latency.")
    parser.add_argument("--models", type=str, nargs="+", default=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--resolutions", type=int, nargs="+", default=[512, 768, 1024, 1500, 2048])
    parser.add_argument("--output", type=str, default="./outputs/efficiency_scaling.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for VRAM and latency benchmarking.")

    results = {"models": {}, "fp16_and_cpu_512": {}}
    res_tuple = tuple(args.resolutions)

    for name in args.models:
        print(f"Profiling {name} across {res_tuple}...")
        results["models"][name] = benchmark_runtime_and_vram(
            lambda n=name: build_model(n), resolutions=res_tuple
        )

        device = torch.device("cuda:0")
        m_gpu = build_model(name).to(device).eval()
        xg = torch.randn(1, 3, 512, 512, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
            for _ in range(5):
                _ = m_gpu(xg)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(25):
                _ = m_gpu(xg)
            torch.cuda.synchronize()
            fp16_ms = ((time.perf_counter() - t0) / 25.0) * 1000.0
        del m_gpu, xg
        gc.collect()
        torch.cuda.empty_cache()

        torch.set_num_threads(4)
        m_cpu = build_model(name).cpu().eval()
        xc = torch.randn(1, 3, 512, 512)
        with torch.no_grad():
            _ = m_cpu(xc)
            t0 = time.perf_counter()
            for _ in range(4):
                _ = m_cpu(xc)
            cpu_ms = ((time.perf_counter() - t0) / 4.0) * 1000.0
        del m_cpu, xc

        results["fp16_and_cpu_512"][name] = {
            "gpu_fp16_ms": round(fp16_ms, 2),
            "gpu_fp16_fps": round(1000.0 / fp16_ms, 2),
            "cpu_4thread_ms": round(cpu_ms, 1),
            "cpu_4thread_fps": round(1000.0 / cpu_ms, 2),
        }
        print(
            f"  {name}: Params={results['models'][name]['params_m']}M  "
            f"FLOPs={results['models'][name]['flops_512_g']}G  "
            f"FP16={fp16_ms:.2f}ms ({1000.0 / fp16_ms:.1f} FPS)"
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

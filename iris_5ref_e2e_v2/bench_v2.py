import asyncio
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

COMMITS = {
    "before": "6f42dd43be43301e83953692e9cd85633287c3e5",
    "after": "b86b14eefb17d3392a451bd360e103490d3a12ce",
}


class GpuMemMonitor:
    """Poll total device used memory (MiB) at ~15ms intervals via NVML."""

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline_mib: float = 0.0
        self.peak_mib: float = 0.0
        self._nvml = None
        self._handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        except Exception:
            self._nvml = None

    def _read_mib(self) -> float:
        if self._nvml is not None and self._handle is not None:
            return self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used / (1024.0 * 1024.0)
        import torch

        free, total = torch.cuda.mem_get_info(self.device_index)
        return (total - free) / (1024.0 * 1024.0)

    def start(self) -> None:
        self._stop.clear()
        val = self._read_mib()
        self.baseline_mib = val
        self.peak_mib = val

        def _loop() -> None:
            while not self._stop.is_set():
                cur = self._read_mib()
                if cur > self.peak_mib:
                    self.peak_mib = cur
                self._stop.wait(0.015)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> tuple[float, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        cur = self._read_mib()
        if cur > self.peak_mib:
            self.peak_mib = cur
        return round(self.baseline_mib, 2), round(self.peak_mib, 2)


def save_mp4(clip_fchw: np.ndarray, out_path: Path, fps: int = 16) -> str:
    """Save [F, 3, H, W] float32 in [0, 1] as H.264 MP4 and return SHA-256."""
    frames_u8 = np.clip(np.rint(clip_fchw.transpose(0, 2, 3, 1) * 255.0), 0, 255).astype(np.uint8)
    f_cnt, h, w, _ = frames_u8.shape
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.run(cmd, input=frames_u8.tobytes(), check=True)
    assert proc.returncode == 0 and out_path.is_file()
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


async def main(version: str, backend: str, tag: str) -> None:
    import torch
    import vllm_omni
    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    root = Path.cwd()
    src = Path(vllm_omni.__file__).resolve().parent
    assert src == root / version / "vllm_omni", src
    pipeline_sha = hashlib.sha256((src / "diffusion/models/abot_world/pipeline_abot_world.py").read_bytes()).hexdigest()

    scene = "9810c7b50f90eb92"
    ex = root / "upstream/examples"
    image = ex / "first_frames" / f"{scene}.png"
    refs = [ex / "references" / scene / f"{v}.jpg" for v in ["head", "front", "left", "right", "back"]]
    assert all(p.is_file() for p in [image, *refs])
    input_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [image, *refs]}

    out_dir = root / "results_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{tag}.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    monitor = GpuMemMonitor(0)
    engine = AsyncOmni(
        model="/workspace/iris",
        model_class_name="ABotWorldCausalPipeline",
        enforce_eager=True,
        tensor_parallel_size=1,
        max_num_seqs=1,
        model_config={
            "abot_vae": backend,
            "ar_diffusion_height": 704,
            "ar_diffusion_width": 1280,
            "ar_diffusion_kv_config": {"gpu_memory_fraction": 0.15, "warmup_cudagraph": False},
        },
    )
    try:
        count = {5: 0, 0: 0}
        # 1 warmup + 5 measured for 5-ref; 1 warmup + 3 measured for 0-ref (interleaved).
        for n in [5, 0, 5, 0, 5, 0, 5, 0, 5, 5]:
            rep = count[n]
            count[n] += 1
            mmd: dict = {"image": str(image)}
            if n:
                mmd["reference_images"] = [str(p) for p in refs]
            prompt = {"prompt": "A hiker follows a trail through a redwood forest.", "multi_modal_data": mmd}
            params = OmniDiffusionSamplingParams(
                height=704,
                width=1280,
                num_frames=25,
                num_inference_steps=4,
                max_sequence_length=512,
                seed=42,
                output_type="pt",
                extra_args={"flow_shift": 5.0},
            )
            clip = None
            monitor.start()
            t0 = time.perf_counter()
            async for o in engine.generate(prompt, params, request_id=f"{tag}-{n}-{rep}"):
                if o.error:
                    raise RuntimeError(o.error)
                v = o.images if o.images else o.multimodal_output.get("video")
                if v is None:
                    continue
                assert clip is None
                if isinstance(v, list):
                    assert len(v) == 1
                    v = v[0]
                clip = v.cpu()
            elapsed = time.perf_counter() - t0
            base_mib, peak_mib = monitor.stop()

            assert clip is not None
            if clip.ndim == 5:
                assert clip.size(0) == 1
                clip = clip[0]
            if clip.size(0) == 3:
                clip = clip.permute(1, 0, 2, 3)
            clip = clip.contiguous()
            assert tuple(clip.shape) == (25, 3, 704, 1280), clip.shape
            assert torch.isfinite(clip).all() and 0 <= clip.min() and clip.max() <= 1 and clip.std() > 0
            digest = hashlib.sha256(clip.view(torch.uint8).numpy()).hexdigest()

            mp4_name = None
            mp4_sha = None
            if n == 5 and rep == 1:
                mp4_name = f"{version}_{backend}_5ref.mp4"
                mp4_sha = save_mp4(clip.float().numpy(), out_dir / mp4_name, fps=16)

            row = {
                "version": version,
                "commit_sha": COMMITS[version],
                "backend": backend,
                "tag": tag,
                "pipeline_sha256": pipeline_sha,
                "scene": scene,
                "input_hashes": input_hashes if n == 5 else {image.name: input_hashes[image.name]},
                "nref": n,
                "rep": rep,
                "warmup": rep == 0,
                "seconds": round(elapsed, 6),
                "baseline_gpu_mem_mib": base_mib,
                "peak_gpu_mem_mib": peak_mib,
                "delta_gpu_mem_mib": round(peak_mib - base_mib, 2),
                "tensor_sha256": digest,
                "shape": list(clip.shape),
                "dtype": str(clip.dtype),
                "mean": round(clip.mean().item(), 6),
                "std": round(clip.std().item(), 6),
                "mp4": mp4_name,
                "mp4_sha256": mp4_sha,
            }
            with jsonl_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            del clip, o, v
        print(f"DONE {tag}", flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))

"""Comprehensive live MiniCPM-o 5.5 Thinker duplex P01 profiling workload."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

from PIL import Image
from vllm_omni.clients.inline_duplex import InlineDuplexClient
from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config
from vllm_omni.entrypoints.duplex_omni import DuplexOmni


def make_pcm16_1s(freq_hz: float = 0.0, amplitude: float = 0.0) -> bytes:
    sr = 16000
    if amplitude <= 0:
        return b"\x00\x00" * sr
    samples = [int(amplitude * 32767 * math.sin(2.0 * math.pi * freq_hz * i / sr)) for i in range(sr)]
    return struct.pack(f"<{sr}h", *samples)


def make_jpeg_b64(width: int, height: int, seed_val: int) -> str:
    img = Image.new("RGB", (width, height), ((seed_val * 37) % 255, (seed_val * 71) % 255, (seed_val * 113) % 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def run_duplex_session(
    omni: DuplexOmni,
    model_path: str,
    *,
    plan: list[dict],
    session_idx: int,
    stagger_s: float = 0.0,
) -> dict:
    if stagger_s > 0:
        await asyncio.sleep(stagger_s)
    cfg = create_duplex_session_config(modalities=("text",))
    pcm_silent = make_pcm16_1s(0.0, 0.0)
    pcm_tone = make_pcm16_1s(320.0 + 30 * session_idx, 0.08)

    event_types: dict[str, int] = {}
    unit_done_event = asyncio.Event()
    text_chunks: list[str] = []
    unit_latencies_ms: list[float] = []

    t_start = time.perf_counter()
    async with InlineDuplexClient(omni, model=model_path, config=cfg, handshake_timeout_s=120.0) as client:

        async def consumer() -> None:
            async for ev in client.events():
                et = getattr(ev, "type", type(ev).__name__)
                event_types[et] = event_types.get(et, 0) + 1
                if et in ("input_audio_buffer.unit_done", "duplex.listen", "response.done"):
                    unit_done_event.set()
                delta = getattr(ev, "delta", None)
                if isinstance(delta, str) and "text" in et:
                    text_chunks.append(delta)

        task = asyncio.create_task(consumer())
        try:
            for step_i, item in enumerate(plan):
                unit_done_event.clear()
                t0 = time.perf_counter()
                kind = item["kind"]
                if kind == "audio":
                    pcm = pcm_tone if item.get("tone") else pcm_silent
                    frames = [
                        make_jpeg_b64(w, h, session_idx * 1000 + step_i * 10 + fi)
                        for fi, (w, h) in enumerate(item.get("frames", []))
                    ]
                    await client.append_audio(pcm, video_frames=frames or None)
                elif kind == "text":
                    await client.append_text(item["text"], force_listen=item.get("force_listen", False))
                try:
                    await asyncio.wait_for(unit_done_event.wait(), timeout=5.0)
                except TimeoutError:
                    pass
                unit_latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
            await client.commit()
            await asyncio.sleep(0.4)
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    return {
        "session_idx": session_idx,
        "steps": len(plan),
        "event_types": event_types,
        "text_preview": "".join(text_chunks)[:120],
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "unit_latencies_ms": unit_latencies_ms,
    }


async def main() -> None:
    model_path = sys.argv[1]
    deploy_cfg = sys.argv[2]
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_file = out_dir / "prefill_stats_live.json"
    events_file = out_dir / "prefill_events.jsonl"
    os.environ["VLLM_OMNI_P01_STATS_FILE"] = str(stats_file)
    os.environ["VLLM_OMNI_P01_EVENTS_FILE"] = str(events_file)

    t0 = time.perf_counter()
    omni = DuplexOmni(
        model=model_path,
        trust_remote_code=True,
        deploy_config=deploy_cfg,
        init_timeout=1800,
    )
    init_s = round(time.perf_counter() - t0, 2)
    t_ready = time.time()
    print(f"DuplexOmni ready in {init_s}s (t_ready={t_ready:.3f})", flush=True)

    results: dict = {"init_s": init_s, "t_ready": t_ready, "scenarios": {}}
    try:
        print("=== S1: Long 16-unit AV 448x448 (>1300 tokens) ===", flush=True)
        plan_s1 = [{"kind": "audio", "frames": [(448, 448)], "tone": (i % 4 == 1)} for i in range(16)]
        results["scenarios"]["s1_long_av448"] = await run_duplex_session(omni, model_path, plan=plan_s1, session_idx=1)

        print("=== S2: Multi-res + multi-frame (>256 tok) + spoken text ===", flush=True)
        plan_s2 = (
            [{"kind": "audio", "frames": [(448, 448)]} for _ in range(4)]
            + [{"kind": "audio", "frames": [(1280, 720)]} for _ in range(4)]
            + [{"kind": "audio", "frames": [(640, 480)]} for _ in range(4)]
            + [{"kind": "audio", "frames": [(448, 448)] * 4} for _ in range(4)]
            + [{"kind": "text", "text": "Explain how rain forms in one short sentence."}]
        )
        results["scenarios"]["s2_multires_multiframe_text"] = await run_duplex_session(
            omni, model_path, plan=plan_s2, session_idx=2
        )

        print("=== S3: 8 concurrent mixed sessions (Audio / AV448 / AV720 / Text) ===", flush=True)
        tasks = []
        for si in range(8):
            if si % 4 == 0:
                p = [{"kind": "audio"} for _ in range(8)]
            elif si % 4 == 1:
                p = [{"kind": "audio", "frames": [(448, 448)]} for _ in range(8)]
            elif si % 4 == 2:
                p = [{"kind": "audio", "frames": [(1280, 720)]} for _ in range(8)]
            else:
                p = [{"kind": "audio", "frames": [(448, 448)]} for _ in range(3)] + [
                    {"kind": "text", "text": "Count from 1 to 5 briefly."}
                ] + [{"kind": "audio", "frames": [(448, 448)]} for _ in range(4)]
            tasks.append(run_duplex_session(omni, model_path, plan=p, session_idx=10 + si, stagger_s=0.03 * si))
        results["scenarios"]["s3_8sess_mixed"] = await asyncio.gather(*tasks)

        if stats_file.exists():
            results["final_stats"] = json.loads(stats_file.read_text())
    finally:
        omni.shutdown()

    (out_dir / "p01_full_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("DONE S1-S3", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

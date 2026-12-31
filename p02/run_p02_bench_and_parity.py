"""P02 before/after latency, CUDA graph memory, and two-append state parity benchmark."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image
from vllm_omni.clients.duplex import audio_data_url
from vllm_omni.clients.inline_duplex import InlineDuplexClient
from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config
from vllm_omni.entrypoints.duplex_omni import DuplexOmni

REALISTIC_TOOLS = [
    {
        "type": "function",
        "name": "get_weather",
        "description": "Get current weather and short forecast for a given city or geographic coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name or lat,lon coordinates"},
                "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    },
    {
        "type": "function",
        "name": "search_web",
        "description": "Search the web for up-to-date facts, news, or documentation.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string"},
                "top_k": {"type": "integer", "description": "Maximum number of results to return"},
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "set_reminder",
        "description": "Schedule a timed reminder with a title and trigger offset.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "delay_minutes": {"type": "integer"},
            },
            "required": ["title", "delay_minutes"],
        },
    },
    {
        "type": "function",
        "name": "control_device",
        "description": "Control a smart home device state such as lights, thermostat, or media playback.",
        "parameters": {
            "type": "object",
            "properties": {
                "device_id": {"type": "string"},
                "action": {"type": "string", "enum": ["on", "off", "set_level"]},
                "value": {"type": "number"},
            },
            "required": ["device_id", "action"],
        },
    },
]

DEFAULT_INSTRUCTIONS = (
    "You are a helpful real-time multimodal voice and video assistant. "
    "Listen carefully to the user's speech and observe the live camera frames. "
    "Respond concisely in natural spoken language only when addressed or when asked a question."
)


def make_pcm16_1s_silent() -> bytes:
    return b"\x00\x00" * 16000


def make_jpeg_b64(width: int, height: int, seed_val: int) -> str:
    img = Image.new("RGB", (width, height), ((seed_val * 37) % 255, (seed_val * 71) % 255, (seed_val * 113) % 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def run_one_session(
    omni: DuplexOmni,
    model_path: str,
    *,
    ref_audio_url: str,
    tools: list[dict] | None,
    n_units: int,
    seed_base: int,
    parity_dir: Path | None = None,
    parity_prefix: str | None = None,
) -> dict:
    extra_body: dict[str, object] = {}
    if tools:
        extra_body["realtime_tools"] = tools
    cfg = create_duplex_session_config(
        ref_audio=ref_audio_url,
        modalities=("text",),
        instructions=DEFAULT_INSTRUCTIONS,
        extra_body=extra_body,
    )
    pcm = make_pcm16_1s_silent()
    unit_done = asyncio.Event()
    event_types: dict[str, int] = {}
    errors: list[str] = []
    unit_lats: list[float] = []

    async with InlineDuplexClient(omni, model=model_path, config=cfg, handshake_timeout_s=120.0) as client:

        async def consumer() -> None:
            async for ev in client.events():
                et = getattr(ev, "type", type(ev).__name__)
                event_types[et] = event_types.get(et, 0) + 1
                if et == "error":
                    errors.append(str(getattr(ev, "message", ev))[:120])
                    unit_done.set()
                elif et in ("response.listen", "response.done", "input_audio_buffer.unit_done"):
                    unit_done.set()

        task = asyncio.create_task(consumer())
        try:
            for u in range(n_units):
                if parity_dir is not None and parity_prefix is not None and u < 2:
                    (parity_dir / "dump_next.txt").write_text(f"{parity_prefix}_a{u + 1}", encoding="utf-8")
                unit_done.clear()
                frame = make_jpeg_b64(448, 448, seed_base + u)
                t0 = time.perf_counter()
                await client.append_audio(pcm, video_frames=[frame])
                try:
                    await asyncio.wait_for(unit_done.wait(), timeout=15.0)
                except TimeoutError:
                    errors.append(f"timeout_{u}")
                unit_lats.append(round((time.perf_counter() - t0) * 1000.0, 2))
            await client.commit()
            await asyncio.sleep(0.05)
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    return {"unit_latencies_ms": unit_lats, "event_types": event_types, "errors": errors}


async def main() -> None:
    mode = sys.argv[1]  # baseline_256 | p02_1024 | eager_ref
    model_path = Path(sys.argv[2])
    deploy_cfg = sys.argv[3]
    out_dir = Path(sys.argv[4])
    out_dir.mkdir(parents=True, exist_ok=True)

    trace_file = out_dir / "thinker_trace.jsonl"
    stats_file = out_dir / "prefill_stats.json"
    parity_dir = out_dir / "parity"
    parity_dir.mkdir(parents=True, exist_ok=True)

    if trace_file.exists():
        trace_file.unlink()
    os.environ["VLLM_OMNI_P02_TRACE_FILE"] = str(trace_file)
    os.environ["VLLM_OMNI_P02_STATS_FILE"] = str(stats_file)
    os.environ["VLLM_OMNI_P02_PARITY_DIR"] = str(parity_dir)
    os.environ["VLLM_OMNI_P02_MAX_QUERY_LEN"] = "256" if mode == "baseline_256" else "1024"

    ref_url = audio_data_url(model_path / "assets" / "ref_audio_en.wav")
    n_sessions = 4 if mode == "eager_ref" else 13

    t0 = time.perf_counter()
    omni = DuplexOmni(
        model=str(model_path),
        trust_remote_code=True,
        deploy_config=deploy_cfg,
        init_timeout=1800,
    )
    init_s = round(time.perf_counter() - t0, 2)
    t_ready = time.time()
    print(f"READY mode={mode} init_s={init_s}", flush=True)

    res: dict = {"mode": mode, "init_s": init_s, "t_ready": t_ready, "windows": {}, "ref_sessions": [], "tool_sessions": []}
    try:
        # Workload A: ref_audio + instructions + AV448 (Q=278 opening, Q=85 steady)
        w0 = time.time()
        for si in range(n_sessions):
            p_prefix = f"{mode}_ref" if si == 3 else None
            r = await run_one_session(
                omni,
                str(model_path),
                ref_audio_url=ref_url,
                tools=None,
                n_units=3,
                seed_base=100 + si * 10,
                parity_dir=parity_dir if p_prefix else None,
                parity_prefix=p_prefix,
            )
            res["ref_sessions"].append(r)
        res["windows"]["ref_278"] = [w0, time.time()]
        print(f"DONE {mode} ref_278 ({n_sessions} sess)", flush=True)

        # Workload B: ref_audio + instructions + 4 tools + AV448 (Q=793 opening, Q=84 steady)
        w0 = time.time()
        for si in range(n_sessions):
            p_prefix = f"{mode}_tools" if si == 3 else None
            r = await run_one_session(
                omni,
                str(model_path),
                ref_audio_url=ref_url,
                tools=REALISTIC_TOOLS,
                n_units=3,
                seed_base=500 + si * 10,
                parity_dir=parity_dir if p_prefix else None,
                parity_prefix=p_prefix,
            )
            res["tool_sessions"].append(r)
        res["windows"]["tools_793"] = [w0, time.time()]
        print(f"DONE {mode} tools_793 ({n_sessions} sess)", flush=True)

        if stats_file.exists():
            res["final_stats"] = json.loads(stats_file.read_text())
    finally:
        omni.shutdown()

    (out_dir / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"FINISHED mode={mode}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

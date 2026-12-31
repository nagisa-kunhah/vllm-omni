"""Realistic MiniCPM-o 5.5 Thinker duplex P01 miss-discovery workload."""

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
import wave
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

LONG_TEXT_PROMPT = (
    "Summarize the following technical checklist into one concise sentence: "
    + " ".join(
        f"Item {i}: verify CUDA graph capture pool memory, attention metadata tensor residency, "
        f"block table indexing, and GDN recurrent state consistency across streaming appends."
        for i in range(1, 14)
    )
)


def make_pcm16_1s(freq_hz: float = 0.0, amplitude: float = 0.0) -> bytes:
    sr = 16000
    if amplitude <= 0:
        return b"\x00\x00" * sr
    samples = [int(amplitude * 32767 * math.sin(2.0 * math.pi * freq_hz * i / sr)) for i in range(sr)]
    return struct.pack(f"<{sr}h", *samples)


def load_wav_1s_chunks(wav_path: Path, max_chunks: int = 4) -> list[bytes]:
    if not wav_path.exists():
        return [make_pcm16_1s(440.0, 0.1) for _ in range(max_chunks)]
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        sw = wf.getsampwidth()
        ch = wf.getnchannels()
        sr = wf.getframerate()
    if sw != 2 or ch != 1 or sr != 16000:
        return [make_pcm16_1s(440.0, 0.1) for _ in range(max_chunks)]
    unit = 16000 * 2
    chunks = []
    for off in range(0, len(raw), unit):
        c = raw[off : off + unit]
        if len(c) < unit:
            c = c + b"\x00" * (unit - len(c))
        chunks.append(c)
        if len(chunks) >= max_chunks:
            break
    return chunks or [make_pcm16_1s(440.0, 0.1)]


def make_jpeg_b64(width: int, height: int, seed_val: int) -> str:
    img = Image.new("RGB", (width, height), ((seed_val * 37) % 255, (seed_val * 71) % 255, (seed_val * 113) % 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def run_session(
    omni: DuplexOmni,
    model_path: str,
    *,
    plan: list[dict],
    session_idx: int,
    ref_audio_url: str | None = None,
    instructions: str | None = None,
    tools: list[dict] | None = None,
    stagger_s: float = 0.0,
    barrier: asyncio.Barrier | None = None,
    unit_barriers: list[asyncio.Barrier] | None = None,
) -> dict:
    if stagger_s > 0:
        await asyncio.sleep(stagger_s)
    extra_body: dict[str, object] = {}
    if tools:
        extra_body["realtime_tools"] = tools
    overrides: dict[str, object] = {"modalities": ("text",), "extra_body": extra_body}
    if instructions:
        overrides["instructions"] = instructions
    cfg = create_duplex_session_config(ref_audio=ref_audio_url, **overrides)
    pcm_silent = make_pcm16_1s(0.0, 0.0)
    pcm_tone = make_pcm16_1s(320.0 + 25 * (session_idx % 16), 0.08)

    event_types: dict[str, int] = {}
    errors: list[str] = []
    unit_done = asyncio.Event()
    text_chunks: list[str] = []
    unit_lats: list[float] = []

    t_start = time.perf_counter()
    async with InlineDuplexClient(omni, model=model_path, config=cfg, handshake_timeout_s=120.0) as client:

        async def consumer() -> None:
            async for ev in client.events():
                et = getattr(ev, "type", type(ev).__name__)
                event_types[et] = event_types.get(et, 0) + 1
                if et == "error":
                    errors.append(str(getattr(ev, "message", getattr(ev, "error", ev)))[:120])
                    unit_done.set()
                elif et in ("response.listen", "response.done", "input_audio_buffer.unit_done"):
                    unit_done.set()
                delta = getattr(ev, "delta", None)
                if isinstance(delta, str) and "text" in et:
                    text_chunks.append(delta)

        task = asyncio.create_task(consumer())
        try:
            if barrier is not None:
                await barrier.wait()
            for step_i, item in enumerate(plan):
                if unit_barriers is not None and step_i < len(unit_barriers):
                    await unit_barriers[step_i].wait()
                    jitter = item.get("jitter_s", 0.0)
                    if jitter > 0:
                        await asyncio.sleep(jitter)
                unit_done.clear()
                t0 = time.perf_counter()
                kind = item["kind"]
                if kind == "audio":
                    pcm = item.get("pcm") or (pcm_tone if item.get("tone") else pcm_silent)
                    frames = [
                        make_jpeg_b64(w, h, session_idx * 1000 + step_i * 10 + fi)
                        for fi, (w, h) in enumerate(item.get("frames", []))
                    ]
                    await client.append_audio(pcm, video_frames=frames or None)
                elif kind == "text":
                    await client.append_text(item["text"], force_listen=item.get("force_listen", False))
                try:
                    await asyncio.wait_for(unit_done.wait(), timeout=15.0)
                except TimeoutError:
                    errors.append(f"timeout_step_{step_i}")
                unit_lats.append(round((time.perf_counter() - t0) * 1000.0, 2))
            await client.commit()
            await asyncio.sleep(0.15)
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
        "errors": errors[:5],
        "text_preview": "".join(text_chunks)[:100],
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "unit_latencies_ms": unit_lats,
    }


async def main() -> None:
    model_path = Path(sys.argv[1])
    deploy_cfg = sys.argv[2]
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_file = out_dir / "prefill_stats_live.json"
    events_file = out_dir / "prefill_events.jsonl"
    os.environ["VLLM_OMNI_P01_STATS_FILE"] = str(stats_file)
    os.environ["VLLM_OMNI_P01_EVENTS_FILE"] = str(events_file)

    ref_wav = model_path / "assets" / "ref_audio_en.wav"
    ref_url = audio_data_url(ref_wav) if ref_wav.exists() else None
    user_chunks = load_wav_1s_chunks(model_path / "assets" / "user_audio.wav", max_chunks=4)

    t0 = time.perf_counter()
    omni = DuplexOmni(
        model=str(model_path),
        trust_remote_code=True,
        deploy_config=deploy_cfg,
        init_timeout=1800,
    )
    init_s = round(time.perf_counter() - t0, 2)
    t_ready = time.time()
    print(f"READY init_s={init_s} ref_wav={ref_wav.exists()}", flush=True)

    results: dict = {"init_s": init_s, "t_ready": t_ready, "windows": {}, "scenarios": {}}
    try:
        # S1: Default voice-duplex with ref_audio_en.wav + instructions
        w0 = time.time()
        print("START S1_ref_audio", flush=True)
        s1_out = []
        for si in range(4):
            plan = [{"kind": "audio", "frames": [(448, 448)]} for _ in range(5)]
            s1_out.append(
                await run_session(
                    omni,
                    str(model_path),
                    plan=plan,
                    session_idx=si,
                    ref_audio_url=ref_url,
                    instructions=DEFAULT_INSTRUCTIONS,
                )
            )
        results["windows"]["s1_ref_audio"] = [w0, time.time()]
        results["scenarios"]["s1_ref_audio"] = s1_out
        print("DONE S1_ref_audio", flush=True)

        # S2: Tool-enabled duplex with ref_audio_en.wav + 4 tools + instructions
        w0 = time.time()
        print("START S2_tools", flush=True)
        s2_out = []
        for si in range(6):
            plan = [{"kind": "audio", "frames": [(448, 448)]} for _ in range(5)]
            s2_out.append(
                await run_session(
                    omni,
                    str(model_path),
                    plan=plan,
                    session_idx=10 + si,
                    ref_audio_url=ref_url,
                    instructions=DEFAULT_INSTRUCTIONS,
                    tools=REALISTIC_TOOLS,
                )
            )
        results["windows"]["s2_tools"] = [w0, time.time()]
        results["scenarios"]["s2_tools"] = s2_out
        print("DONE S2_tools", flush=True)

        # S3: 16 concurrent mixed active duplex sessions (synchronized unit cadence)
        w0 = time.time()
        print("START S3_16sess_sync", flush=True)
        open_barrier = asyncio.Barrier(16)
        unit_barriers = [asyncio.Barrier(16) for _ in range(6)]
        s3_tasks = []
        for si in range(16):
            if si % 4 == 0:
                frames = []
            elif si % 4 == 1:
                frames = [(448, 448)]
            elif si % 4 == 2:
                frames = [(1280, 720)]
            else:
                frames = [(640, 480)]
            plan = [{"kind": "audio", "frames": frames, "jitter_s": 0.001 * (si % 4)} for _ in range(6)]
            s3_tasks.append(
                run_session(
                    omni,
                    str(model_path),
                    plan=plan,
                    session_idx=20 + si,
                    ref_audio_url=ref_url,
                    barrier=open_barrier,
                    unit_barriers=unit_barriers,
                )
            )
        results["scenarios"]["s3_16sess_sync"] = await asyncio.gather(*s3_tasks)
        results["windows"]["s3_16sess_sync"] = [w0, time.time()]
        print("DONE S3_16sess_sync", flush=True)

        # S4: Real user speech (triggers model speaking / decode) + long text (>256 tok)
        w0 = time.time()
        print("START S4_speech_longtext", flush=True)
        s4_out = []
        for si in range(4):
            plan = [{"kind": "audio", "pcm": c, "frames": [(448, 448)]} for c in user_chunks] + [
                {"kind": "text", "text": LONG_TEXT_PROMPT},
                {"kind": "audio", "frames": [(448, 448)]},
            ]
            s4_out.append(
                await run_session(
                    omni,
                    str(model_path),
                    plan=plan,
                    session_idx=40 + si,
                    ref_audio_url=ref_url,
                    instructions=DEFAULT_INSTRUCTIONS,
                )
            )
        results["windows"]["s4_speech_longtext"] = [w0, time.time()]
        results["scenarios"]["s4_speech_longtext"] = s4_out
        print("DONE S4_speech_longtext", flush=True)

        if stats_file.exists():
            results["final_stats"] = json.loads(stats_file.read_text())
    finally:
        omni.shutdown()

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("ALL_REAL_MISSES_DONE", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

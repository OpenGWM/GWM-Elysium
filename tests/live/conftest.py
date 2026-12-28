"""Run the live API without a GPU or external planning service."""

from importlib import import_module

import pytest
import torch


@pytest.fixture
def live_host(tmp_path, monkeypatch):
    """Serve the browser routes with the GPU worker replaced by a ready session."""
    host_module = import_module("gwm_elysium.live.engine.av_host")
    pe = import_module("gwm_elysium.pe.live")
    args = host_module.parse_args(["--model-dir", "base", "--checkpoint", "adapter", "--pe", "off"])
    sessions = {}

    def start(session):
        sessions[session.sid] = session
        host.active_sid = session.sid
        session.meta["instance_id"] = host.instance_id
        session.g_text_slot = 2048
        session.ready.set()

    host = object.__new__(host_module.AVOmniHost)
    vars(host).update(
        args=args,
        active_sid=None,
        sessions=sessions,
        pe=pe.LiveConditioningPlanner(pe.PlannerConfig(mode="off")),
        sp=1,
        world_size=1,
        instance_id="test",
        dev=torch.device("cuda", 0),
        ddev=torch.device("cuda", 0),
        device_name="test",
        topology_name="test",
        audio_capable=True,
        dev_total_gb=140,
        is_low_vram_ada=False,
        dit_fp8_enabled=False,
        dit_attn_backend="sdpa",
        max_kv_window_for=lambda w, h: 4,
        check_session_vram_admission=lambda w, h, kv, mode: "KV too large" if kv > 4 else None,
        estimate_global_prompt_tokens=lambda prompt, refs: len(prompt),
        dist_vae_decode=False,
        taeh3=None,
        rope_mode="native_absolute",
        valid_video_shifts=[12.0],
        valid_audio_shifts=[3.0],
        start_session=start,
    )
    # Isolate this test even if the user has put private files in demo_assets.
    args.assets_dir = str(tmp_path)
    args.width, args.height, args.decode = 960, 544, "exact"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2**30, 2**31))
    return host

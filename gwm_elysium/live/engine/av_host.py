"""Assemble the live models and launch a local or distributed server."""

import collections
import copy
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from ..api import create_app
from ..options import HOST_GPUS, hardware_defaults, kv_limit, parse_args
from .audio_stream import (
    CHUNK_PIXEL_FRAMES,
    StreamingAudioDecoder,
)
from .av_dit import AVOmniDiT
from .dit_weights import resolve_contract
from .dit_worker import (
    CHUNK_LAT,
    DT,
    dit_worker_loop,
)
from .encoding import LiveEncoder
from .lowlat_opts import PinnedFrameRing
from .playback import run_session
from .positions import session_metadata
from .session import LiveAVSession, log
from .transport import DiTTransport

__all__ = ["AVOmniHost", "LiveAVSession", "create_app", "main", "parse_args"]


class AVOmniHost:
    """Keep models resident while sessions take turns on the same devices."""

    def __init__(
        self,
        args,
        local_dit: AVOmniDiT | None = None,
        dit_ranks: list[int] | None = None,
        cmd_group=None,
        io_group=None,
        aux_gpu: int | None = None,
    ):
        self.args = args
        self.instance_id = uuid.uuid4().hex[:12]
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.local_dit = local_dit
        self.dit_ranks = list(dit_ranks or [])
        self.sp = local_dit.sp if local_dit is not None else len(self.dit_ranks)
        self.dist_vae_decode = bool(args.dist_vae_decode) and (self.local_dit is None) and (self.sp >= 2)

        self.dev = torch.device("cuda", torch.cuda.current_device())
        self.ddev = torch.device("cuda", aux_gpu) if aux_gpu is not None else self.dev

        props = torch.cuda.get_device_properties(self.dev)
        self.device_name = props.name
        self.dev_total_gb = props.total_memory / 2**30
        minimum = min(self.dev_total_gb, torch.cuda.get_device_properties(self.ddev).total_memory / 2**30)
        self.is_low_vram_ada = minimum < 70
        if self.is_low_vram_ada and (args.pe == "shared" or args.offload_vlm):
            raise ValueError("GPUs below 70 GiB require a resident FP8 conditioner. Use --pe fast or api.")
        if args.offload_vlm and args.pe == "shared":
            raise ValueError("Shared conditioning planning needs a resident Qwen model.")
        hardware_defaults(args, minimum)
        self.use_graphs = bool(args.graph and local_dit is None and not self.is_low_vram_ada)
        role = "host_aux" if aux_gpu is not None else "host"
        self.topology_name = f"{self.world_size}gpu_{role}_sp{self.sp}" if self.world_size > 1 else "1gpu_sp1"

        self.gpu_lock = threading.Lock()
        self.vae_dec_lock = threading.Lock()
        self._session_lock = threading.Lock()
        self.session_count = 0
        self.sessions: collections.OrderedDict[str, LiveAVSession] = collections.OrderedDict()
        self.active_sid: str | None = None
        self.worker_pools: dict = {}

        self._load()
        if local_dit is None:
            info: list = [None] * (self.sp + 1)
            dist.gather_object(None, info, dst=0, group=cmd_group)
            workers = info[1:]
        else:
            workers = [local_dit.info]
        # Sequence-parallel workers negotiate one common schedule and backend.
        self.dit_attn_backend = workers[0]["attn_backend"]
        self.valid_video_shifts = workers[0]["valid_video_shifts"]
        self.valid_audio_shifts = workers[0]["valid_audio_shifts"]
        self.dit_fp8_enabled = all(w["fp8_enabled"] for w in workers)
        self.audio_capable = all(w["audio_capable"] for w in workers)
        self.is_low_vram_ada |= any(w["low_vram_mode"] for w in workers)
        self.transport = DiTTransport(self, cmd_group, io_group)

    def max_kv_window_for(self, width, height):
        return kv_limit(width, height, self.sp, self.is_low_vram_ada)

    def check_session_vram_admission(self, width, height, kv_window, decode_mode):
        limit = self.max_kv_window_for(width, height)
        if kv_window > limit:
            return f"{width}x{height} on this topology requires kv_window <= {limit}."
        shared = self.ddev == self.dev and self.dev_total_gb < 52
        if shared and self.dist_vae_decode and decode_mode != "taeh3" and 1024 * 576 <= width * height < 1344 * 768:
            free, _ = torch.cuda.mem_get_info(self.dev)
            if free < 14 * 2**30:
                return "Insufficient memory for distributed decoding. Use 832x480 or --dist-vae-decode 0."
        return None

    def _load(self):
        from gwm_elysium.core.ar.vae_fast import (
            GraphDecode,
            cast_vae,
            fuse_decoder,
        )
        from gwm_elysium.core.encoders import load_frozen_audio_vae
        from gwm_elysium.core.loader import load_vae

        torch.backends.cuda.enable_cudnn_sdp(False)
        torch._dynamo.config.cache_size_limit = 128
        t0 = time.time()
        if self.local_dit is None:
            _, config = resolve_contract(self.args.model_dir, self.args.checkpoint)
        else:
            config = self.local_dit.config
        self.rope_mode = config.rope_mode if self.args.rope_mode == "auto" else self.args.rope_mode
        root = config.model_path
        log(f"loading video VAE from {root} ...")
        base_vae = load_vae(root)
        self.vae_config = base_vae.config
        self.vae_spatial_ratio = int(base_vae.spatial_compression_ratio)

        # The host also stitches tiles when workers decode in parallel.
        self.vae_dec = copy.deepcopy(base_vae)
        self.vae_dec.encoder = None
        self.vae_dec.batch_decode = True
        self.vae_dec = cast_vae(self.vae_dec.to(self.ddev)).eval().requires_grad_(False)
        if self.args.fused and self.args.compile != "off":
            fuse_decoder(self.vae_dec, compile_ops=True)
        self.dec_stream = torch.cuda.Stream(self.ddev, priority=-1)
        if self.use_graphs and not self.dist_vae_decode:
            self.window_decode = GraphDecode(self.vae_dec.decode)
            self.window_decode.stream = self.dec_stream
        else:
            self.window_decode = (
                None  # Save ~11 GiB CUDA Graph pool VRAM on 1-GPU or when dist_vae_decode handles tiles
            )
        self._d2h_ring = PinnedFrameRing(num_slots=2)

        log("loading 32 kHz Stereo Audio VAE ...")
        self.audio_vae = load_frozen_audio_vae(str(root)).to(self.ddev)
        self.audio_stream = torch.cuda.Stream(self.ddev, priority=-1)
        with torch.no_grad(), torch.cuda.device(self.ddev):
            decoder = StreamingAudioDecoder(self.audio_vae, self.ddev)
            decoder.decode_chunk(torch.zeros((58, 32), device=self.ddev), chunk_idx=0)
        torch.cuda.synchronize(self.ddev)

        self.taeh3 = None
        tae_encoder = None
        self._taeh3_graph = bool(self.args.taeh3_graph and self.args.graph and not self.is_low_vram_ada)
        tae_path = self.args.taeh3_model or ""
        if tae_path and (self.args.mode == "live" or self.args.decode == "taeh3"):
            from .taehv import TAEHV

            self.taeh3 = TAEHV(tae_path).to(self.ddev, dtype=torch.float16).eval().requires_grad_(False)
            if bool(self.args.taeh3_encode):
                tae_encoder = TAEHV(tae_path).to(self.dev, dtype=torch.float16).eval().requires_grad_(False)
                tae_encoder.decoder = None
                with torch.no_grad(), torch.cuda.device(self.dev):
                    _dum = torch.zeros(
                        (1, 20, 3, self.args.height, self.args.width), device=self.dev, dtype=torch.float16
                    )
                    tae_encoder.encode_chunk(_dum)
            log(f"optional TAEH3 loaded from {Path(tae_path).name} (taeh3_encode={tae_encoder is not None})")

        self.encoder = LiveEncoder(
            self.args,
            root,
            base_vae,
            device=self.dev,
            qwen_device=self.ddev,
            gpu_lock=self.gpu_lock if self.local_dit is not None else None,
            tae=tae_encoder,
            low_vram=self.is_low_vram_ada,
            use_graphs=self.use_graphs,
        )
        self.pe = self.encoder.pe
        self.estimate_global_prompt_tokens = self.encoder.prompt_tokens
        self.qwen_fp8_enabled = self.encoder.qwen_fp8_enabled
        torch.cuda.empty_cache()
        log(
            f"Loaded models in {time.time() - t0:.1f}s "
            f"(default decode={self.args.decode}, distributed native VAE={self.dist_vae_decode})"
        )

    def warmup(self):
        if self.args.mode == "live" and self.pe.qwen is not None:
            self.pe.qwen.prepare()
        lat_h = self.args.height // self.vae_spatial_ratio
        lat_w = self.args.width // self.vae_spatial_ratio
        if self.encoder.v2v_enc_graph is not None:
            with (
                torch.no_grad(),
                torch.cuda.device(self.dev),
                torch.autocast("cuda", dtype=torch.float16, cache_enabled=False),
            ):
                self.encoder.v2v_enc_graph.warm((1, 3, CHUNK_PIXEL_FRAMES, self.args.height, self.args.width), self.dev)
        if self.window_decode is not None:
            with (
                torch.no_grad(),
                torch.cuda.device(self.ddev),
                torch.autocast("cuda", dtype=torch.float16, cache_enabled=False),
            ):
                self.window_decode.warm((1, 24, 7, lat_h, lat_w), self.ddev)
        self._d2h_ring._ensure(CHUNK_PIXEL_FRAMES, self.args.height, self.args.width)
        if self.taeh3 is not None and self._taeh3_graph:
            from .taehv import StreamingTAEH3Decoder

            with torch.no_grad(), torch.cuda.device(self.ddev):
                decoder = StreamingTAEH3Decoder(self.taeh3, use_cuda_graph=True)
                decoder.warm((1, 24, CHUNK_LAT, lat_h, lat_w), self.ddev)
        if self.local_dit is None:
            self._warmup_workers()

    @torch.no_grad()
    def _warmup_workers(self) -> None:
        """Warm both audio row counts and the optional tile decoder in a disposable session."""
        t0 = time.perf_counter()
        g_tags = torch.zeros(64, dtype=torch.long)
        meta = session_metadata(
            self.args, self.vae_spatial_ratio, g_tags, warmup=True, sliding=self.rope_mode == "sliding_local"
        )
        g_emb = torch.zeros((64, 5120), dtype=DT, device=self.dev)
        t_tags = g_tags.to(self.dev)
        src_rows = torch.zeros((meta["chunk_rows"], 96), dtype=torch.float32, device=self.dev)
        self.transport.start(meta, g_emb, None)
        try:
            for c_i in (0, 1):
                self.transport.step(
                    c_i,
                    42 + c_i,
                    self.args.video_shift,
                    self.args.audio_shift,
                    g_emb,
                    t_tags,
                    src_rows,
                    audio_enabled=True,
                )
            if self.dist_vae_decode:
                z7_warm = torch.zeros((1, 24, 7, meta["lat_h"], meta["lat_w"]), dtype=torch.float16, device=self.dev)
                self.transport.vae_decode_window(z7_warm)
            torch.cuda.synchronize(self.dev)
            log(
                f"Completed worker warmup ({self.args.width}x{self.args.height}, "
                f"dist_vae={self.dist_vae_decode}) in {time.perf_counter() - t0:.1f}s"
            )
        finally:
            self.transport.end_session()

    def stop_active(self, timeout=30):
        if self.active_sid not in self.sessions:
            return
        session = self.sessions[self.active_sid]
        session.request_stop()
        if not session.done_ev.wait(timeout):
            raise RuntimeError("The previous session is still stopping. Wait for it to finish before starting again.")

    def start_session(self, sess):
        with self._session_lock:
            self.stop_active()
            # Allow downloads for the previous session until the next switch.
            while len(self.sessions) >= 2:
                self.sessions.popitem(last=False)
            self.session_count += 1
            sess.epoch = self.session_count
            sess.meta["instance_id"] = self.instance_id
            self.sessions[sess.sid] = sess
            self.active_sid = sess.sid
            sess.worker_pools = self.worker_pools
            sess.start_worker(run_session, self, done=sess.done_ev)


def serve(host, shutdown_group=None):
    args = host.args
    with ExitStack() as cleanup:
        # Stop producers before freeing their captures, including on failed warmup.
        cleanup.callback(host.transport.shutdown_workers)
        if host.taeh3 is not None:
            cleanup.callback(host.taeh3.clear_graphs)
        if host.window_decode is not None:
            cleanup.callback(host.window_decode.clear)
        cleanup.callback(host.encoder.close)
        if args.mode == "avatar":
            from .decoding import decode, mux

            # Each stage keeps its own thread across clips, including interrupted turns.
            for stage in (run_session, decode, mux):
                pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=stage.__name__)
                host.worker_pools[stage] = cleanup.enter_context(pool)
        cleanup.callback(host.stop_active, timeout=None)
        host.transport.start_keepalive(shutdown_group)
        if args.prewarm_graphs and args.graph and not host.is_low_vram_ada and not args.offload_vlm:
            host.warmup()

        if args.mode == "quality":
            from ..quality import run_quality_job

            run_quality_job(host, args)
            return

        import uvicorn

        ping = args.ws_ping_interval if args.ws_ping_interval > 0 else None
        if args.mode == "avatar":
            from ...avatar.server import create_avatar_app

            app = create_avatar_app(host)
        else:
            app = create_app(host)
        uvicorn.run(app, host=args.host, port=args.port, ws_ping_interval=ping, ws_ping_timeout=ping)


def plan_topology(world):
    """Reserve a second host device for Qwen and decoding on four and sixteen GPUs."""
    reserved = HOST_GPUS[world]
    workers = list(range(reserved, world))
    auxiliary = 1 if reserved == 2 else None
    return 0, workers, auxiliary, list(range(1, reserved))


def main(args) -> None:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    host_rank, dit_ranks, aux_gpu, unused_ranks = plan_topology(world)
    if not torch.cuda.is_available():
        raise RuntimeError("Audio-video inference requires CUDA GPUs.")
    torch.cuda.set_device(local_rank)

    if world == 1:
        log("launching in SINGLE-GPU in-process mode (SP=1)")
        with closing(AVOmniDiT(args, sp_group=None, sp_ranks=[0])) as dit:
            serve(AVOmniHost(args, local_dit=dit))
        return

    if aux_gpu is not None and int(os.environ.get("LOCAL_WORLD_SIZE", "1")) < 2:
        raise ValueError("This topology needs at least two GPUs on the host node.")
    timeout = timedelta(hours=24)
    with ExitStack() as shutdown:
        dist.init_process_group(backend="nccl", timeout=timeout)
        # CUDA graphs that capture collectives must be reset before their NCCL groups.
        shutdown.callback(dist.destroy_process_group)
        cmd_group = dist.new_group(ranks=[host_rank] + dit_ranks, backend="gloo", timeout=timeout)
        io_group = dist.new_group(ranks=[host_rank] + dit_ranks, backend="nccl", timeout=timeout)
        sp_group = dist.new_group(ranks=dit_ranks, backend="nccl", timeout=timeout)
        shutdown_group = None
        if unused_ranks:
            shutdown_group = dist.new_group(ranks=[host_rank] + unused_ranks, backend="gloo", timeout=timeout)

        if rank in dit_ranks:
            with closing(AVOmniDiT(args, sp_group=sp_group, sp_ranks=dit_ranks)) as dit:
                dit_worker_loop(dit, host_rank=host_rank, cmd_group=cmd_group, io_group=io_group)
        elif rank == host_rank:
            log(f"Launching {world} GPUs with {len(dit_ranks)} DiT workers and auxiliary GPU {aux_gpu}")
            if shutdown_group is not None:
                shutdown.callback(dist.broadcast, torch.ones(1, dtype=torch.int64), src=host_rank, group=shutdown_group)
            host = AVOmniHost(args, dit_ranks=dit_ranks, cmd_group=cmd_group, io_group=io_group, aux_gpu=aux_gpu)
            serve(host, shutdown_group)
        else:
            # Ranks outside the DiT group wait for the host to finish.
            sig = torch.zeros(1, dtype=torch.int64)
            while sig.item() == 0:
                dist.broadcast(sig, src=host_rank, group=shutdown_group)


if __name__ == "__main__":
    main(parse_args())

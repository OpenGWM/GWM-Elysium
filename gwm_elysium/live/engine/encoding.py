"""Image, camera and text conditioning for live sessions."""

import collections
import copy
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from gwm_elysium.pe.live import LiveConditioningPlanner, PlannerConfig

from .audio_stream import (
    CHUNK_PIXEL_FRAMES,
    VIDEO_FPS,
)
from .dit_worker import (
    CHUNK_LAT,
    DT,
)
from .session import log

REFERENCE_EDGE = 512


def use_fp8_conditioner(requested, memory):
    """Small GPUs always need FP8. Larger ones can request it to leave room for references and history."""
    small = memory < 70 * 2**30
    if small and requested == 0:
        raise ValueError("GPUs below 70 GiB require an FP8 conditioner. Remove --fp8-qwen 0.")
    return small or bool(requested)


def quantize_conditioner(encoder, device, *, compile_ops):
    """Convert one layer at a time, before moving the remaining model to a small GPU."""
    from .dit_backends import probe_fp8_scaled_mm
    from .dit_fp8 import FP8Linear, make_fp8_mm

    if not probe_fp8_scaled_mm(device, k=5120, n=5120):
        raise RuntimeError("FP8 conditioning requires working row-wise FP8 kernels (SM89 or later)")
    matmul = make_fp8_mm(use_compile=compile_ops)
    for layer in encoder.model.language_model.layers:
        for name, projection in list(layer.named_modules()):
            if (
                isinstance(projection, torch.nn.Linear)
                and projection.weight.numel() >= 1_000_000
                and projection.in_features % 16 == projection.out_features % 16 == 0
            ):
                layer.set_submodule(name, FP8Linear([projection], device, matmul))
        layer.to(device)
    encoder.model.to(device)


def normalize_picture(image, count, align):
    """Keep token estimates and reference encoding on the same image grid."""
    from gwm_elysium.pipeline.references import normalize_reference_image

    max_pixels = (1048576, 1048576, 655360, 524288)[count - 1]
    picture = normalize_reference_image(image, short_edge=REFERENCE_EDGE, max_pixels=max_pixels)
    w, h = picture.size
    size = max(64, w // align * align), max(64, h // align * align)
    if picture.size != size:
        return picture.resize(size, Image.Resampling.LANCZOS)
    return picture


class LiveEncoder:
    """Prepare the global prompt, reference image rows and one video chunk at a time."""

    def __init__(self, args, root, base_vae, *, device, qwen_device, gpu_lock, tae, low_vram, use_graphs):
        from gwm_elysium.core.ar.vae_fast import GraphDecode, cast_vae, fuse_encoder
        from gwm_elysium.core.loader import load_conditioner
        from gwm_elysium.core.qwen_features import configure_feature_only_qwen, place_feature_only_qwen
        from gwm_elysium.utils.scheduler import MiniMaxH3Scheduler

        self.dev, self.qdev = device, qwen_device
        self.gpu_lock = gpu_lock
        self.vae_enc_lock = threading.Lock()
        self.qwen_lock = threading.Lock()
        self.vae_spatial_ratio = base_vae.spatial_compression_ratio
        self.vae_config = base_vae.config
        self.taeh3_enc = tae
        self.offload_vlm = args.offload_vlm
        self.sched = MiniMaxH3Scheduler()
        pe_mode = args.pe
        self.low_vram = low_vram
        self.force_tiles = args.v2v_enc_tiled or gpu_lock is not None
        self.dev_gib = torch.cuda.get_device_properties(self.dev).total_memory / 2**30
        # Keep native precision for still images, separate from the video fast path.
        base_vae.decoder = None
        self.vae_ref = base_vae
        self.vae_enc = cast_vae(copy.deepcopy(base_vae).to(self.dev))
        if self.gpu_lock is None:
            self.vae_ref.to(self.dev)
        self.vae_enc.use_tiling = self.force_tiles
        if args.fused and args.compile != "off" and not self.force_tiles:
            fuse_encoder(self.vae_enc, compile_ops=True)
        self.v2v_enc_stream = torch.cuda.Stream(self.dev, priority=-1)
        if use_graphs and not self.force_tiles:
            self.v2v_enc_graph = GraphDecode(self.vae_enc.encode_clip)
            self.v2v_enc_graph.stream = self.v2v_enc_stream
        else:
            self.v2v_enc_graph = None
        self._ref_vae_cache: collections.OrderedDict = collections.OrderedDict()
        self._h2d_pin = None
        from gwm_elysium.pipeline.constants import (
            MINIMAX_H3_PIXEL_MEAN,
            MINIMAX_H3_PIXEL_STD,
        )

        with torch.cuda.stream(self.v2v_enc_stream):
            self._pix_mean = torch.tensor(MINIMAX_H3_PIXEL_MEAN, device=self.dev, dtype=torch.float32).view(
                1, 3, 1, 1, 1
            )
            self._pix_std = torch.tensor(MINIMAX_H3_PIXEL_STD, device=self.dev, dtype=torch.float32).view(1, 3, 1, 1, 1)
        log(f"loading Qwen3-VL conditioner (pe={pe_mode}, offload_vlm={self.offload_vlm}) ...")
        shared = pe_mode == "shared"
        self.qwen, self.tok, self.proc = load_conditioner(
            root, DT, feature_only=not shared, device=self.qdev if shared else None
        )
        self.qwen_fp8_enabled = use_fp8_conditioner(
            args.fp8_qwen, torch.cuda.get_device_properties(self.qdev).total_memory
        )
        if shared:
            self.full_layers = self.qwen.model.language_model.layers
            configure_feature_only_qwen(self.qwen)
        elif self.qwen_fp8_enabled:
            quantize_conditioner(self.qwen, self.qdev, compile_ops=args.compile != "off")
        elif not self.offload_vlm:
            place_feature_only_qwen(self.qwen, self.qdev)

        self.pe = LiveConditioningPlanner(
            PlannerConfig(
                mode=pe_mode,
                api_base=args.pe_api_base,
                api_key=args.pe_api_key,
                api_model=args.pe_api_model,
                local_model_path=args.pe_model,
                device=args.pe_device or str(self.qdev),
            ),
            shared_model=self.qwen if shared else None,
            shared_processor=self.proc if shared else None,
            shared_lock=self.qwen_lock if shared else None,
            shared_context=self.full_qwen if shared else None,
            outer_lock=self.gpu_lock if shared else None,
        )
        self.qwen_stream = torch.cuda.Stream(self.qdev, priority=-1)
        self._v2v_pool = ThreadPoolExecutor(max_workers=2)

    def close(self):
        self._v2v_pool.shutdown(wait=True)
        if self.v2v_enc_graph is not None:
            self.v2v_enc_graph.clear()

    def set_tiling(self, width, height):
        small_canvas = self.dev_gib >= 46 and width * height <= 832 * 480
        self.vae_enc.use_tiling = self.force_tiles or (self.low_vram and self.dev == self.qdev and not small_canvas)
        return self.vae_enc.use_tiling

    @contextmanager
    def full_qwen(self):
        """Expose all layers only while the planner holds the conditioner lock."""
        model = self.qwen.model.language_model
        features = model.layers
        model.layers = self.full_layers
        try:
            yield
        finally:
            model.layers = features

    def prompt_tokens(self, prompt, refs):
        from gwm_elysium.core.presentation import build_ref2va_presentation, gather_ref2va_vision_features
        from gwm_elysium.pipeline.references import MiniMaxH3ImageReference

        with self.qwen_lock:
            if not refs:
                return len(self.tok(prompt, add_special_tokens=False)["input_ids"])
            images = [
                MiniMaxH3ImageReference(image=normalize_picture(entry["pil"], len(refs), 2 * self.vae_spatial_ratio))
                for entry in refs
            ]
            _, counts, blocks, times = gather_ref2va_vision_features(self.proc, images, allow_short_video=True)
            ids, _ = build_ref2va_presentation(self.tok, images, counts, blocks, times, prompt, include_prompt=True)
            return len(ids)

    @torch.no_grad()
    def prompt(
        self, prompt: str, refs: list | None = None, *, include_prompt=True, offset=0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from gwm_elysium.core.encoders import encode_prompt

        outer = self.gpu_lock or nullcontext()
        with outer, self.qwen_lock:
            if self.offload_vlm:
                self.qwen.model.to(self.qdev)
            try:
                with torch.cuda.device(self.qdev), torch.cuda.stream(self.qwen_stream):
                    emb, tags = encode_prompt(
                        self.qwen,
                        self.tok,
                        self.proc,
                        prompt,
                        references=refs,
                        device=self.qdev,
                        dtype=DT,
                        allow_short_video=True,
                        include_prompt=include_prompt,
                        video_timestamp_offset=offset,
                    )
                    out_emb = emb[0].to(device=self.dev, dtype=DT).contiguous()
                    out_tags = tags.to(device=self.dev, dtype=torch.long).contiguous()
                    self.qwen_stream.synchronize()
            finally:
                if self.offload_vlm:
                    self.qwen.model.to("cpu")
                    torch.cuda.empty_cache()
        return out_emb, out_tags

    @torch.no_grad()
    def encode_reference(self, image: Image.Image, generator: torch.Generator, *, native_precision: bool):
        from gwm_elysium.core.encoders import encode_pixels
        from gwm_elysium.pipeline.latents import ref2va_condition_rows
        from gwm_elysium.pipeline.minimax_h3_packing import frame_position_grid

        pixels = np.asarray(image, dtype=np.uint8)[None]
        with self.gpu_lock or nullcontext(), self.vae_enc_lock, torch.cuda.device(self.dev):
            if self.gpu_lock is None:
                z = encode_pixels(self.vae_ref, pixels, self.dev, native_precision=native_precision)
            else:
                try:
                    z = encode_pixels(self.vae_ref.to(self.dev), pixels, self.dev, native_precision=native_precision)
                finally:
                    self.vae_ref.cpu()
                    torch.cuda.empty_cache()
            rows = ref2va_condition_rows(self.sched, [z], (1, 2, 2), generator, self.dev)
            grid, _ = frame_position_grid(z.shape[3], z.shape[4], 2, 2)
            return rows, grid

    @torch.no_grad()
    def portrait(self, session, generator):
        """Encode the opening frame at target resolution, followed by any appearance references."""
        from gwm_elysium.core.data import resize_frames
        from gwm_elysium.pipeline.references import (
            MiniMaxH3ImageReference,
            check_ref2va_references,
            normalize_reference_image,
        )

        frame = session.first_frame
        if frame.shape[:2] != (session.height, session.width):
            frame = resize_frames([frame], session.height, session.width)[0]
        images = [Image.fromarray(frame)]
        for entry in session.refs:
            image = normalize_reference_image(entry["pil"].convert("RGB"), REFERENCE_EDGE, 1048576)
            images.append(image)
        refs = [MiniMaxH3ImageReference(image=image) for image in images]
        check_ref2va_references(refs)
        rows, grids = zip(*(self.encode_reference(image, generator, native_precision=False) for image in images))
        return torch.cat(rows), grids, refs

    @torch.no_grad()
    def images(self, ref_entries: list[dict], seed: int):
        from gwm_elysium.pipeline.references import MiniMaxH3ImageReference

        if not ref_entries:
            return None, None, None
        entries = ref_entries[:4]
        align = self.vae_spatial_ratio * 2
        row_parts, fg_parts, qwen_refs = [], [], []
        for idx, entry in enumerate(entries):
            pil = entry["pil"].convert("RGB")
            noise_seed = (int(seed) * 100003 + idx * 17 + 101) & 0x7FFFFFFF
            ckey = (pil.size, hashlib.sha256(pil.tobytes()).digest(), len(entries), noise_seed)
            cached = self._ref_vae_cache.get(ckey)
            if cached is not None:
                self._ref_vae_cache.move_to_end(ckey)
            else:
                im_norm = normalize_picture(pil, len(entries), align)
                generator = torch.Generator(device=self.dev).manual_seed(noise_seed)
                rows, grid = self.encode_reference(im_norm, generator, native_precision=True)
                cached = (rows.cpu(), grid, im_norm)
                while len(self._ref_vae_cache) >= 64:
                    self._ref_vae_cache.popitem(last=False)
                self._ref_vae_cache[ckey] = cached
            rows, grid, im_norm = cached
            row_parts.append(rows)
            fg_parts.append(grid)
            qwen_refs.append(MiniMaxH3ImageReference(image=im_norm))
        return torch.cat(row_parts, dim=0).to(self.dev), fg_parts, qwen_refs

    @torch.no_grad()
    def video_features(self, frames, timestamp):
        from gwm_elysium.pipeline.references import MiniMaxH3VideoReference

        start = time.perf_counter()
        ref = MiniMaxH3VideoReference(frames=frames, fps=float(VIDEO_FPS))
        offset = timestamp * CHUNK_PIXEL_FRAMES / VIDEO_FPS
        emb, tags = self.prompt("", [ref], include_prompt=False, offset=offset)
        return emb, tags, (time.perf_counter() - start) * 1000.0

    @torch.no_grad()
    def video(self, frames_17: np.ndarray, chunk_idx: int, seed: int, *, ts_chunk: int):
        from gwm_elysium.core.encoders import latents_from_moments
        from gwm_elysium.pipeline.constants import MINIMAX_H3_KEYFRAME_NOISE_AUG
        from gwm_elysium.pipeline.latents import patchify_video_latents

        @torch.no_grad()
        def encode_video():
            torch.cuda.set_device(self.dev)
            t0 = time.perf_counter()
            with self.vae_enc_lock, torch.cuda.stream(self.v2v_enc_stream):
                f_c = np.ascontiguousarray(frames_17)
                pin = self._h2d_pin
                if pin is None or tuple(pin.shape) != tuple(f_c.shape):
                    pin = torch.empty(f_c.shape, dtype=torch.uint8, pin_memory=True)
                    self._h2d_pin = pin
                pin.copy_(torch.from_numpy(f_c))
                gen = torch.Generator(device=self.dev).manual_seed(int(seed) + chunk_idx * 97 + 7777)
                if self.taeh3_enc is not None:
                    x01 = pin.to(self.dev, non_blocking=True).permute(0, 3, 1, 2)[None].to(torch.float16).div_(255.0)
                    xp = F.pad(x01, (0, 0, 0, 0, 0, 0, 3, 0))
                    z_tae = self.taeh3_enc.encode_chunk(xp)
                    z = z_tae.permute(0, 2, 1, 3, 4)[:, :, :CHUNK_LAT].float()
                else:
                    x = pin.to(self.dev, non_blocking=True).permute(3, 0, 1, 2)[None].float() / 255.0
                    inp = (x - self._pix_mean) / self._pix_std
                    encode = self.v2v_enc_graph or self.vae_enc.encode_clip
                    with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                        moments = encode(inp)
                    z = latents_from_moments(moments, self.vae_config)[:, :, :CHUNK_LAT]
                noise = torch.randn(z.shape, generator=gen, device=self.dev, dtype=torch.float32)
                z = self.sched.scale_noise(z, MINIMAX_H3_KEYFRAME_NOISE_AUG, noise)
                rows = patchify_video_latents(z.float(), (1, 2, 2)).float().contiguous()
                self.v2v_enc_stream.synchronize()
            return rows, (time.perf_counter() - t0) * 1000.0

        if self.dev == self.qdev:
            out_emb, out_tags, q_ms = self.video_features(frames_17, ts_chunk)
            with self.gpu_lock or nullcontext():
                rows, v_ms = encode_video()
            return out_emb, out_tags, rows, q_ms, v_ms

        fq = self._v2v_pool.submit(self.video_features, frames_17, ts_chunk)
        fv = self._v2v_pool.submit(encode_video)
        wait((fq, fv))  # Release both streams before a failed session can be replaced.
        out_emb, out_tags, q_ms = fq.result()
        rows, v_ms = fv.result()
        return out_emb, out_tags, rows, q_ms, v_ms

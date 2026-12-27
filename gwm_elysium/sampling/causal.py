"""Four-step causal sampling with an optional stereo soundtrack."""

import torch

from gwm_elysium.core import loader
from gwm_elysium.core.ar.av_generation import decode_ar_soundtrack
from gwm_elysium.core.ar.causal_conditioning import decode_causal_ar_chunks
from gwm_elysium.core.ar.sgf import random_normal_like, sgf_rollout
from gwm_elysium.core.checkpoint import SGF_STEPS, VIDEO_CONDITIONING_VERSION
from gwm_elysium.core.encoders import load_frozen_audio_vae
from gwm_elysium.core.preparation import prepare_omni_inputs
from gwm_elysium.pipeline.constants import MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD
from gwm_elysium.utils.scheduler import MiniMaxH3Scheduler

from .requests import Request


class CausalSampler:
    """Single and grouped inference use the same encoders, noise order and chunk scheduler."""

    def __init__(self, checkpoint, options):
        self.checkpoint, self.options = checkpoint, options
        self.device = torch.device(options.device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        saved = checkpoint.settings
        self.config = checkpoint.resolve(
            options.model_dir,
            max_packed_tokens=options.max_packed_tokens,
            max_reference_tokens=options.max_reference_tokens,
        )
        self.load_models()
        self.final_step_scale = saved.get("sgf_final_step_size_scale", 1.0)
        self.rope_mode = self.config.rope_mode
        self.receipt = {
            "mode": "sgf",
            "num_steps": SGF_STEPS,
            "seed": options.seed,
            "checkpoint": str(loader.checkpoint_file(checkpoint.path).resolve()),
            "video_conditioning_version": VIDEO_CONDITIONING_VERSION,
            "video_decode": "causal-prefix-final-chunk",
            "chunk_latent_frames": checkpoint.chunk,
            "window_chunks": saved["window_chunks"],
            "text_timestep": saved["text_timestep"],
            "sgf_condition_cache": options.sgf_condition_cache,
            "student_rope_mode": self.rope_mode,
            "inference_limits": {
                "max_packed_tokens": self.config.max_packed_tokens,
                "max_reference_tokens": self.config.max_reference_tokens,
            },
            "video_shift": self.scheduler.shift,
            "audio_shift": self.audio_shift,
            "final_step_size_scale": self.final_step_scale,
            "soundtrack_times": "audio_sigma(video sigma, video_shift, audio_shift)",
        }

    def load_models(self):
        saved, config = self.checkpoint.settings, self.config
        self.model, self.network = loader.load_student(self.checkpoint, config, self.dtype)
        root = config.model_path
        self.vae = loader.load_vae(root, saved.get("vae_path"))
        self.audio_vae = load_frozen_audio_vae(root)
        self.text_encoder, self.tokenizer, self.processor = loader.load_conditioner(
            root, self.dtype, feature_only=config.qwen_feature_only
        )
        self.scheduler = MiniMaxH3Scheduler.from_pretrained(root, subfolder="scheduler")
        self.audio_shift = float(MiniMaxH3Scheduler.from_pretrained(root, subfolder="audio_scheduler").shift)

    def unload(self):
        for module in (self.model, self.network, self.vae, self.text_encoder, self.audio_vae):
            module.to("cpu")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def place_student(self):
        self.text_encoder.to("cpu")
        self.vae.to("cpu")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.model.to(self.device)
        self.network.to(device=self.device, dtype=torch.float32)

    def place_decoder(self):
        self.model.to("cpu")
        self.network.to("cpu")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.vae.to(self.device)

    @torch.no_grad()
    def encode(self, item: Request, *, resident=False):
        batch = item.load(self.config.data_processing)
        prepared, generator = prepare_omni_inputs(
            self.model,
            self.vae,
            self.text_encoder,
            self.tokenizer,
            self.processor,
            self.scheduler,
            batch,
            self.config,
            self.options.seed,
            self.device,
            self.dtype,
            resident=resident,
        )
        events = {}
        if item.task.text_events:
            events = {key: batch[key] for key in ("clip_frames", "text_events", "event_of_chunk", "event_segments")}
            events["bucket_pixel_frames"] = item.bucket[0]
        return prepared, generator, events

    @torch.no_grad()
    def denoise(self, prepared, generator):
        device = self.device
        noise = random_normal_like(torch.empty(prepared.target_shape, device=device, dtype=torch.float32), generator)
        # Draw the video before the soundtrack to reproduce the seeded trajectory.
        audio_noise = None
        if rows := prepared.ar_layout.num_audio_rows:
            audio_noise = random_normal_like(noise.new_empty((rows, prepared.audio_in_channels)), generator)
        with torch.autocast(device_type=device.type, dtype=self.dtype, enabled=device.type == "cuda"):
            return sgf_rollout(
                self.model,
                prepared,
                noise,
                generator,
                initial_audio=audio_noise,
                audio_shift=self.audio_shift,
                video_shift=self.scheduler.shift,
                final_step_size_scale=self.final_step_scale,
                rope_mode=self.rope_mode,
                cache_conditions=self.options.sgf_condition_cache,
            )

    def video_chunks(self, latents):
        device, vae = self.device, self.vae
        z = latents.to(device).float()
        z = z * z.new_tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
        z = z + z.new_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
        for decoded in decode_causal_ar_chunks(vae, z, chunk_latent_frames=self.checkpoint.chunk):
            if not bool(torch.isfinite(decoded).all()):
                raise FloatingPointError("VAE decoded non-finite pixels")
            std = decoded.new_tensor(MINIMAX_H3_PIXEL_STD).view(1, 3, 1, 1, 1)
            mean = decoded.new_tensor(MINIMAX_H3_PIXEL_MEAN).view(1, 3, 1, 1, 1)
            pixels = (decoded.float() * std + mean).clamp(0, 1)
            yield (pixels[0].permute(1, 2, 3, 0) * 255).round().byte().cpu().numpy()

    @torch.no_grad()
    def decode(self, item, latents, audio, layout, events, *, resident=False):
        waveform = None
        if audio is not None:
            waveform = decode_ar_soundtrack(
                self.audio_vae, layout, audio.to(self.device), item.output_frames, self.device, resident=resident
            )
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            item.publish(latents, self.video_chunks(latents), waveform, self.audio_vae.config.sampling_rate, events)
        if not resident:
            self.vae.to("cpu")

    def sample_one(self, item: Request):
        prepared, generator, events = self.encode(item)
        self.place_student()
        latents, audio = self.denoise(prepared, generator)
        self.place_decoder()
        self.decode(item, latents, audio, prepared.ar_layout, events)

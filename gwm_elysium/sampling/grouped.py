"""Group requests by model residency to avoid repeated device transfers."""

from dataclasses import replace

import torch

from gwm_elysium.core.encoders import place_text_encoder, place_vae_encoder

from .requests import report_failure


def move_condition(prepared, device):
    # Integer layout metadata stays on the host throughout all phases.
    return replace(
        prepared, prompt_embeds=prepared.prompt_embeds.to(device), condition_rows=prepared.condition_rows.to(device)
    )


def process_group(engine, pending):
    """Keep each component resident for the whole phase. Only unfinished requests remain on error."""
    device = engine.device
    place_text_encoder(engine.text_encoder, device, engine.config)
    place_vae_encoder(engine.vae, device)
    encoded, predictions = {}, {}
    for index, item in pending.items():
        prepared, generator, events = engine.encode(item, resident=True)
        encoded[index] = move_condition(prepared, "cpu"), generator, events
        del prepared

    engine.place_student()
    for index in pending:
        prepared, generator, events = encoded.pop(index)
        latents, audio = engine.denoise(move_condition(prepared, device), generator)
        predictions[index] = latents.cpu(), audio.cpu() if audio is not None else None, prepared.ar_layout, events
        del latents, audio

    engine.place_decoder()
    engine.audio_vae.to(device)
    for index, payload in predictions.items():
        engine.decode(pending[index], *payload, resident=True)
        del pending[index]


def run_fast(engine, jobs):
    """Retry unfinished work individually if the device cannot hold a grouped phase."""
    grouped = engine.options.schedule == "grouped"
    size = engine.options.encode_batch
    failed = 0
    for start in range(0, len(jobs), size):
        pending = dict(enumerate(jobs[start : start + size]))
        if grouped:
            try:
                process_group(engine, pending)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
                # Isolate a bad request, or reduce memory for the remaining groups after CUDA OOM.
                if isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in str(exc):
                    grouped = False
            finally:
                engine.unload()
        for job in pending.values():
            try:
                engine.sample_one(job)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, ArithmeticError):
                report_failure(job.output, job.output)
                failed += 1
            finally:
                engine.unload()
    return failed

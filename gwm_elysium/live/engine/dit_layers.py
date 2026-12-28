"""Sequence-parallel attention, feed-forward and token-refiner operations."""

from __future__ import annotations

from functools import partial

import torch
import torch.distributed as dist

from gwm_elysium.models.compilation import CompiledOp

from .dit_worker import DT, shard_lengths


class DiTLayers:
    """Apply a transformer block with a caller-provided history or attention kernel."""

    def __init__(self, model, args, device, rank, ranks, group, runtime):
        from gwm_elysium.models import attention_utils, minimax_h3_fused_ops
        from gwm_elysium.models.minimax_h3_ar_attention import apply_minimax_h3_rotary_emb

        self.model, self.args, self.dev = model, args, device
        self.rank, self.ranks, self.group = rank, ranks, group
        self.sp, self.r = len(ranks), ranks.index(rank)
        self.runtime = runtime
        minimax_h3_fused_ops.ENABLED = runtime.fused
        self.fused = minimax_h3_fused_ops
        self.rope_apply = apply_minimax_h3_rotary_emb
        self.blocks = model.transformer_blocks
        self.H = self.blocks[0].attn.heads
        if self.H % self.sp != 0:
            raise ValueError(f"{self.H} attention heads are not divisible by SP={self.sp}")
        self.h = self.H // self.sp
        self.d = self.blocks[0].attn.to_k.out_features // self.H
        self.pack_qkv = self._pack_qkv
        if self.sp > 1 and self.fused.ENABLED:
            self.pack_qkv = CompiledOp(self._pack_qkv, dynamic=True, fullgraph=True)

        fa3, fa2 = attention_utils.flash_backends(device)
        self.kv_backend = {"fa3": fa3, "fa2_kvcache": fa2}.get(runtime.attention)
        self.attention = partial(
            attention_utils.attention,
            fa_version=runtime.flash_version,
            attention_type="SDPA" if runtime.flash_version is None else "FLASH_ATTENTION",
        )

    def global_keys(self, session, shift):
        """Share the shifted global keys between condition prefill and target sampling."""
        if not shift:
            return session.g_k_native
        if session._g_rot_dt != shift:
            pos = session.g_pos.clone()
            pos[:, 0] += shift
            cos, sin = self.model.rope(pos)
            session._g_rot_k = [self.rope(k.view(1, -1, self.h, self.d), cos, sin)[0].flatten(1) for k in session.g_k]
            session._g_rot_dt = shift
        return session._g_rot_k

    def target(self, g, video, audio, temb, views, cos, sin, attn_fn):
        """Run the same joint forward with eager or CUDA graph attention."""
        m = self.model
        with torch.autocast("cuda", enabled=False):
            if g.nV_loc > 0 and g.nA_loc > 0:
                hv = m.proj_in(video[None].to(m.proj_in.weight.dtype)).to(DT)
                ha = m.audio_proj_in(audio[None].to(m.audio_proj_in.weight.dtype)).to(DT)
                h = torch.cat([hv, ha], dim=1)
            elif g.nV_loc > 0:
                h = m.proj_in(video[None].to(m.proj_in.weight.dtype)).to(DT)
            else:
                h = m.audio_proj_in(audio[None].to(m.audio_proj_in.weight.dtype)).to(DT)

        idx = g.adaln_idx if g.nA_loc > 0 else None
        for li in range(len(self.blocks)):
            h = self.block(li, h, views[li], idx, cos, sin, g.L, None, attn_fn=attn_fn)
        h = m.norm_out(h, temb, g.t_idx)

        with torch.autocast("cuda", enabled=False):
            if g.nV_loc > 0:
                out_v = m.proj_out(h[:, : g.nV_loc].to(m.proj_out.weight.dtype))[0].float()
            else:
                out_v = h.new_empty((0, 96), dtype=torch.float32)
            if g.nA_loc > 0:
                out_a = m.audio_proj_out(h[:, g.nV_loc :].to(m.audio_proj_out.weight.dtype))[0].float()
            else:
                out_a = h.new_empty((0, 32), dtype=torch.float32)
        return out_v, out_a

    def local(self, n: int) -> tuple[slice, list[int]]:
        lengths = shard_lengths(n, self.sp)
        start = sum(lengths[: self.r])
        return slice(start, start + lengths[self.r]), lengths

    def _pack_qkv(self, q, k, v):
        h, d = self.h, self.d
        out = q.new_empty(self.sp, q.shape[0], 3, h, d)
        out[:, :, 0] = q.view(q.shape[0], self.sp, h, d).permute(1, 0, 2, 3)
        out[:, :, 1] = k.view(k.shape[0], self.sp, h, d).permute(1, 0, 2, 3)
        out[:, :, 2] = v.view(v.shape[0], self.sp, h, d).permute(1, 0, 2, 3)
        return out.reshape(-1)

    def to_heads3(self, q, k, v, L: list[int]):
        if self.sp == 1:
            return q, k, v
        h, d = self.h, self.d
        send = self.pack_qkv(q[0], k[0], v[0])
        out_sizes = [n * 3 * h * d for n in L]
        recv = send.new_empty(sum(out_sizes))
        dist.all_to_all_single(
            recv,
            send,
            output_split_sizes=out_sizes,
            input_split_sizes=[L[self.r] * 3 * h * d] * self.sp,
            group=self.group,
        )
        y = recv.view(1, sum(L), 3, h, d)
        return y[:, :, 0], y[:, :, 1], y[:, :, 2]

    def to_rows(self, x, L: list[int]):
        if self.sp == 1:
            return x
        h, d = self.h, self.d
        send = x.reshape(-1)
        in_sizes = [n * h * d for n in L]
        recv = x.new_empty(self.sp * L[self.r] * h * d)
        dist.all_to_all_single(
            recv,
            send,
            output_split_sizes=[L[self.r] * h * d] * self.sp,
            input_split_sizes=in_sizes,
            group=self.group,
        )
        return recv.view(self.sp, L[self.r], h, d).permute(1, 0, 2, 3).reshape(1, L[self.r], self.H, d)

    def rope(self, x, cos, sin):
        return self.rope_apply(x, cos, sin)

    def attend(self, q, k, v):
        kv_k = k.view(1, -1, self.h, self.d)
        kv_v = v.view(1, -1, self.h, self.d)
        dense = self.kv_backend is not None and q.dtype == DT
        return self.attention(q, kv_k, kv_v, packed=not dense)

    def block(self, i: int, h, mods, index, cos, sin, L, keys_fn, attn_fn=None):
        from gwm_elysium.models.transformer_layers import select_rows

        fo = self.fused
        blk = self.blocks[i]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods
        pick = (lambda t: t) if index is None else (lambda t: select_rows(t, index))
        x = fo.modulate(blk.norm1(h), pick(scale_msa), pick(shift_msa))
        at = blk.attn
        if hasattr(at, "qkv8"):
            q, k, v = at.qkv8(x).chunk(3, dim=-1)
        else:
            q, k, v = at.to_q(x), at.to_k(x), at.to_v(x)
        q = at.norm_q(q.unflatten(-1, (self.H, -1)))
        k = at.norm_k(k.unflatten(-1, (self.H, -1)))
        v = v.unflatten(-1, (self.H, -1))
        q, k, v = self.to_heads3(q, k, v, L)
        q = self.rope(q, cos, sin)
        kr = self.rope(k, cos, sin)
        if attn_fn is not None:
            o = attn_fn(i, q, kr, v, k)
            if o is None:
                return None
        else:
            K, V = keys_fn(i, kr[0].flatten(1), v.contiguous()[0].flatten(1), k.contiguous()[0].flatten(1))
            o = self.attend(q, K, V)
        o = self.to_rows(o.type_as(q).contiguous(), L).flatten(2, 3)
        out = at.to_out[1](at.to_out[0](o))
        h = fo.gated_residual(h, pick(gate_msa), out)
        x = fo.modulate(blk.norm2(h), pick(scale_mlp), pick(shift_mlp))
        return fo.gated_residual(h, pick(gate_mlp), fo.feed_forward(blk.ff, x))

    def refine(self, x, past_kv):
        own = []
        for li, blk in enumerate(self.model.token_refiner.refiner_blocks):
            at = blk.attn
            y = blk.norm1(x)
            q = at.norm_q(at.to_q(y).unflatten(-1, (at.heads, -1)))
            k = at.norm_k(at.to_k(y).unflatten(-1, (at.heads, -1)))
            v = at.to_v(y).unflatten(-1, (at.heads, -1))
            own.append((k[0].flatten(1), v[0].flatten(1)))
            K = torch.cat([kv[0] for kv in past_kv[li]] + [own[-1][0]]) if past_kv else own[-1][0]
            V = torch.cat([kv[1] for kv in past_kv[li]] + [own[-1][1]]) if past_kv else own[-1][1]
            o = self.attention(
                q,
                K.view(1, -1, at.heads, self.d),
                V.view(1, -1, at.heads, self.d),
                packed=True,
            )
            x = x + at.to_out[1](at.to_out[0](o.flatten(2, 3).type_as(q)))
            x = x + blk.ff(blk.norm2(x))
        return self.model.token_refiner.final_norm(x), own

"""Choose a FlashAttention split for partially occupied attention blocks."""

from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.version

from .dit_backends import cache_attention
from .dit_worker import DT, all_ranks, log


class AttentionSplit:
    def __init__(self, layers):
        self.dev, self.fa3 = layers.dev, layers.kv_backend
        self.rank, self.group, self.ranks = layers.rank, layers.group, layers.ranks
        self.r, self.sp = layers.r, layers.sp
        self.h, self.d = layers.h, layers.d
        self.enabled = getattr(layers.args, "attn_split", True) and layers.runtime.attention == "fa3"

    def _make_split(self, R, full, s, cap):
        dev = self.dev
        t0 = min(R, 128 * full)
        tail = R - t0
        cu_q = ([0, t0] if t0 else [0]) + [t0 + (j + 1) * tail for j in range(s)]
        nseq = len(cu_q) - 1
        return SimpleNamespace(
            t0=t0,
            tail=tail,
            s=s,
            cap=cap,
            maxq=max(t0, tail),
            cu_q=torch.tensor(cu_q, dtype=torch.int32, device=dev),
            cu_k=torch.zeros(nseq + 1, dtype=torch.int32, device=dev),
            used=torch.zeros(nseq, dtype=torch.int32, device=dev),
            qbuf=torch.empty(t0 + s * tail, self.h, self.d, dtype=DT, device=dev),
        )

    @staticmethod
    def set_bounds(p, L):
        b = [round(j * L / p.s) for j in range(p.s + 1)]
        cu_k, used = ([0], [L]) if p.t0 else ([], [])
        cu_k += b[:-1] + [0]
        used += [b[j + 1] - b[j] for j in range(p.s)]
        p.cu_k.copy_(torch.tensor(cu_k, dtype=torch.int32))
        p.used.copy_(torch.tensor(used, dtype=torch.int32))

    def attend(self, q, k, v, p):
        h, d = self.h, self.d
        qb = p.qbuf
        if p.t0:
            qb[: p.t0].copy_(q[: p.t0])
        qb[p.t0 :].view(p.s, p.tail, h, d).copy_(q[p.t0 :].unsqueeze(0).expand(p.s, -1, -1, -1))
        out, lse, *_ = self.fa3._flash_attn_forward(
            qb,
            k,
            v,
            None,
            None,
            None,
            None,
            p.cu_q,
            p.cu_k,
            None,
            None,
            p.used,
            p.maxq,
            p.cap,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            d**-0.5,
            False,
        )
        res = torch.empty_like(q)
        if p.t0:
            res[: p.t0] = out[: p.t0]
        w = torch.softmax(lse[:, p.t0 :].view(h, p.s, p.tail).permute(1, 2, 0), dim=0).unsqueeze(-1)
        res[p.t0 :] = (out[p.t0 :].view(p.s, p.tail, h, d).float() * w).sum(0).to(DT)
        return res

    def plan(self, R, L, cap):
        if not self.enabled:
            return None
        version = getattr(self.fa3, "__version__", "unknown")
        key = f"{torch.cuda.get_device_name(self.dev)}|{torch.__version__}|{torch.version.cuda}|{version}|{R},{L},{cap},{self.h},{self.d}"
        cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "gwm_elysium"
        path = cache_dir / "attn_split.json"
        choice = torch.zeros(2, dtype=torch.int64, device=self.dev)
        if self.r == 0:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    table = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    table = {}
                if key not in table:
                    table[key] = self._tune_split(R, L, cap)
                    tmp = path.with_name(f"{path.name}.{os.getpid()}")
                    tmp.write_text(json.dumps(table, indent=1), encoding="utf-8")
                    os.replace(tmp, path)
                choice[0], choice[1] = table[key]
                log(self.rank, f"attn split R={R} L={L} h={self.h}: {table[key]}")
            except (OSError, ValueError, RuntimeError, TypeError, AttributeError) as e:
                log(self.rank, f"attn split tuning fallback ({e}) -> disabled for R={R}")
                choice[0], choice[1] = -(-R // 128), 1
        if self.sp > 1 and self.group is not None:
            dist.broadcast(choice, src=self.ranks[0], group=self.group)
        full, s = int(choice[0]), int(choice[1])
        if s <= 1:
            return None
        # Verify private FA3 signature works on every rank even on cache hit
        ok = 1
        p = None
        try:
            p = self._make_split(R, full, s, cap)
            self.set_bounds(p, L)
            q, k, v, seq = self.inputs(R, L, cap)
            probe = self.attend(q, k, v, p)
            reference = cache_attention(self.fa3, 3, q[None], k[None], v[None], seq)[0]
            ok = torch.allclose(probe, reference, rtol=0, atol=1e-2)
        except (OSError, ValueError, RuntimeError, TypeError, AttributeError) as e:
            if self.r == 0:
                log(self.rank, f"attn split runtime probe failed ({e}) -> standard FA3 kvcache")
            ok = 0
        return p if all_ranks(ok, self.dev, self.group) else None

    def inputs(self, R, L, cap):
        rng = torch.Generator(device=self.dev).manual_seed(17)
        q, k, v = [
            torch.randn(rows, self.h, self.d, generator=rng, device=self.dev, dtype=DT) for rows in (R, cap, cap)
        ]
        seq = torch.tensor([L], dtype=torch.int32, device=self.dev)
        return q, k, v, seq

    def _tune_split(self, R, L, cap):
        h, dev = self.h, self.dev
        mt = -(-R // 128)
        try:
            q, k, v, seq = self.inputs(R, L, cap)

            def bench(fn, n=25):
                for _ in range(4):
                    fn()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize(dev)
                a.record()
                for _ in range(n):
                    fn()
                b.record()
                torch.cuda.synchronize(dev)
                return a.elapsed_time(b) / n

            ref_fn = partial(cache_attention, self.fa3, 3, q[None], k[None], v[None], seq)
            ref, best = ref_fn()[0], (bench(ref_fn), mt, 1)
            t_ref = best[0]
            nsm = torch.cuda.get_device_properties(dev).multi_processor_count
            waves = {(w * nsm) // h for w in (1, 2, 3, 4)}
            for full in sorted({f for f in {mt - 1, mt - 2, mt - 4, mt - 8, 16, 0} | waves if 0 <= f < mt}):
                for s in (2, 3, 4, 6, 8):
                    p = self._make_split(R, full, s, cap)
                    self.set_bounds(p, L)
                    fn = partial(self.attend, q, k, v, p)
                    if not torch.allclose(fn(), ref, rtol=0, atol=1e-2):
                        continue
                    t = bench(fn)
                    if t < best[0]:
                        best = (t, full, s)
            return list(best[1:]) if best[0] < 0.97 * t_ref else [mt, 1]
        except (RuntimeError, TypeError, AttributeError):
            return [mt, 1]

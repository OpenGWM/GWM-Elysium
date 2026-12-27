"""A seek-free fMP4 byte buffer for PyAV output and WebSocket readers."""

from collections import deque
from struct import unpack_from
from threading import Condition


def boxes(data):
    """Yield complete ISO BMFF boxes, keeping a split header or payload for the next write."""
    start = 0
    while len(data) - start >= 8:
        size, name = unpack_from(">I4s", data, start)
        header = 8
        if size == 1:
            header = 16
            if len(data) - start < header:
                return
            (size,) = unpack_from(">Q", data, start + 8)
        if size < header or start + size > len(data):
            return
        yield name, start + header, start + size
        start += size


def starts_with_keyframe(moof: bytes | bytearray) -> bool:
    """Read the first video sample flags emitted by our muxer (video track 1).

    A trun can override the tfhd default for its first sample or all samples.
    The non-sync flag is bit 16 of the resulting sample flags.
    """
    for name, start, end in boxes(moof):
        if name != b"traf":
            continue
        track = moof[start:end]
        sample_flags = 0
        for kind, body, _ in boxes(track):
            flags, value = unpack_from(">II", track, body)
            pos = body + 8
            if kind == b"tfhd":
                if value != 1:
                    break
                if flags & 0x20:
                    # Skip optional base offset, description index, duration and sample size.
                    pos += 8 * (flags & 1) + 4 * (flags & 0x1A).bit_count()
                    (sample_flags,) = unpack_from(">I", track, pos)
            elif kind == b"trun" and value:
                pos += 4 * (flags & 1)
                if flags & 4:
                    (sample_flags,) = unpack_from(">I", track, pos)
                elif flags & 0x400:
                    pos += 4 * (flags & 0x300).bit_count()
                    (sample_flags,) = unpack_from(">I", track, pos)
                return not (sample_flags & 0x10000)
    return False


class FragmentBuffer:
    """Keep the initialization segment and a rolling window of complete groups of pictures."""

    def __init__(self, max_ring_bytes: int, max_read_bytes: int):
        self.max_ring_bytes = max_ring_bytes
        self.max_read_bytes = max_read_bytes
        self.cond = Condition()
        self.closed = False
        self.pending = bytearray()
        self.init = bytearray()
        self.moof = b""
        self.sync = False
        self.fragments: deque[tuple[int, bytes]] = deque()
        self.keyframes: deque[int] = deque()
        self.expired: deque[int] = deque(maxlen=4096)
        self.available = 0
        self.written = 0

    def write(self, data: bytes) -> int:
        """An FFmpeg write can split an ISO box or combine several boxes."""
        with self.cond:
            self.written += len(data)
            self.pending.extend(data)
            consumed = 0
            for name, body, end in boxes(self.pending):
                if name == b"moof":
                    self.moof = bytes(self.pending[consumed:end])
                    self.sync = starts_with_keyframe(self.pending[body:end])
                elif name in (b"ftyp", b"moov"):
                    self.init.extend(self.pending[consumed:end])
                    self.available = len(self.init)
                else:
                    # Pair each moof with its mdat before exposing it to readers.
                    fragment = self.moof + bytes(self.pending[consumed:end])
                    if self.sync:
                        self.keyframes.append(self.available)
                    self.fragments.append((self.available, fragment))
                    self.available += len(fragment)
                    self.moof, self.sync = b"", False
                consumed = end
            del self.pending[:consumed]
            while len(self.keyframes) > 1 and self.available - self.keyframes[0] > self.max_ring_bytes:
                self.keyframes.popleft()
                while self.fragments and self.fragments[0][0] < self.keyframes[0]:
                    start, _ = self.fragments.popleft()
                    self.expired.append(start)
            self.cond.notify_all()
        return len(data)

    def tell(self):
        return self.written

    def read_from(self, offset: int, timeout: float = 0.5) -> tuple[bytes, int, bool]:
        """Read from a monotonic cursor. Only resume at a keyframe after eviction."""
        with self.cond:
            self.cond.wait_for(lambda: self.available > offset or self.closed, timeout)
            out = self.init[offset : offset + self.max_read_bytes]
            offset += len(out)
            if self.fragments and len(self.init) <= offset < self.fragments[0][0]:
                if offset != len(self.init) and offset not in self.expired:
                    raise RuntimeError("Reader fell behind mid-fragment, reconnect to resume")
                offset = self.fragments[0][0]
            for start, data in self.fragments:
                remaining = self.max_read_bytes - len(out)
                if not remaining:
                    break
                if start + len(data) <= offset:
                    continue
                pos = offset - start
                piece = data[pos : pos + remaining]
                out.extend(piece)
                offset += len(piece)
            return bytes(out), offset, self.closed and offset == self.available

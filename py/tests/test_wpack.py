"""
Comprehensive test suite for Pillar 4: ``.wpack`` Packed Dataset Bundles &
S3/HTTP Range-GET in Python (``py/wshard/wpack.py``).

Covers:
  1. Constants, types, FileRangeReader (pread + fallback), MmapRangeReader
  2. Dedicated WPackWriter monotonic fixed-point layout & pack -> unpack bit-exactness
  3. Real PushT corpus (/home/omen/wsrl-lab/pusht-wshard/wshard/) pack -> verify -> unpack
  4. Generic Shard v2 verification (wshard.cli.cmd_verify --strict) & Go OpenShard interop
  5. Real local HTTP Range-GET server (RFC 7233 206 Partial Content):
       - <= 2 HTTP requests & < 5% bytes transferred on WPackReader startup
       - <= 3 HTTP requests & tiny byte fraction on selective load_episode
       - Fail-closed rejection of 200 full-file responses, bad Content-Range, non-HTTP URLs
  6. Enclosing-GOP read_video_frames (H.264 & MJPEG + WVID v1) over HTTP Range-GET
  7. Security & fail-closed negative tests (duplicate episode_id, ../ path traversal,
     symlink escape, byte-flip & re-sealed tamper, out-of-bounds/unaligned/overlapping
     pack_index entries, unsealed wshard rejection)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import textwrap
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
import xxhash

from wshard import (
    Channel,
    CompressionType,
    DType,
    Episode,
    Modality,
    Provenance,
    episode_identity,
    load_wshard,
    save_wshard,
    verify_identity,
)
from wshard._canonjson import canon_json, from_json_loose
from wshard.cli import cmd_verify
from wshard.wpack import (
    MAX_PACK_EPISODES,
    MAX_PACK_INDEX_BYTES,
    PACK_INDEX_BLOCK,
    SHARD_ROLE_WPACK,
    WPACK_ALIGNMENT,
    WPACK_SCHEMA,
    FileRangeReader,
    HttpRangeReader,
    MmapRangeReader,
    PackEpisodeEntry,
    RangeReader,
    WPackReader,
    WPackWriter,
    pack_wshards,
    unpack_wpack,
)
from wshard.wshard import (
    CONTENT_TYPE_BLOB,
    CONTENT_TYPE_JSON,
    CONTENT_TYPE_VIDEO,
    DEFAULT_ALIGNMENT,
    HEADER_SIZE,
    IDENTITY_BLOCK,
    INDEX_ENTRY_SIZE,
    MAGIC,
    ROLE_WSHARD,
    SHARD_FLAG_HAS_CHECKSUMS,
    SHARD_FLAG_HAS_CONTENT_TYPES,
    VERSION,
    _identity_block,
    _meta_block,
    _parse_and_validate_entries,
    _parse_and_validate_header,
    _parse_index_entry,
    compute_crc32,
)

_PUSHT_DIR = Path("/home/omen/wsrl-lab/pusht-wshard/wshard")
_REPO_ROOT = Path(__file__).resolve().parents[2]
_GO_MODULE_DIR = _REPO_ROOT / "go"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _go_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("GOCACHE", "/tmp/go-build-cache")
    env.setdefault("GOTMPDIR", "/tmp")
    return env


def _make_episode(
    ep_id: str,
    T: int = 32,
    *,
    image_hw: Tuple[int, int] = (64, 64),
    seed: int = 0,
) -> Episode:
    rng = np.random.default_rng(seed)
    ep = Episode(id=ep_id, env_id="sim/test_v0", length=T)
    # Incompressible pseudo-random RGB frames so selective reads save >98% bandwidth
    ep.observations["rgb"] = Channel(
        name="rgb",
        dtype=DType.UINT8,
        shape=[image_hw[0], image_hw[1], 3],
        data=rng.integers(0, 256, size=(T, image_hw[0], image_hw[1], 3), dtype=np.uint8),
        modality=Modality.RGB,
    )
    ep.observations["state"] = Channel(
        name="state",
        dtype=DType.FLOAT32,
        shape=[6],
        data=rng.standard_normal((T, 6)).astype(np.float32),
        modality=Modality.PROPRIOCEPTION,
    )
    ep.actions["ctrl"] = Channel(
        name="ctrl",
        dtype=DType.FLOAT32,
        shape=[4],
        data=np.linspace(-1.0, 1.0, T * 4, dtype=np.float32).reshape(T, 4),
    )
    ep.rewards = Channel(
        name="reward",
        dtype=DType.FLOAT32,
        shape=[],
        data=np.arange(T, dtype=np.float32) * 0.1,
    )
    dones = np.zeros(T, dtype=np.bool_)
    dones[-1] = True
    ep.terminations = Channel(name="done", dtype=DType.BOOL, shape=[], data=dones)
    ep.provenance = Provenance(run_id="test-wpack", epoch=1, first_seq=0, last_seq=T - 1)
    return ep


def _build_custom_wpack(
    pack_doc_bytes: bytes,
    raw_episodes: List[Tuple[str, int, bytes]],
    *,
    role: int = SHARD_ROLE_WPACK,
    alignment: int = WPACK_ALIGNMENT,
    entry0_name: str = PACK_INDEX_BLOCK,
) -> bytes:
    """Low-level helper to craft adversarial .wpack containers for negative security tests."""
    entry_names = [entry0_name] + [name for name, _, _ in raw_episodes]
    entry_count = len(entry_names)
    st = bytearray()
    name_offs = []
    name_lens = []
    for n in entry_names:
        nb = n.encode("utf-8")
        name_offs.append(len(st))
        name_lens.append(len(nb))
        st.extend(nb)

    st_off = HEADER_SIZE + entry_count * INDEX_ENTRY_SIZE
    ds_off = (st_off + len(st) + 63) & ~63

    # Assemble data buffer starting at ds_off
    e0_end = ds_off + len(pack_doc_bytes)
    max_end = e0_end
    for _, off, payload in raw_episodes:
        max_end = max(max_end, off + len(payload))

    file_buf = bytearray(max_end)
    file_buf[0:4] = MAGIC
    file_buf[4] = VERSION
    file_buf[5] = role
    struct.pack_into(
        "<H", file_buf, 6, SHARD_FLAG_HAS_CHECKSUMS | SHARD_FLAG_HAS_CONTENT_TYPES
    )
    file_buf[8] = alignment
    file_buf[9] = 0
    struct.pack_into("<H", file_buf, 10, INDEX_ENTRY_SIZE)
    struct.pack_into("<I", file_buf, 12, entry_count)
    struct.pack_into("<Q", file_buf, 16, st_off)
    struct.pack_into("<Q", file_buf, 24, ds_off)
    struct.pack_into("<Q", file_buf, 32, 0)
    struct.pack_into("<Q", file_buf, 40, max_end)

    file_buf[st_off : st_off + len(st)] = st
    file_buf[ds_off : ds_off + len(pack_doc_bytes)] = pack_doc_bytes

    def _put_entry(idx: int, name: str, off: int, data: bytes, ct: int) -> None:
        base = HEADER_SIZE + idx * INDEX_ENTRY_SIZE
        struct.pack_into(
            "<Q", file_buf, base + 0, xxhash.xxh64(name.encode("utf-8")).intdigest()
        )
        struct.pack_into("<I", file_buf, base + 8, name_offs[idx])
        struct.pack_into("<H", file_buf, base + 12, name_lens[idx])
        struct.pack_into("<H", file_buf, base + 14, 0)
        struct.pack_into("<Q", file_buf, base + 16, off)
        struct.pack_into("<Q", file_buf, base + 24, len(data))
        struct.pack_into("<Q", file_buf, base + 32, len(data))
        struct.pack_into("<I", file_buf, base + 40, compute_crc32(data))
        struct.pack_into("<H", file_buf, base + 44, ct)

    _put_entry(0, entry0_name, ds_off, pack_doc_bytes, CONTENT_TYPE_JSON)
    for i, (name, off, payload) in enumerate(raw_episodes):
        file_buf[off : off + len(payload)] = payload
        _put_entry(1 + i, name, off, payload, CONTENT_TYPE_BLOB)

    return bytes(file_buf)


# ============================================================
# Local RFC 7233 HTTP Range Server Fixture
# ============================================================


class _RFC7233RangeHandler(BaseHTTPRequestHandler):
    """Strict RFC 7233 HTTP Range server supporting 206 Partial Content & fault modes."""

    payload: bytes = b""
    mode: str = "206"  # "206" | "force_200" | "bad_content_range" | "short_body" | "redirect_file"
    server_requests: List[Tuple[str, Optional[str]]] = []
    lock = threading.Lock()

    def log_message(self, format: str, *args: object) -> None:
        pass  # silent in pytest output

    def do_HEAD(self) -> None:
        with self.lock:
            self.server_requests.append(("HEAD", self.headers.get("Range")))
        self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self) -> None:
        range_hdr = self.headers.get("Range")
        with self.lock:
            self.server_requests.append(("GET", range_hdr))

        if self.mode == "redirect_file":
            self.send_response(302)
            self.send_header("Location", "file:///etc/passwd")
            self.end_headers()
            return

        if self.mode == "force_200" or not range_hdr:
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.payload)))
            self.end_headers()
            try:
                self.wfile.write(self.payload)
            except BrokenPipeError:
                pass
            return

        m = re.match(r"^bytes=(\d+)-(\d+)$", range_hdr.strip())
        if not m:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{len(self.payload)}")
            self.end_headers()
            return

        start = int(m.group(1))
        end = int(m.group(2))
        total = len(self.payload)
        if start > end or start >= total or end >= total:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{total}")
            self.end_headers()
            return

        body = self.payload[start : end + 1]
        if self.mode == "short_body" and len(body) > 4:
            body = body[:-2]

        self.send_response(206)
        self.send_header("Accept-Ranges", "bytes")
        if self.mode == "bad_content_range":
            self.send_header("Content-Range", f"bytes {start + 1}-{end}/{total}")
        else:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _RangeServerContext:
    def __init__(self, data: bytes, mode: str = "206") -> None:
        handler_cls = type(
            "BoundRangeHandler",
            (_RFC7233RangeHandler,),
            {
                "payload": data,
                "mode": mode,
                "server_requests": [],
                "lock": threading.Lock(),
            },
        )
        self.handler_cls = handler_cls
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/dataset.wpack"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_RangeServerContext":
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5.0)


# ============================================================
# 1. Constants & RangeReader Implementations
# ============================================================


def test_constants_match_spec():
    assert SHARD_ROLE_WPACK == 0x09
    assert WPACK_SCHEMA == "wshard.pack.v1"
    assert WPACK_ALIGNMENT == 64
    assert MAX_PACK_EPISODES == 1_000_000
    assert MAX_PACK_INDEX_BYTES == 512 * 1024 * 1024


def test_file_and_mmap_range_readers_and_telemetry(tmp_path, monkeypatch):
    p = tmp_path / "blob.bin"
    payload = bytes(range(256)) * 40  # 10,240 bytes
    p.write_bytes(payload)

    for reader_cls in (FileRangeReader, MmapRangeReader):
        with reader_cls(p) as r:
            assert isinstance(r, RangeReader)
            assert r.size() == len(payload)
            assert r.request_count == 0
            assert r.bytes_read == 0

            c1 = r.read_range(100, 64)
            assert c1 == payload[100:164]
            assert r.request_count == 1
            assert r.bytes_read == 64

            c2 = r.read_range(0, 0)
            assert c2 == b""
            assert r.request_count == 1
            assert r.bytes_read == 64

            with pytest.raises(ValueError, match="Negative"):
                r.read_range(-1, 10)
            with pytest.raises(ValueError, match="exceeds"):
                r.read_range(len(payload) - 4, 8)

        with pytest.raises(ValueError, match="closed"):
            r.read_range(0, 4)

    # Also test FileRangeReader seek+read fallback when os.pread is absent
    monkeypatch.delattr(os, "pread", raising=False)
    with FileRangeReader(p) as r_fb:
        assert r_fb.read_range(512, 128) == payload[512:640]
        assert r_fb.request_count == 1
        assert r_fb.bytes_read == 128

    # Empty 0-byte file on MmapRangeReader does not crash mmap(0)
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    with MmapRangeReader(empty) as r_emp:
        assert r_emp.size() == 0
        assert r_emp.read_range(0, 0) == b""
        with pytest.raises(ValueError, match="exceeds"):
            r_emp.read_range(0, 1)


# ============================================================
# 2. Pack -> Unpack Bit-Exactness & UTF-8 Sort / Fixed-Point
# ============================================================


@pytest.mark.parametrize(
    "compress_index", [CompressionType.ZSTD, CompressionType.NONE]
)
def test_pack_unpack_bit_exact_and_utf8_order(tmp_path, compress_index):
    src_dir = tmp_path / "src"
    src_dir.mkdir()

    # Deliberately out-of-order filenames + non-ASCII UTF-8 IDs + mixed shard compression
    specs = [
        ("file_0.wshard", "ep_zeta", CompressionType.ZSTD, 20),
        ("file_1.wshard", "ep_alpha", CompressionType.NONE, 18),
        ("file_2.wshard", "ep_\u00e9clair", CompressionType.LZ4, 24),
        ("file_3.wshard", "ep_beta", CompressionType.ZSTD, 15),
    ]
    orig_hashes: Dict[str, str] = {}
    orig_identities: Dict[str, str] = {}

    for fname, ep_id, comp, T in specs:
        ep = _make_episode(ep_id, T=T, image_hw=(32, 32), seed=len(ep_id))
        fpath = src_dir / fname
        save_wshard(ep, fpath, compression=comp)
        orig_hashes[ep_id] = _sha256_file(fpath)
        orig_identities[ep_id] = verify_identity(fpath)

    wpack_path = tmp_path / f"bundle_{compress_index.value}.wpack"
    writer = WPackWriter(wpack_path, verify=True, compress_index=compress_index)
    for sp in sorted(src_dir.glob("*.wshard")):
        writer.add_wshard(sp)
    out = writer.finalize()
    assert out == wpack_path
    assert writer.fixed_point_iterations <= 3

    expected_sorted_ids = sorted(
        [s[1] for s in specs], key=lambda s: s.encode("utf-8")
    )

    with WPackReader(wpack_path, use_mmap=True) as reader:
        assert len(reader) == 4
        assert reader.episode_ids() == expected_sorted_ids
        assert list(reader) == expected_sorted_ids
        assert len(reader.pack_identity) == 64
        assert reader.verify() == []

        for ep_id in expected_sorted_ids:
            assert ep_id in reader
            entry = reader.get_entry(ep_id)
            assert isinstance(entry, PackEpisodeEntry)
            assert entry.offset % WPACK_ALIGNMENT == 0
            assert entry.identity == orig_identities[ep_id]
            raw = reader.read_raw_wshard(ep_id)
            assert hashlib.sha256(raw).hexdigest() == orig_hashes[ep_id]

            loaded = reader.load_episode(ep_id, verify_identity=True)
            assert loaded.id == ep_id

    # Full unpack bit-for-bit sha256 verification
    unpack_dir = tmp_path / f"unpacked_{compress_index.value}"
    extracted = unpack_wpack(wpack_path, unpack_dir, verify=True)
    assert len(extracted) == 4
    for dst in extracted:
        ep_id = dst.stem
        assert _sha256_file(dst) == orig_hashes[ep_id]
        assert verify_identity(dst) == orig_identities[ep_id]

    # Selective unpack
    sub_dir = tmp_path / f"sub_{compress_index.value}"
    sub_extracted = unpack_wpack(
        wpack_path, sub_dir, episode_ids=["ep_beta", "ep_alpha"], verify=True
    )
    assert [p.name for p in sub_extracted] == ["ep_beta.wshard", "ep_alpha.wshard"]
    for dst in sub_extracted:
        assert _sha256_file(dst) == orig_hashes[dst.stem]


# ============================================================
# 3. Real PushT Corpus Roundtrip (episode_000000..000004)
# ============================================================


@pytest.mark.skipif(
    not _PUSHT_DIR.is_dir(), reason="Real PushT dataset not present on disk"
)
def test_real_pusht_pack_verify_unpack_bit_exact(tmp_path):
    pusht_files = [
        _PUSHT_DIR / f"episode_00000{i}.wshard" for i in range(5)
    ]
    for p in pusht_files:
        assert p.is_file(), f"Missing expected PushT shard {p}"

    orig_by_id: Dict[str, Tuple[str, str, Episode]] = {}
    for p in pusht_files:
        ep = load_wshard(p)
        orig_by_id[ep.id] = (_sha256_file(p), verify_identity(p), ep)

    wpack_path = tmp_path / "pusht_5.wpack"
    returned = pack_wshards(pusht_files, wpack_path, verify=True)
    assert returned == wpack_path

    with WPackReader(wpack_path, use_mmap=False) as reader:
        assert len(reader) == 5
        assert reader.verify() == []
        for ep_id, (want_sha, want_id, want_ep) in orig_by_id.items():
            entry = reader.get_entry(ep_id)
            assert entry.identity == want_id
            assert entry.length_T == want_ep.length
            assert entry.env_id == want_ep.env_id
            assert entry.offset % 64 == 0

            # Selective action/ctrl load on real PushT (header.flags == 0x0 with valid CRCs!)
            sel_ep = reader.load_episode(
                ep_id, channels=["ctrl"], lanes=["action"]
            )
            assert list(sel_ep.actions.keys()) == ["ctrl"]
            assert sel_ep.observations == {}
            np.testing.assert_array_equal(
                sel_ep.actions["ctrl"].data, want_ep.actions["ctrl"].data
            )

    out_dir = tmp_path / "pusht_unpacked"
    unpacked = unpack_wpack(wpack_path, out_dir, verify=True)
    assert len(unpacked) == 5
    for u in unpacked:
        want_sha, want_id, _ = orig_by_id[u.stem]
        assert _sha256_file(u) == want_sha
        assert verify_identity(u) == want_id

    # Also verify real PushT .wpack over RFC 7233 HTTP Range-GET!
    pusht_pack_bytes = wpack_path.read_bytes()
    with _RangeServerContext(pusht_pack_bytes, mode="206") as srv:
        http_rr = HttpRangeReader(srv.url)
        with WPackReader(http_rr) as http_reader:
            assert http_rr.request_count == 2
            assert http_rr.bytes_read < 0.05 * len(pusht_pack_bytes)

            req0 = http_rr.request_count
            bytes0 = http_rr.bytes_read
            ep_http = http_reader.load_episode(
                "lerobot_pusht_ep000002", channels=["ctrl"], lanes=["action"]
            )
            assert http_rr.request_count - req0 <= 3
            assert (http_rr.bytes_read - bytes0) < 0.01 * len(pusht_pack_bytes)
            np.testing.assert_array_equal(
                ep_http.actions["ctrl"].data,
                orig_by_id["lerobot_pusht_ep000002"][2].actions["ctrl"].data,
            )


# ============================================================
# 4. Generic Shard v2 CLI Verify & Go OpenShard Compatibility
# ============================================================


def test_wpack_passes_cli_verify_and_go_openshard(tmp_path):
    in_dir = tmp_path / "eps"
    in_dir.mkdir()
    for i in range(3):
        save_wshard(
            _make_episode(f"ep_{i:03d}", T=16, image_hw=(32, 32), seed=i),
            in_dir / f"ep_{i:03d}.wshard",
            compression=CompressionType.ZSTD,
        )

    wpack_path = tmp_path / "compat.wpack"
    pack_wshards(in_dir, wpack_path)

    # 1. Generic Python Shard v2 structural + CRC32C + xxHash64 --strict verification
    ns = argparse.Namespace(
        path=str(wpack_path), strict=True, identity=False, expected=None
    )
    assert cmd_verify(ns) == 0

    # 2. Structural header & index inspection
    raw = wpack_path.read_bytes()
    hdr = _parse_and_validate_header(
        raw[:HEADER_SIZE], len(raw), expected_role=SHARD_ROLE_WPACK
    )
    assert hdr["alignment"] == 64
    assert hdr["flags"] == (SHARD_FLAG_HAS_CHECKSUMS | SHARD_FLAG_HAS_CONTENT_TYPES)
    idx_end = HEADER_SIZE + hdr["entry_count"] * INDEX_ENTRY_SIZE
    st = raw[hdr["string_table_offset"] : hdr["data_section_offset"]]
    named = _parse_and_validate_entries(raw[HEADER_SIZE:idx_end], st, hdr, len(raw))
    assert [n for n, _ in named] == [
        "meta/pack_index",
        "ep/ep_000",
        "ep/ep_001",
        "ep/ep_002",
    ]
    assert named[0][1]["content_type"] == CONTENT_TYPE_JSON
    for _, e in named[1:]:
        assert e["content_type"] == CONTENT_TYPE_BLOB
        assert e["flags"] == 0
        assert e["disk_size"] == e["orig_size"]
        assert e["data_offset"] % 64 == 0

    # 3. Go shard.OpenShard compatibility probe
    if shutil.which("go") is None or not _GO_MODULE_DIR.exists():
        pytest.skip("Go toolchain or go module not available")

    probe = tmp_path / "openshard_wpack_probe.go"
    probe.write_text(
        textwrap.dedent(
            f"""
            package main

            import (
                "encoding/json"
                "fmt"
                "log"
                shard "github.com/phenomenon0/wshard/go/shard"
            )

            func main() {{
                r, err := shard.OpenShard({json.dumps(wpack_path.as_posix())})
                if err != nil {{
                    log.Fatalf("OpenShard failed: %v", err)
                }}
                defer r.Close()

                h := r.Header()
                if uint8(h.Role) != 0x09 || h.Alignment != 64 {{
                    log.Fatalf("unexpected header role=0x%02x align=%d", h.Role, h.Alignment)
                }}

                names := r.EntryNames()
                sizes := make([]int, len(names))
                for i := range names {{
                    data, err := r.ReadEntry(i)
                    if err != nil {{
                        log.Fatalf("ReadEntry(%d=%s) failed: %v", i, names[i], err)
                    }}
                    sizes[i] = len(data)
                }}

                out, err := json.Marshal(map[string]any{{
                    "names": names,
                    "sizes": sizes,
                }})
                if err != nil {{
                    log.Fatal(err)
                }}
                fmt.Println(string(out))
            }}
            """
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["go", "run", str(probe)],
        cwd=_GO_MODULE_DIR,
        check=True,
        capture_output=True,
        text=True,
        env=_go_env(),
    )
    res = json.loads(proc.stdout.strip())
    assert res["names"] == [
        "meta/pack_index",
        "ep/ep_000",
        "ep/ep_001",
        "ep/ep_002",
    ]
    for i, (_, e) in enumerate(named):
        assert res["sizes"][i] == e["orig_size"]


# ============================================================
# 5. Real Local HTTP Range-GET Server Tests (RFC 7233 206)
# ============================================================


def test_http_range_get_startup_and_selective_episode_load(tmp_path):
    in_dir = tmp_path / "http_eps"
    in_dir.mkdir()
    ref_ctrl: Dict[str, np.ndarray] = {}
    for i in range(6):
        ep_id = f"http_ep_{i:04d}"
        ep = _make_episode(ep_id, T=40, image_hw=(64, 64), seed=100 + i)
        ref_ctrl[ep_id] = ep.actions["ctrl"].data.copy()
        save_wshard(
            ep,
            in_dir / f"{ep_id}.wshard",
            compression=CompressionType.ZSTD,
        )

    wpack_path = tmp_path / "remote.wpack"
    pack_wshards(in_dir, wpack_path, compress_index=CompressionType.ZSTD)
    raw_pack = wpack_path.read_bytes()
    total_pack_bytes = len(raw_pack)
    assert total_pack_bytes > 2_000_000  # ~2.9 MB across 6 RGB episodes

    with _RangeServerContext(raw_pack, mode="206") as srv:
        http_rr = HttpRangeReader(srv.url, headers={"X-Test-Token": "ok"})
        with WPackReader(http_rr) as reader:
            # Startup MUST take <= 2 HTTP requests and transfer < 5% of pack!
            assert http_rr.request_count <= 2
            assert http_rr.request_count == 2
            assert http_rr.bytes_read < 0.05 * total_pack_bytes
            assert len(reader) == 6

            # Selective load_episode(channels=["ctrl"], lanes=["action"]):
            # MUST take <= 3 HTTP requests and transfer a tiny fraction (< 1%) of pack!
            req_before = http_rr.request_count
            bytes_before = http_rr.bytes_read

            ep = reader.load_episode(
                "http_ep_0003", channels=["ctrl"], lanes=["action"]
            )
            req_delta = http_rr.request_count - req_before
            bytes_delta = http_rr.bytes_read - bytes_before

            assert req_delta <= 3
            assert bytes_delta < 0.01 * total_pack_bytes
            assert ep.observations == {}
            assert ep.rewards is None
            assert ep.terminations is None
            np.testing.assert_array_equal(
                ep.actions["ctrl"].data, ref_ctrl["http_ep_0003"]
            )


def test_http_range_reader_fail_closed_modes(tmp_path):
    ep_path = tmp_path / "one.wshard"
    save_wshard(_make_episode("one", T=10), ep_path)
    wpack_path = tmp_path / "one.wpack"
    pack_wshards([ep_path], wpack_path)
    raw_pack = wpack_path.read_bytes()

    # 1. Non-HTTP scheme rejected
    with pytest.raises(ValueError, match="http:// or https://"):
        HttpRangeReader(f"file://{wpack_path}")

    # 2. Full-file 200 response on Range GET rejected (fail closed!)
    with _RangeServerContext(raw_pack, mode="force_200") as srv200:
        with pytest.raises(ValueError, match="206"):
            WPackReader(HttpRangeReader(srv200.url))

    # 3. Malformed/mismatched Content-Range rejected
    with _RangeServerContext(raw_pack, mode="bad_content_range") as srv_cr:
        with pytest.raises(ValueError, match="Content-Range"):
            WPackReader(HttpRangeReader(srv_cr.url))

    # 4. Short/truncated 206 body rejected
    with _RangeServerContext(raw_pack, mode="short_body") as srv_short:
        with pytest.raises(ValueError, match="expected"):
            WPackReader(HttpRangeReader(srv_short.url))

    # 5. Redirect to file:// rejected
    with _RangeServerContext(raw_pack, mode="redirect_file") as srv_redir:
        with pytest.raises(ValueError, match="failed"):
            WPackReader(HttpRangeReader(srv_redir.url))


# ============================================================
# 6. Enclosing-GOP Video Frame Seeks Inside .wpack Over HTTP
# ============================================================


def _build_video_wshard_bytes(
    ep_id: str,
    frames_rgb: np.ndarray,
    *,
    codec: str = "h264",
    gop_size: int = 10,
) -> bytes:
    """Build a valid v0.2 .wshard with ContentTypeVideo + WVID v1 index + meta/identity."""
    T, H, W, C = frames_rgb.shape
    assert C == 3

    packets: List[Tuple[bytes, bool, int]] = []
    codec_config_b64: Optional[str] = None

    if codec == "mjpeg":
        from PIL import Image

        for t in range(T):
            bio = io.BytesIO()
            Image.fromarray(frames_rgb[t], mode="RGB").save(bio, format="JPEG", quality=92)
            packets.append((bio.getvalue(), True, t * 33_333_333))
    else:
        import av

        ctx = av.CodecContext.create("libx264", "w")
        ctx.width = W
        ctx.height = H
        ctx.pix_fmt = "yuv420p"
        ctx.framerate = 30
        ctx.gop_size = gop_size
        ctx.max_b_frames = 0
        ctx.options = {"preset": "ultrafast", "crf": "18", "x264-params": f"keyint={gop_size}:min-keyint={gop_size}:scenecut=0:bframes=0:repeat-headers=1"}
        ctx.open()

        idx_out = 0
        for t in range(T):
            vf = av.VideoFrame.from_ndarray(frames_rgb[t], format="rgb24")
            vf.pts = t
            for pkt in ctx.encode(vf):
                raw_pkt = bytes(pkt)
                is_kf = bool(pkt.is_keyframe) or (idx_out % gop_size == 0)
                packets.append((raw_pkt, is_kf, idx_out * 33_333_333))
                idx_out += 1
        for pkt in ctx.encode(None):
            raw_pkt = bytes(pkt)
            is_kf = bool(pkt.is_keyframe) or (idx_out % gop_size == 0)
            packets.append((raw_pkt, is_kf, idx_out * 33_333_333))
            idx_out += 1

        if ctx.extradata:
            codec_config_b64 = base64.b64encode(bytes(ctx.extradata)).decode("ascii")

    assert len(packets) == T

    # Build raw bitstream & WVID v1 binary index (16B header + T * 32B records)
    bitstream = bytearray()
    wvid = bytearray(16 + 32 * T)
    struct.pack_into("<4sHHII", wvid, 0, b"WVID", 1, 32, T, 0)
    for i, (pkt_bytes, is_kf, pts_ns) in enumerate(packets):
        boff = len(bitstream)
        bitstream.extend(pkt_bytes)
        flags = 1 if (is_kf or i == 0) else 0
        struct.pack_into(
            "<IIqQII", wvid, 16 + i * 32, i, flags, pts_ns, boff, len(pkt_bytes), 0
        )

    video_meta: Dict[str, object] = {
        "codec": codec,
        "fps": 30,
        "gop_size": 1 if codec == "mjpeg" else gop_size,
        "height": H,
        "pix_fmt": "yuvj420p" if codec == "mjpeg" else "yuv420p",
        "width": W,
    }
    if codec_config_b64:
        video_meta["codec_config_b64"] = codec_config_b64

    blocks: Dict[str, bytes] = {}
    blocks["meta/wshard"] = _meta_block(
        {"endianness": "little", "format": "W-SHARD", "residual_edges": "pad", "version": "0.2"}
    )
    blocks["meta/episode"] = _meta_block(
        {
            "env_id": "sim/video",
            "episode_id": ep_id,
            "length_T": T,
            "timebase": {"dt_ns": 33333333, "tick_hz": 30, "type": "ticks"},
        }
    )
    blocks["meta/channels"] = _meta_block(
        {
            "channels": [
                {
                    "content_type": f"video/{codec}",
                    "dtype": "u8",
                    "id": "cam_front",
                    "index_block": "index/cam_front",
                    "length": T,
                    "modality": "video",
                    "shape": [H, W, 3],
                    "signal_block": "signal/cam_front",
                    "video": video_meta,
                }
            ]
        }
    )
    blocks["index/cam_front"] = bytes(wvid)
    blocks["signal/cam_front"] = bytes(bitstream)
    blocks["time/ticks"] = np.arange(T, dtype=np.int32).tobytes()
    blocks[IDENTITY_BLOCK] = _identity_block(blocks)

    sorted_names = sorted(blocks.keys())
    st = bytearray()
    soffs = {}
    for n in sorted_names:
        soffs[n] = len(st)
        st.extend(n.encode("utf-8"))

    st_off = HEADER_SIZE + len(sorted_names) * INDEX_ENTRY_SIZE
    pad = (DEFAULT_ALIGNMENT - ((st_off + len(st)) % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
    ds_off = st_off + len(st) + pad

    cur = ds_off
    boffs = {}
    for n in sorted_names:
        boffs[n] = cur
        sz = len(blocks[n])
        cur += sz + (DEFAULT_ALIGNMENT - (sz % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
    total_sz = cur

    hdr = bytearray(HEADER_SIZE)
    hdr[0:4] = MAGIC
    hdr[4] = VERSION
    hdr[5] = ROLE_WSHARD
    struct.pack_into("<H", hdr, 6, SHARD_FLAG_HAS_CHECKSUMS | SHARD_FLAG_HAS_CONTENT_TYPES)
    hdr[8] = DEFAULT_ALIGNMENT
    hdr[9] = 0
    struct.pack_into("<H", hdr, 10, INDEX_ENTRY_SIZE)
    struct.pack_into("<I", hdr, 12, len(sorted_names))
    struct.pack_into("<Q", hdr, 16, st_off)
    struct.pack_into("<Q", hdr, 24, ds_off)
    struct.pack_into("<Q", hdr, 32, 0)
    struct.pack_into("<Q", hdr, 40, total_sz)

    cts = {
        "signal/cam_front": CONTENT_TYPE_VIDEO,
        "index/cam_front": CONTENT_TYPE_BLOB,
        "meta/wshard": CONTENT_TYPE_JSON,
        "meta/episode": CONTENT_TYPE_JSON,
        "meta/channels": CONTENT_TYPE_JSON,
        IDENTITY_BLOCK: CONTENT_TYPE_JSON,
    }
    idx_buf = bytearray()
    for n in sorted_names:
        b = blocks[n]
        e = bytearray(INDEX_ENTRY_SIZE)
        struct.pack_into("<Q", e, 0, xxhash.xxh64(n.encode("utf-8")).intdigest())
        struct.pack_into("<I", e, 8, soffs[n])
        struct.pack_into("<H", e, 12, len(n.encode("utf-8")))
        struct.pack_into("<H", e, 14, 0)
        struct.pack_into("<Q", e, 16, boffs[n])
        struct.pack_into("<Q", e, 24, len(b))
        struct.pack_into("<Q", e, 32, len(b))
        struct.pack_into("<I", e, 40, compute_crc32(b))
        struct.pack_into("<H", e, 44, cts.get(n, 0))
        idx_buf.extend(e)

    out = bytearray()
    out.extend(hdr)
    out.extend(idx_buf)
    out.extend(st)
    out.extend(b"\x00" * pad)
    for n in sorted_names:
        b = blocks[n]
        out.extend(b)
        bpad = (DEFAULT_ALIGNMENT - (len(b) % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
        out.extend(b"\x00" * bpad)
    return bytes(out)


@pytest.mark.parametrize("codec", ["h264", "mjpeg"])
def test_read_video_frames_minimal_gop_over_http(tmp_path, codec):
    T, H, W = 30, 64, 64
    frames = np.zeros((T, H, W, 3), dtype=np.uint8)
    for t in range(T):
        # Distinct solid color band per frame so decoded RGB identifies exact frame t
        frames[t, :, :, 0] = (t * 8) % 256
        frames[t, :, :, 1] = (255 - t * 7) % 256
        frames[t, :, :, 2] = 120

    ep_path = tmp_path / f"vid_{codec}.wshard"
    ep_path.write_bytes(_build_video_wshard_bytes(f"vid_{codec}", frames, codec=codec, gop_size=10))
    assert verify_identity(ep_path)

    wpack_path = tmp_path / f"vid_{codec}.wpack"
    pack_wshards([ep_path], wpack_path)

    with _RangeServerContext(wpack_path.read_bytes(), mode="206") as srv:
        http_rr = HttpRangeReader(srv.url)
        with WPackReader(http_rr) as reader:
            req_after_init = http_rr.request_count
            assert req_after_init == 2

            # Request 2 frames inside GOP #1 [10..19] (with duplicate + reversed order)
            got = reader.read_video_frames(f"vid_{codec}", "cam_front", [15, 12, 15])
            assert got.shape == (3, H, W, 3)
            assert got.dtype == np.uint8
            np.testing.assert_array_equal(got[0], got[2])

            # Check lossy reconstruction accuracy (MAD < 8 levels on solid color frames)
            assert np.mean(np.abs(got[0].astype(np.int16) - frames[15].astype(np.int16))) < 8.0
            assert np.mean(np.abs(got[1].astype(np.int16) - frames[12].astype(np.int16))) < 8.0

            if codec == "h264":
                # 1 inner header + 1 coalesced (meta/channels + index/cam_front) + ONLY 1 GOP Range-GET!
                assert http_rr.request_count - req_after_init == 3

            # Empty index list returns (0, H, W, 3)
            emp = reader.read_video_frames(f"vid_{codec}", "cam_front", [])
            assert emp.shape == (0, H, W, 3)

            with pytest.raises(IndexError):
                reader.read_video_frames(f"vid_{codec}", "cam_front", [99])


# ============================================================
# 7. Security & Fail-Closed Negative Tests
# ============================================================


def test_reject_duplicate_episode_id_on_pack_and_read(tmp_path):
    p1 = tmp_path / "a.wshard"
    p2 = tmp_path / "b.wshard"
    save_wshard(_make_episode("same_id", T=6, seed=1), p1)
    save_wshard(_make_episode("same_id", T=8, seed=2), p2)

    with pytest.raises(ValueError, match="Duplicate episode_id"):
        pack_wshards([p1, p2], tmp_path / "dup.wpack")

    # Also forge duplicate episode_id directly in meta/pack_index
    raw1 = p1.read_bytes()
    id1 = verify_identity(p1)
    ds1 = struct.unpack_from("<Q", raw1, 24)[0]
    ep1_off = 2048
    ep2_off = (ep1_off + len(raw1) + 63) & ~63
    forged_doc = canon_json(
        from_json_loose(
            {
                "alignment": 64,
                "episode_count": 2,
                "episodes": [
                    {
                        "env_id": "e",
                        "episode_id": "same_id",
                        "header_bytes": ds1,
                        "identity": id1,
                        "length_T": 6,
                        "offset": ep1_off,
                        "size": len(raw1),
                    },
                    {
                        "env_id": "e",
                        "episode_id": "same_id",
                        "header_bytes": ds1,
                        "identity": id1,
                        "length_T": 6,
                        "offset": ep2_off,
                        "size": len(raw1),
                    },
                ],
                "schema": WPACK_SCHEMA,
            }
        )
    ).encode("utf-8")
    bad_pack = tmp_path / "forged_dup.wpack"
    bad_pack.write_bytes(
        _build_custom_wpack(
            forged_doc,
            [("ep/same_id", ep1_off, raw1), ("ep/same_id_2", ep2_off, raw1)],
        )
    )
    with pytest.raises(ValueError, match="Duplicate episode_id"):
        WPackReader(bad_pack)


def _strip_identity_block(wshard_bytes: bytes) -> bytes:
    """Create a valid structural v0.1 .wshard with meta/identity removed (legacy unsealed)."""
    from wshard.wshard import _read_blocks

    blocks = _read_blocks(wshard_bytes)
    blocks.pop(IDENTITY_BLOCK, None)
    sorted_names = sorted(blocks.keys())
    st = bytearray()
    soffs = {}
    for n in sorted_names:
        soffs[n] = len(st)
        st.extend(n.encode("utf-8"))
    st_off = HEADER_SIZE + len(sorted_names) * INDEX_ENTRY_SIZE
    pad = (DEFAULT_ALIGNMENT - ((st_off + len(st)) % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
    ds_off = st_off + len(st) + pad
    cur = ds_off
    boffs = {}
    for n in sorted_names:
        boffs[n] = cur
        sz = len(blocks[n])
        cur += sz + (DEFAULT_ALIGNMENT - (sz % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
    hdr = bytearray(HEADER_SIZE)
    hdr[0:4] = MAGIC
    hdr[4] = VERSION
    hdr[5] = ROLE_WSHARD
    struct.pack_into("<H", hdr, 6, SHARD_FLAG_HAS_CHECKSUMS)
    hdr[8] = DEFAULT_ALIGNMENT
    struct.pack_into("<H", hdr, 10, INDEX_ENTRY_SIZE)
    struct.pack_into("<I", hdr, 12, len(sorted_names))
    struct.pack_into("<Q", hdr, 16, st_off)
    struct.pack_into("<Q", hdr, 24, ds_off)
    struct.pack_into("<Q", hdr, 40, cur)
    idx = bytearray()
    for n in sorted_names:
        b = blocks[n]
        e = bytearray(INDEX_ENTRY_SIZE)
        struct.pack_into("<Q", e, 0, xxhash.xxh64(n.encode("utf-8")).intdigest())
        struct.pack_into("<I", e, 8, soffs[n])
        struct.pack_into("<H", e, 12, len(n.encode("utf-8")))
        struct.pack_into("<Q", e, 16, boffs[n])
        struct.pack_into("<Q", e, 24, len(b))
        struct.pack_into("<Q", e, 32, len(b))
        struct.pack_into("<I", e, 40, compute_crc32(b))
        idx.extend(e)
    out = bytearray(hdr) + idx + st + (b"\x00" * pad)
    for n in sorted_names:
        b = blocks[n]
        out.extend(b)
        out.extend(
            b"\x00"
            * ((DEFAULT_ALIGNMENT - (len(b) % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT)
        )
    return bytes(out)


def test_unsealed_wshard_rejected_by_default_and_allowed_only_when_explicit(tmp_path):
    sealed = tmp_path / "sealed.wshard"
    save_wshard(_make_episode("unsealed_ep", T=6), sealed)
    unsealed = tmp_path / "unsealed.wshard"
    unsealed.write_bytes(_strip_identity_block(sealed.read_bytes()))

    # verify=True rejects unsealed
    with pytest.raises(ValueError, match="meta/identity"):
        pack_wshards([unsealed], tmp_path / "fail1.wpack", verify=True)

    # verify=False ALSO rejects unsealed unless allow_unsealed=True!
    with pytest.raises(ValueError, match="allow_unsealed"):
        pack_wshards([unsealed], tmp_path / "fail2.wpack", verify=False)

    # Explicit allow_unsealed=True succeeds with empty identity ""
    ok_pack = pack_wshards(
        [unsealed], tmp_path / "allowed.wpack", verify=True, allow_unsealed=True
    )
    with WPackReader(ok_pack) as reader:
        assert reader.get_entry("unsealed_ep").identity == ""
        assert reader.verify() == []
        assert reader.load_episode("unsealed_ep").id == "unsealed_ep"
        # Requesting verify_identity=True on an unsealed episode MUST fail closed!
        with pytest.raises(ValueError, match="identity"):
            reader.load_episode("unsealed_ep", verify_identity=True)


@pytest.mark.parametrize(
    "malicious_id",
    [
        "../pwned",
        "../../etc/passwd",
        "subdir/escape",
        "..\\windows_escape",
        ".",
        "..",
        "bad\x00null",
    ],
)
def test_unpack_rejects_malicious_path_traversal_episode_ids(tmp_path, malicious_id):
    ep_file = tmp_path / "clean.wshard"
    save_wshard(_make_episode("clean", T=4), ep_file)
    raw = ep_file.read_bytes()
    ident = verify_identity(ep_file)
    ds = struct.unpack_from("<Q", raw, 24)[0]
    ep_off = 2048

    doc = canon_json(
        from_json_loose(
            {
                "alignment": 64,
                "episode_count": 1,
                "episodes": [
                    {
                        "env_id": "e",
                        "episode_id": malicious_id,
                        "header_bytes": ds,
                        "identity": ident,
                        "length_T": 4,
                        "offset": ep_off,
                        "size": len(raw),
                    }
                ],
                "schema": WPACK_SCHEMA,
            }
        )
    ).encode("utf-8")
    evil_pack = tmp_path / "evil.wpack"
    evil_pack.write_bytes(
        _build_custom_wpack(doc, [(f"ep/{malicious_id}", ep_off, raw)])
    )

    sandbox = tmp_path / "sandbox" / "out"
    with pytest.raises(ValueError, match="Unsafe episode_id"):
        unpack_wpack(evil_pack, sandbox)
    assert not (tmp_path / "sandbox" / "pwned.wshard").exists()
    assert not sandbox.exists()


def test_unpack_refuses_symlink_overwrite(tmp_path):
    ep_file = tmp_path / "victim.wshard"
    save_wshard(_make_episode("victim", T=4), ep_file)
    pack_path = tmp_path / "ok.wpack"
    pack_wshards([ep_file], pack_path)

    outside = tmp_path / "outside_secret.txt"
    outside.write_text("do_not_clobber", encoding="utf-8")

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "victim.wshard").symlink_to(outside)

    with pytest.raises(ValueError, match="symlink"):
        unpack_wpack(pack_path, out_dir)
    assert outside.read_text(encoding="utf-8") == "do_not_clobber"


def test_tampered_episode_caught_by_verify_load_and_unpack(tmp_path):
    ep_file = tmp_path / "ep0.wshard"
    save_wshard(
        _make_episode("ep0", T=16, seed=7), ep_file, compression=CompressionType.NONE
    )
    pack_path = tmp_path / "tamper.wpack"
    pack_wshards([ep_file], pack_path)

    # Case A: Flip 1 byte in embedded episode payload
    buf = bytearray(pack_path.read_bytes())
    with WPackReader(pack_path) as r0:
        entry = r0.get_entry("ep0")
    buf[entry.offset + entry.size - 16] ^= 0xFF
    tampered_pack = tmp_path / "tampered_byte.wpack"
    tampered_pack.write_bytes(bytes(buf))

    with WPackReader(tampered_pack) as r_bad:
        errs = r_bad.verify()
        assert len(errs) >= 1
        assert "ep0" in errs[0]
        with pytest.raises(ValueError):
            r_bad.load_episode("ep0", verify_identity=True)

    out_dir = tmp_path / "tampered_unpack"
    with pytest.raises(ValueError):
        unpack_wpack(tampered_pack, out_dir, verify=True)
    assert list(out_dir.glob("*")) == []  # zero partial/corrupt files left behind!

    # Case B: Attacker replaces entire embedded .wshard with a DIFFERENT valid sealed episode
    # of exact same byte size (valid inner CRCs & inner meta/identity, AND updates outer CRC32C!),
    # leaving only meta/pack_index.identity pointing to original episode!
    other_file = tmp_path / "ep0_evil.wshard"
    save_wshard(
        _make_episode("ep0", T=16, seed=999),
        other_file,
        compression=CompressionType.NONE,
    )
    evil_raw = other_file.read_bytes()
    assert len(evil_raw) == entry.size
    resealed_buf = bytearray(pack_path.read_bytes())
    resealed_buf[entry.offset : entry.offset + entry.size] = evil_raw
    # Update outer Entry[1] CRC32C
    struct.pack_into(
        "<I", resealed_buf, HEADER_SIZE + INDEX_ENTRY_SIZE + 40, compute_crc32(evil_raw)
    )
    resealed_pack = tmp_path / "resealed_swap.wpack"
    resealed_pack.write_bytes(bytes(resealed_buf))

    with WPackReader(resealed_pack) as r_swap:
        swap_errs = r_swap.verify()
        assert len(swap_errs) == 1
        assert "expected" in swap_errs[0]
        with pytest.raises(ValueError, match="expected"):
            r_swap.load_episode("ep0", verify_identity=True)


def test_malformed_and_out_of_bounds_pack_index_rejected(tmp_path):
    ep_file = tmp_path / "base.wshard"
    save_wshard(_make_episode("base", T=4), ep_file)
    raw = ep_file.read_bytes()
    ident = verify_identity(ep_file)
    ds = struct.unpack_from("<Q", raw, 24)[0]

    def _make_doc(episodes: list, schema: str = WPACK_SCHEMA, alignment: int = 64) -> bytes:
        return canon_json(
            from_json_loose(
                {
                    "alignment": alignment,
                    "episode_count": len(episodes),
                    "episodes": episodes,
                    "schema": schema,
                }
            )
        ).encode("utf-8")

    # 1. Unaligned offset (2052 % 64 != 0)
    p_unaligned = tmp_path / "unaligned.wpack"
    p_unaligned.write_bytes(
        _build_custom_wpack(
            _make_doc(
                [
                    {
                        "env_id": "e",
                        "episode_id": "base",
                        "header_bytes": ds,
                        "identity": ident,
                        "length_T": 4,
                        "offset": 2052,
                        "size": len(raw),
                    }
                ]
            ),
            [("ep/base", 2052, raw)],
        )
    )
    with pytest.raises(ValueError, match="64-byte aligned"):
        WPackReader(p_unaligned)

    # 2. Out-of-bounds episode size exceeding file size
    p_oob = tmp_path / "oob.wpack"
    p_oob.write_bytes(
        _build_custom_wpack(
            _make_doc(
                [
                    {
                        "env_id": "e",
                        "episode_id": "base",
                        "header_bytes": ds,
                        "identity": ident,
                        "length_T": 4,
                        "offset": 2048,
                        "size": len(raw) + 4096,
                    }
                ]
            ),
            [("ep/base", 2048, raw)],
        )
    )
    with pytest.raises(ValueError, match="exceeds .wpack file size"):
        WPackReader(p_oob)

    # 3. Overlapping episodes in pack_index
    ep1_off = 2048
    overlap_off = 2112  # < ep1_off + len(raw)
    p_ov = tmp_path / "overlap.wpack"
    p_ov.write_bytes(
        _build_custom_wpack(
            _make_doc(
                [
                    {
                        "env_id": "e",
                        "episode_id": "a",
                        "header_bytes": ds,
                        "identity": ident,
                        "length_T": 4,
                        "offset": ep1_off,
                        "size": len(raw),
                    },
                    {
                        "env_id": "e",
                        "episode_id": "b",
                        "header_bytes": ds,
                        "identity": ident,
                        "length_T": 4,
                        "offset": overlap_off,
                        "size": len(raw),
                    },
                ]
            ),
            [("ep/a", ep1_off, raw), ("ep/b", ep1_off + ((len(raw) + 63) & ~63), raw)],
        )
    )
    with pytest.raises(ValueError, match="overlaps"):
        WPackReader(p_ov)

    # 4. header_bytes > size
    p_hb = tmp_path / "bad_hb.wpack"
    p_hb.write_bytes(
        _build_custom_wpack(
            _make_doc(
                [
                    {
                        "env_id": "e",
                        "episode_id": "base",
                        "header_bytes": len(raw) + 64,
                        "identity": ident,
                        "length_T": 4,
                        "offset": 2048,
                        "size": len(raw),
                    }
                ]
            ),
            [("ep/base", 2048, raw)],
        )
    )
    with pytest.raises(ValueError, match="header_bytes"):
        WPackReader(p_hb)

    # 5. Wrong Entry[0] name_hash (not meta/pack_index)
    p_e0 = tmp_path / "bad_e0.wpack"
    p_e0.write_bytes(
        _build_custom_wpack(
            _make_doc(
                [
                    {
                        "env_id": "e",
                        "episode_id": "base",
                        "header_bytes": ds,
                        "identity": ident,
                        "length_T": 4,
                        "offset": 2048,
                        "size": len(raw),
                    }
                ]
            ),
            [("ep/base", 2048, raw)],
            entry0_name="ep/sneaky_first",
        )
    )
    with pytest.raises(ValueError, match="Entry\\[0\\]"):
        WPackReader(p_e0)

    # 6. Wrong Shard role (0x05 instead of 0x09)
    p_role = tmp_path / "bad_role.wpack"
    p_role.write_bytes(ep_file.read_bytes())
    with pytest.raises(ValueError, match="role"):
        WPackReader(p_role)

    # 7. Unknown lane on WPackReader.load_episode rejected before payload reads
    valid_pack = pack_wshards([ep_file], tmp_path / "valid.wpack")
    fr = FileRangeReader(valid_pack)
    with WPackReader(fr) as r_valid:
        req0 = fr.request_count
        with pytest.raises(ValueError, match="Unknown lane"):
            r_valid.load_episode("base", lanes=["not_a_valid_lane"])
        assert fr.request_count == req0

    # 8. Episode offset overlapping meta/pack_index (offset = 192 < e0_end)
    p_ov_idx = tmp_path / "overlap_pack_index.wpack"
    p_ov_idx.write_bytes(
        _build_custom_wpack(
            _make_doc(
                [
                    {
                        "env_id": "e",
                        "episode_id": "base",
                        "header_bytes": ds,
                        "identity": ident,
                        "length_T": 4,
                        "offset": 192,
                        "size": len(raw),
                    }
                ]
            ),
            [("ep/base", 2048, raw)],
        )
    )
    with pytest.raises(ValueError, match="overlaps header/pack_index"):
        WPackReader(p_ov_idx)


# ============================================================
# 8. v0.3 Bounded Metadata/WVID Cache, Fork Safety & Expanduser
# ============================================================


def test_v03_warm_video_seek_single_range_get_multicam_and_budget(tmp_path):
    """v0.3: warm WPackReader.read_video_frames uses 1 Range-GET/GOP (1.000x ratio),
    multi-cam shares meta/channels cache, and byte/entry caps evict cleanly."""
    from wshard.video import encode_video_channel

    T, H, W = 30, 64, 64
    frames_a = np.zeros((T, H, W, 3), dtype=np.uint8)
    frames_b = np.zeros((T, H, W, 3), dtype=np.uint8)
    for t in range(T):
        frames_a[t, :, :, 0] = (t * 8) % 256
        frames_b[t, :, :, 1] = (255 - t * 6) % 256

    ep = Episode(id="multicam_ep", env_id="v03_test", length=T)
    ep.observations["cam_a"] = encode_video_channel(
        "cam_a", frames_a, codec="h264", fps=30.0, gop_size=10, crf=20
    )
    ep.observations["cam_b"] = encode_video_channel(
        "cam_b", frames_b, codec="h264", fps=30.0, gop_size=10, crf=20
    )
    ep.observations["state"] = Channel(
        name="state", dtype=DType.FLOAT32, shape=[4], data=np.zeros((T, 4), dtype=np.float32)
    )
    ep_path = tmp_path / "multicam_ep.wshard"
    save_wshard(ep, ep_path)
    pack_path = pack_wshards([ep_path], tmp_path / "multicam.wpack")

    with _RangeServerContext(pack_path.read_bytes(), mode="206") as srv:
        http_rr = HttpRangeReader(srv.url)
        with WPackReader(http_rr) as reader:
            # Cold cam_a: 1 inner header + 1 coalesced (meta/channels + index/cam_a) + 1 GOP = 3
            req0 = http_rr.request_count
            got_cold = reader.read_video_frames("multicam_ep", "cam_a", [15])
            assert http_rr.request_count - req0 == 3

            # Warm cam_a: EXACTLY 1 Range-GET (ideal GOP bytes ONLY -> 1.000x ratio!)
            req1 = http_rr.request_count
            bytes1 = http_rr.bytes_read
            got_warm = reader.read_video_frames("multicam_ep", "cam_a", [25])
            assert http_rr.request_count - req1 == 1
            vidx_a = ep.observations["cam_a"].video_index
            kf, _off, ideal_len = vidx_a.enclosing_gop(25)
            assert kf == 20
            assert (http_rr.bytes_read - bytes1) == ideal_len

            # Warm empty indices: 0 Range-GETs!
            req2 = http_rr.request_count
            emp = reader.read_video_frames("multicam_ep", "cam_a", [])
            assert emp.shape == (0, H, W, 3)
            assert http_rr.request_count == req2

            # Cold cam_b on same episode reuses cached inner header AND cached meta/channels:
            # ONLY 2 Range-GETs (index/cam_b + GOP)!
            req3 = http_rr.request_count
            got_b = reader.read_video_frames("multicam_ep", "cam_b", [12])
            assert got_b.shape == (1, H, W, 3)
            assert http_rr.request_count - req3 == 2

            # Warm cam_b: 1 Range-GET!
            req4 = http_rr.request_count
            got_b2 = reader.read_video_frames("multicam_ep", "cam_b", [22])
            assert got_b2.shape == (1, H, W, 3)
            assert http_rr.request_count - req4 == 1

            # Warm selective load_episode reuses inner header cache (<= 1 Range-GET for state)!
            req5 = http_rr.request_count
            loaded_state = reader.load_episode("multicam_ep", channels=["state"])
            assert "state" in loaded_state.observations
            assert http_rr.request_count - req5 <= 2  # metadata + state (0 header RTT!)

            stats = reader.cache_stats()
            assert stats["video_hits"] >= 3
            assert stats["header_hits"] >= 2
            assert stats["channels_hits"] >= 1

            # Bit-exact parity between pooled and non-pooled decode
            got_unpooled = reader.read_video_frames(
                "multicam_ep", "cam_a", [15], use_decoder_pool=False
            )
            np.testing.assert_array_equal(got_cold, got_unpooled)

            # Reject bool indices strictly
            with pytest.raises(ValueError, match="int"):
                reader.read_video_frames("multicam_ep", "cam_a", [True])

            # Byte budget eviction & meta_cache_max_entries=0 disable
            reader.clear_caches()
            assert reader.cache_stats()["video_entries"] == 0

        http_rr2 = HttpRangeReader(srv.url)
        with WPackReader(http_rr2, meta_cache_max_entries=0) as uncached:
            r_a = http_rr2.request_count
            uncached.read_video_frames("multicam_ep", "cam_a", [15])
            assert http_rr2.request_count - r_a == 3
            r_b = http_rr2.request_count
            uncached.read_video_frames("multicam_ep", "cam_a", [25])
            assert http_rr2.request_count - r_b == 3


def test_v03_wpack_expanduser_and_fork_reset(tmp_path, monkeypatch):
    """v0.3: '~/' expands cleanly across WPackReader/FileRangeReader/MmapRangeReader/wshard
    and os.fork() resets locks & caches cleanly without deadlock."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ep = _make_episode("tilde_ep", T=8, seed=11)
    save_wshard(ep, "~/tilde_ep.wshard")
    assert verify_identity("~/tilde_ep.wshard")
    loaded = load_wshard("~/tilde_ep.wshard")
    assert loaded.id == "tilde_ep"

    pack_wshards(["~/tilde_ep.wshard"], "~/tilde.wpack")
    with WPackReader("~/tilde.wpack", use_mmap=True) as r:
        assert r.episode_ids() == ["tilde_ep"]
        assert r.load_episode("tilde_ep").id == "tilde_ep"
        assert r.cache_stats()["header_entries"] == 1
        # Simulate POSIX fork child callback
        r._reset_after_fork()
        assert r.cache_stats()["header_entries"] == 0
        assert r.load_episode("tilde_ep").id == "tilde_ep"
    with WPackReader("~/tilde.wpack", use_mmap=False) as r2:
        assert r2.episode_ids() == ["tilde_ep"]

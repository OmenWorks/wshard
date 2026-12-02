"""
wshard CLI — five subcommands for the W-SHARD episode format.

Usage:
    wshard inspect <path.wshard>
    wshard verify <path.wshard> [--strict]
    wshard convert <input> <output> [--input-format FMT] [--output-format FMT]
    wshard export <path.wshard> --format FMT [-o OUTPUT]
    wshard doctor
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# ANSI helpers (no external deps)
# ---------------------------------------------------------------------------
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RESET = "\033[0m"

# Disable colour when stdout is not a tty (e.g. piped into a file).
def _coloured(text: str, code: str) -> str:
    if sys.stdout.isatty():
        return f"{code}{text}{_RESET}"
    return text

def red(t: str) -> str:    return _coloured(t, _RED)
def green(t: str) -> str:  return _coloured(t, _GREEN)
def yellow(t: str) -> str: return _coloured(t, _YELLOW)


# ---------------------------------------------------------------------------
# Low-level W-SHARD header / index parser (no decompression)
# Used by `verify` to walk blocks without needing to import wshard internals.
# ---------------------------------------------------------------------------
_MAGIC = b"SHRD"
_HEADER_SIZE = 64
_INDEX_ENTRY_SIZE = 48

# EntryFlag bits (must match wshard.compress)
_BLOCK_FLAG_COMPRESSED = 0x0001
_BLOCK_FLAG_ZSTD       = 0x0002
_BLOCK_FLAG_LZ4        = 0x0004


def _read_header(data: bytes) -> dict:
    """Parse the 64-byte W-SHARD file header."""
    if len(data) < _HEADER_SIZE:
        raise ValueError(f"File too short for W-SHARD header ({len(data)} bytes)")
    if data[:4] != _MAGIC:
        raise ValueError(f"Not a W-SHARD file (magic={data[:4]!r})")
    version = data[4]
    role    = data[5]
    flags              = struct.unpack_from("<H", data, 6)[0]
    alignment          = data[8]
    compression_default = data[9]
    index_entry_size   = struct.unpack_from("<H", data, 10)[0]
    entry_count        = struct.unpack_from("<I", data, 12)[0]
    string_table_offset = struct.unpack_from("<Q", data, 16)[0]
    data_section_offset = struct.unpack_from("<Q", data, 24)[0]
    schema_offset       = struct.unpack_from("<Q", data, 32)[0]
    total_file_size     = struct.unpack_from("<Q", data, 40)[0]
    return dict(
        version=version,
        role=role,
        flags=flags,
        alignment=alignment,
        compression_default=compression_default,
        index_entry_size=index_entry_size,
        entry_count=entry_count,
        string_table_offset=string_table_offset,
        data_section_offset=data_section_offset,
        schema_offset=schema_offset,
        total_file_size=total_file_size,
    )


def _read_index_entries(data: bytes, hdr: dict) -> list[dict]:
    """Return a list of parsed index entry dicts."""
    es = hdr["index_entry_size"]
    n  = hdr["entry_count"]
    entries = []
    for i in range(n):
        off = _HEADER_SIZE + i * es
        e = data[off : off + es]
        if len(e) < 44:
            break
        entries.append(dict(
            name_hash  = struct.unpack_from("<Q", e, 0)[0],
            name_offset= struct.unpack_from("<I", e, 8)[0],
            name_len   = struct.unpack_from("<H", e, 12)[0],
            flags      = struct.unpack_from("<H", e, 14)[0],
            data_offset= struct.unpack_from("<Q", e, 16)[0],
            disk_size  = struct.unpack_from("<Q", e, 24)[0],
            orig_size  = struct.unpack_from("<Q", e, 32)[0],
            checksum   = struct.unpack_from("<I", e, 40)[0],
        ))
    return entries


def _resolve_names(data: bytes, hdr: dict, entries: list[dict]) -> list[tuple[str, dict]]:
    """Attach names (from string table) to each entry."""
    st_off = int(hdr["string_table_offset"])
    ds_off = int(hdr["data_section_offset"])
    st_size = ds_off - st_off
    string_table = data[st_off : st_off + st_size]
    named = []
    for e in entries:
        no = e["name_offset"]
        nl = e["name_len"]
        name = string_table[no : no + nl].decode("utf-8", errors="replace")
        named.append((name, e))
    return named


# ---------------------------------------------------------------------------
# `wshard inspect`
# ---------------------------------------------------------------------------

def cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1

    file_size = path.stat().st_size

    # Auto-detect .wpack (Shard v2 role == 0x09 at header byte 5)
    with open(path, "rb") as fh:
        hdr_prefix = fh.read(64)

    if len(hdr_prefix) >= 6 and hdr_prefix[:4] == b"SHRD" and hdr_prefix[5] == 0x09:
        from wshard.wpack import WPackReader
        try:
            with WPackReader(path) as pack:
                ep_target = getattr(args, "episode", None)
                if ep_target:
                    entry = pack.get_entry(ep_target)
                    ep = pack.load_episode(ep_target)
                    print(f"pack       : {path}")
                    print(f"episode id : {entry.episode_id!r}")
                    print(f"env id     : {entry.env_id!r}")
                    print(f"length     : {entry.length_T} timesteps")
                    print(f"offset     : {entry.offset:,} bytes (size={entry.size:,}, header={entry.header_bytes:,})")
                    print(f"identity   : {entry.identity}")
                    print(f"obs keys   : {sorted(ep.observations.keys())}")
                    print(f"action keys: {sorted(ep.actions.keys())}")
                    if ep.events:
                        print(f"events     : {sorted(ep.events.keys())}")
                    return 0

                ids = pack.episode_ids()
                print(f"path          : {path}")
                print(f"format        : W-SHARD Pack (.wpack, role=0x09)")
                print(f"file size     : {file_size:,} bytes")
                print(f"episodes      : {len(ids)}")
                print(f"pack identity : {pack.pack_identity}")
                print()
                print(f"{'episode_id':32s}  {'env_id':20s}  {'T':>7s}  {'offset':>12s}  {'size':>12s}  {'identity':16s}")
                print("-" * 109)
                for eid in ids[:50]:
                    e = pack.get_entry(eid)
                    print(
                        f"{e.episode_id[:32]:32s}  {e.env_id[:20]:20s}  {e.length_T:7d}"
                        f"  {e.offset:12,d}  {e.size:12,d}  {e.identity[:16]}"
                    )
                if len(ids) > 50:
                    print(f"... ({len(ids) - 50} more episodes)")
                return 0
        except Exception as exc:
            print(f"error: failed to inspect .wpack {path}: {exc}", file=sys.stderr)
            return 1

    # Load via public API — gives us Channel objects with dtype/shape/data.
    from wshard import load_wshard
    try:
        ep = load_wshard(path)
    except Exception as exc:
        print(f"error: failed to load {path}: {exc}", file=sys.stderr)
        return 1

    # Read only header + index + string table (never slurp multi-GB payloads).
    try:
        from wshard.wshard import (
            HEADER_SIZE as _WS_HDR_SIZE,
            INDEX_ENTRY_SIZE as _WS_ES,
            _parse_and_validate_header,
            _parse_and_validate_entries,
        )
        hdr = _parse_and_validate_header(hdr_prefix, file_size, expected_role=None)
        with open(path, "rb") as fh:
            fh.seek(_WS_HDR_SIZE)
            idx_bytes = fh.read(hdr["entry_count"] * _WS_ES)
            fh.seek(hdr["string_table_offset"])
            st = fh.read(hdr["data_section_offset"] - hdr["string_table_offset"])
        named_entries = _parse_and_validate_entries(idx_bytes, st, hdr, file_size)
        entry_by_name = {n: e for n, e in named_entries}
    except Exception:
        entry_by_name = {}

    total_blocks = len(entry_by_name)

    # Header
    print(f"path       : {path}")
    print(f"file size  : {file_size:,} bytes")
    print(f"blocks     : {total_blocks}")
    print(f"episode id : {ep.id!r}")
    print(f"env id     : {ep.env_id!r}")
    print(f"length     : {ep.length} timesteps")
    if "meta/identity" in entry_by_name:
        try:
            from wshard import episode_identity
            print(f"identity   : {episode_identity(path)}")
        except Exception:
            pass
    if ep.provenance is not None:
        print(f"provenance : run_id={ep.provenance.run_id!r} epoch={ep.provenance.epoch}")
    if getattr(ep, "overlay", None) is not None:
        print(f"overlay    : kind={ep.overlay.overlay_kind!r} parent={ep.overlay.parent_identity[:16]}...")
    print()

    col_w = (44, 8, 24, 10, 12)
    header_row = (
        f"{'block':{col_w[0]}s}"
        f"  {'dtype':{col_w[1]}s}"
        f"  {'shape':{col_w[2]}s}"
        f"  {'compressed':{col_w[3]}s}"
        f"  {'disk bytes':>{col_w[4]}s}"
    )
    print(header_row)
    print("-" * (sum(col_w) + 4 * 2))

    printed: set[str] = set()

    def _entry_info(block_name: str):
        e = entry_by_name.get(block_name)
        if e is None:
            return "-", "-"
        is_comp = bool(e["flags"] & _BLOCK_FLAG_COMPRESSED)
        return ("yes" if is_comp else "no"), f"{e['disk_size']:,}"

    def _fmt_shape(ch) -> str:
        if ch.data is None:
            return "?"
        return "x".join(str(s) for s in ch.data.shape)

    def _fmt_dtype(ch) -> str:
        if hasattr(ch.dtype, "name"):
            return ch.dtype.name.lower()
        return str(ch.dtype)

    def _print_row(full_block: str, dtype: str, shape: str) -> None:
        printed.add(full_block)
        comp, disk = _entry_info(full_block)
        print(
            f"{full_block:{col_w[0]}s}"
            f"  {dtype:{col_w[1]}s}"
            f"  {shape:{col_w[2]}s}"
            f"  {comp:{col_w[3]}s}"
            f"  {disk:>{col_w[4]}s}"
        )

    def _print_channel(block_prefix: str, name: str, ch) -> None:
        _print_row(f"{block_prefix}{name}", _fmt_dtype(ch), _fmt_shape(ch))

    for name, ch in sorted(ep.observations.items()):
        _print_channel("signal/", name, ch)
    for name, ch in sorted(ep.actions.items()):
        _print_channel("action/", name, ch)
    if ep.rewards is not None:
        _print_channel("", "reward", ep.rewards)
    if ep.terminations is not None:
        _print_channel("", "done", ep.terminations)
    if ep.truncations is not None:
        _print_channel("", "truncation", ep.truncations)

    # Prediction, uncertainty, and residual lanes
    for ch_id in sorted(ep.omens):
        for model_id in sorted(ep.omens[ch_id]):
            _print_channel("", f"omen/{ch_id}/{model_id}", ep.omens[ch_id][model_id])
    for ch_id in sorted(ep.uncerts):
        for model_id in sorted(ep.uncerts[ch_id]):
            for utype in sorted(ep.uncerts[ch_id][model_id]):
                _print_channel(
                    "",
                    f"uncert/{ch_id}/{model_id}/{utype}",
                    ep.uncerts[ch_id][model_id][utype],
                )
    for ch_id in sorted(ep.residuals):
        res = ep.residuals[ch_id]
        block_name = f"residual/{ch_id}/{res.type}"
        _print_row(block_name, "bits", f"{len(res.data)}B")

    # Time, event, meta, and any remaining blocks (index/*, meta/overlay, etc.)
    for prefix, tag in (
        ("time/", "(time)"),
        ("event/", "(event)"),
        ("meta/", "(meta)"),
    ):
        for block_name in sorted(n for n in entry_by_name if n.startswith(prefix) and n not in printed):
            _print_row(block_name, tag, "")

    for block_name in sorted(n for n in entry_by_name if n not in printed):
        _print_row(block_name, "(blob)", "")

    return 0


# ---------------------------------------------------------------------------
# `wshard verify`
# ---------------------------------------------------------------------------

_VERIFY_STREAM_CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming buffer for uncompressed blocks


def cmd_verify(args: argparse.Namespace) -> int:
    import hashlib
    from wshard.wshard import (
        HEADER_SIZE as _WS_HDR_SIZE,
        INDEX_ENTRY_SIZE as _WS_ES,
        IDENTITY_BLOCK as _WS_IDENTITY_BLOCK,
        SHARD_FLAG_HAS_CHECKSUMS as _WS_FLAG_HAS_CHECKSUMS,
        _parse_and_validate_header,
        _parse_and_validate_entries,
        _resolve_block_compression,
        _verify_identity_from_leaves,
    )
    from wshard.compress import decompress as _ws_decompress, MAX_DECOMPRESS_SIZE

    path = Path(args.path)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1

    import crc32c as _crc32c

    failures = 0
    checked  = 0
    need_identity = bool(getattr(args, "identity", False) or getattr(args, "expected", None))
    ident_bytes: bytes | None = None
    leaf_hashes: dict[str, str] = {}
    decoded_count = 0

    with open(path, "rb") as fh:
        file_size = os.fstat(fh.fileno()).st_size
        header_bytes = fh.read(_WS_HDR_SIZE)

        # Parse & validate header against SECURITY.md limits
        try:
            hdr = _parse_and_validate_header(header_bytes, file_size, expected_role=None)
        except ValueError as exc:
            print(f"FAIL  header: {exc}", file=sys.stderr)
            return 1

        print(f"W-SHARD version={hdr['version']} role=0x{hdr['role']:02x}  "
              f"entries={hdr['entry_count']}  file={file_size:,} bytes")

        try:
            index_size = hdr["entry_count"] * _WS_ES
            index_bytes = fh.read(index_size)
            st_off = hdr["string_table_offset"]
            st_size = hdr["data_section_offset"] - st_off
            fh.seek(st_off)
            st = fh.read(st_size)
            if len(st) != st_size:
                raise ValueError(
                    f"String table truncated: expected {st_size} bytes, got {len(st)}"
                )
            named = _parse_and_validate_entries(index_bytes, st, hdr, file_size)
        except Exception as exc:
            print(f"FAIL  index: {exc}", file=sys.stderr)
            return 1

        compression_default = hdr["compression_default"]
        header_flags = hdr["flags"]
        require_checksum = bool(header_flags & _WS_FLAG_HAS_CHECKSUMS)

        for name, e in named:
            off      = int(e["data_offset"])
            disk_sz  = int(e["disk_size"])
            orig_sz  = int(e["orig_size"])
            checksum = e["checksum"]

            try:
                comp_type = _resolve_block_compression(e["flags"], compression_default, name)
                fh.seek(off)
                if comp_type is not None:
                    if orig_sz > MAX_DECOMPRESS_SIZE:
                        raise ValueError(
                            f"orig_size {orig_sz} exceeds MAX_DECOMPRESS_SIZE ({MAX_DECOMPRESS_SIZE})"
                        )
                    block_disk = fh.read(disk_sz)
                    if len(block_disk) != disk_sz:
                        raise ValueError(
                            f"block truncated: expected {disk_sz} bytes, got {len(block_disk)}"
                        )
                    logical = _ws_decompress(block_disk, orig_sz, comp_type)
                    actual = _crc32c.crc32c(logical)
                    if need_identity:
                        if name == _WS_IDENTITY_BLOCK:
                            ident_bytes = logical
                        else:
                            leaf_hashes[name] = hashlib.sha256(logical).hexdigest()
                else:
                    # Stream uncompressed payloads in 1 MiB chunks so multi-GB
                    # .wpack / video blocks never slurp into RAM.
                    remaining = disk_sz
                    actual = 0
                    sha_h = (
                        hashlib.sha256()
                        if (need_identity and name != _WS_IDENTITY_BLOCK)
                        else None
                    )
                    ident_chunks: list[bytes] | None = (
                        [] if (need_identity and name == _WS_IDENTITY_BLOCK) else None
                    )
                    while remaining > 0:
                        chunk = fh.read(min(_VERIFY_STREAM_CHUNK_SIZE, remaining))
                        if not chunk:
                            raise ValueError(
                                f"block truncated: expected {disk_sz} bytes, got {disk_sz - remaining}"
                            )
                        actual = _crc32c.crc32c(chunk, actual)
                        if sha_h is not None:
                            sha_h.update(chunk)
                        elif ident_chunks is not None:
                            ident_chunks.append(chunk)
                        remaining -= len(chunk)
                    if sha_h is not None:
                        leaf_hashes[name] = sha_h.hexdigest()
                    elif ident_chunks is not None:
                        ident_bytes = b"".join(ident_chunks)
                decoded_count += 1
            except Exception as exc:
                print(f"FAIL  {name!r}: decompress error: {exc}")
                failures += 1
                checked  += 1
                continue

            if require_checksum or checksum != 0:
                if actual != checksum:
                    print(f"FAIL  {name!r}: CRC mismatch expected=0x{checksum:08x} got=0x{actual:08x}")
                    failures += 1
            checked += 1

    if failures == 0:
        print(f"OK    {checked} block(s) verified — no errors")
    else:
        print(f"FAIL  {failures}/{checked} block(s) failed CRC check")

    # --strict: verify xxHash64 name hashes against index entries
    if args.strict:
        import xxhash
        hash_failures = 0
        for name, e in named:
            expected_hash = e["name_hash"]
            actual_hash   = xxhash.xxh64(name.encode("utf-8")).intdigest()
            if actual_hash != expected_hash:
                print(f"STRICT FAIL  {name!r}: name hash mismatch "
                      f"expected=0x{expected_hash:016x} got=0x{actual_hash:016x}")
                hash_failures += 1
        if hash_failures == 0:
            print(f"STRICT OK  all {len(named)} name hashes verified")
        else:
            failures += hash_failures
            print(f"STRICT FAIL  {hash_failures} name hash(es) invalid")

    # --identity / --expected: cryptographic meta/identity verification
    if need_identity:
        if failures > 0 and decoded_count != len(named):
            print("IDENTITY FAIL  cannot verify identity after block decode errors", file=sys.stderr)
            return 1
        try:
            verified_id = _verify_identity_from_leaves(
                ident_bytes, leaf_hashes, expected=getattr(args, "expected", None)
            )
            print(f"IDENTITY OK  {verified_id}")
        except ValueError as exc:
            print(f"IDENTITY FAIL  {exc}", file=sys.stderr)
            failures += 1

    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# `wshard convert`
# ---------------------------------------------------------------------------

_FORMAT_NAMES = {
    "wshard": "WSHARD",
    "shard":  "WSHARD",
    "dreamer": "DREAMER_V3",
    "dreamerv3": "DREAMER_V3",
    "npz": "DREAMER_V3",
}


def _parse_format(name: str):
    """Parse a user-supplied format name into a wshard.Format member."""
    from wshard.types import Format
    key = name.lower().strip()
    canonical = _FORMAT_NAMES.get(key, key.upper())
    try:
        return Format(canonical.lower())
    except ValueError:
        pass
    # Try by enum name
    for member in Format:
        if member.name.upper() == canonical:
            return member
    raise ValueError(f"Unknown format {name!r}. "
                     f"Choices: wshard, dreamerv3/npz")


def cmd_convert(args: argparse.Namespace) -> int:
    from wshard.convert import detect_format, load, save

    in_path  = Path(args.input)
    out_path = Path(args.output)

    # Resolve formats
    try:
        in_fmt = _parse_format(args.input_format) if args.input_format else detect_format(in_path)
        out_fmt = _parse_format(args.output_format) if args.output_format else detect_format(out_path)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not in_path.exists():
        print(f"error: input file not found: {in_path}", file=sys.stderr)
        return 1

    try:
        ep = load(in_path, format=in_fmt)
    except Exception as exc:
        print(f"error loading {in_path}: {exc}", file=sys.stderr)
        return 1

    try:
        save(ep, out_path, format=out_fmt)
    except Exception as exc:
        print(f"error saving {out_path}: {exc}", file=sys.stderr)
        return 1

    print(f"converted  {in_path}  ->  {out_path}")
    print(f"           {in_fmt.name}  ->  {out_fmt.name}  ({ep.length} timesteps)")
    return 0


# ---------------------------------------------------------------------------
# `wshard export`
# ---------------------------------------------------------------------------

_FORMAT_EXT = {
    "WSHARD":    ".wshard",
    "DREAMER_V3": ".npz",
}


def cmd_export(args: argparse.Namespace) -> int:
    from wshard.convert import load, save
    from wshard.types import Format

    in_path = Path(args.path)
    if not in_path.exists():
        print(f"error: file not found: {in_path}", file=sys.stderr)
        return 1

    try:
        out_fmt = _parse_format(args.format)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.output:
        out_path = Path(args.output)
    else:
        ext = _FORMAT_EXT.get(out_fmt.name, f".{out_fmt.value}")
        out_path = in_path.with_suffix(ext)

    try:
        ep = load(in_path, format=Format.WSHARD)
    except Exception as exc:
        print(f"error loading {in_path}: {exc}", file=sys.stderr)
        return 1

    try:
        save(ep, out_path, format=out_fmt)
    except Exception as exc:
        print(f"error saving {out_path}: {exc}", file=sys.stderr)
        return 1

    print(f"exported  {in_path}  ->  {out_path}  ({out_fmt.name})")
    return 0


# ---------------------------------------------------------------------------
# `wshard doctor`
# ---------------------------------------------------------------------------

_REQUIRED_DEPS = ["numpy", "crc32c", "xxhash", "zstandard", "lz4"]
_OPTIONAL_DEPS = ["ml_dtypes", "h5py", "av", "mcap", "PIL", "torch", "pyarrow"]

# Mapping from display name -> (distribution name, importable module name)
_DEP_NAMES = {
    "numpy":     ("numpy", "numpy"),
    "crc32c":    ("crc32c", "crc32c"),
    "xxhash":    ("xxhash", "xxhash"),
    "zstandard": ("zstandard", "zstandard"),
    "lz4":       ("lz4", "lz4.block"),
    "ml_dtypes": ("ml-dtypes", "ml_dtypes"),
    "h5py":      ("h5py", "h5py"),
    "av":        ("av", "av"),
    "mcap":      ("mcap", "mcap"),
    "PIL":       ("pillow", "PIL"),
    "torch":     ("torch", "torch"),
    "pyarrow":   ("pyarrow", "pyarrow"),
}


# ---------------------------------------------------------------------------
# `wshard pack` / `wshard unpack`
# ---------------------------------------------------------------------------

def cmd_pack(args: argparse.Namespace) -> int:
    from wshard.compress import CompressionType
    from wshard.wpack import pack_wshards, WPackReader

    comp = CompressionType.NONE if args.index_compression == "none" else CompressionType.ZSTD
    try:
        out = pack_wshards(
            args.inputs,
            args.output,
            verify=not args.no_verify,
            allow_unsealed=args.allow_unsealed,
            compress_index=comp,
        )
        with WPackReader(out) as pack:
            print(f"packed {len(pack)} episode(s) -> {out} (pack_identity={pack.pack_identity})")
        return 0
    except Exception as exc:
        print(f"error: pack failed: {exc}", file=sys.stderr)
        return 1


def cmd_unpack(args: argparse.Namespace) -> int:
    from wshard.wpack import unpack_wpack

    ep_ids = [s.strip() for s in args.episodes.split(",") if s.strip()] if args.episodes else None
    try:
        paths = unpack_wpack(
            args.path,
            args.output,
            episode_ids=ep_ids,
            verify=not args.no_verify,
        )
        print(f"unpacked {len(paths)} episode(s) -> {args.output}")
        return 0
    except Exception as exc:
        print(f"error: unpack failed: {exc}", file=sys.stderr)
        return 1


def _get_version(pkg: str) -> str | None:
    """Return installed version string only if the module is actually importable."""
    dist_name, import_name = _DEP_NAMES.get(pkg, (pkg, pkg))
    try:
        mod = __import__(import_name, fromlist=["__name__"])
    except ImportError:
        return None
    try:
        from importlib.metadata import version
        return version(dist_name)
    except Exception:
        pass
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:
        pass
    top_mod = sys.modules.get(import_name.split(".")[0], mod)
    return getattr(top_mod, "__version__", "installed (version unknown)")


def cmd_doctor(args: argparse.Namespace) -> int:
    import platform

    # wshard version + location
    try:
        import wshard as _wshard
        ws_version = _wshard.__version__
        ws_file    = getattr(_wshard, "__file__", "<unknown>")
    except ImportError:
        ws_version = "<import error>"
        ws_file    = "<unknown>"

    print(f"wshard {ws_version}")
    print(f"  loaded from : {ws_file}")
    print(f"  python      : {sys.version}")
    print(f"  platform    : {platform.platform()}")
    print()

    any_missing = False

    print("Required dependencies:")
    for pkg in _REQUIRED_DEPS:
        ver = _get_version(pkg)
        if ver is None:
            print(f"  {pkg:<22s}  {red('MISSING')}")
            any_missing = True
        else:
            print(f"  {pkg:<22s}  {green(ver)}")

    print()
    print("Optional dependencies:")
    for pkg in _OPTIONAL_DEPS:
        ver = _get_version(pkg)
        if ver is None:
            print(f"  {pkg:<22s}  not installed")
        else:
            print(f"  {pkg:<22s}  {ver}")

    if any_missing:
        print()
        print(red("Some required dependencies are missing. Install them with:"))
        missing = [p for p in _REQUIRED_DEPS if _get_version(p) is None]
        print(f"  pip install {' '.join(missing)}")
        return 1

    return 0


# ---------------------------------------------------------------------------
# Argument parser construction
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wshard",
        description="W-SHARD episode format toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Subcommands:\n"
            "  inspect   Print episode or .wpack metadata and block layout\n"
            "  verify    Validate CRC32C and optional cryptographic identity\n"
            "  qa        Run automated robotics data-hygiene QA & quarantine\n"
            "  pack      Pack .wshard episodes into an aligned .wpack bundle\n"
            "  unpack    Unpack episodes from a .wpack bundle with verification\n"
            "  convert   Convert between episode formats\n"
            "  export    Export a .wshard to another format (sugar over convert)\n"
            "  doctor    Show package version and dependency status\n"
        ),
    )
    parser.add_argument(
        "--version", action="version",
        version=_get_wshard_version(),
    )

    sub = parser.add_subparsers(dest="subcommand", metavar="<subcommand>")

    # ---- inspect ----
    p_inspect = sub.add_parser(
        "inspect",
        help="Print episode or .wpack metadata and block layout",
        description=(
            "Load a .wshard or .wpack file and print episode/pack metadata "
            "followed by block/episode inventory."
        ),
    )
    p_inspect.add_argument("path", metavar="<path>", help="W-SHARD (.wshard) or W-PACK (.wpack) file to inspect")
    p_inspect.add_argument(
        "--episode", metavar="<id>", default=None,
        help="Inspect a specific episode_id inside a .wpack file",
    )

    # ---- verify ----
    p_verify = sub.add_parser(
        "verify",
        help="Validate file integrity (CRC32C of every block)",
        description=(
            "Parse the W-SHARD header and index, then verify the CRC32C checksum of "
            "every block. CRC is computed on the uncompressed (logical) payload bytes, "
            "so each block must be decompressed to validate. Exits 0 on success, 1 on "
            "any failure.\n\n"
            "Note: blocks with a stored checksum of 0x00000000 are skipped (no checksum "
            "was recorded for that block at write time)."
        ),
    )
    p_verify.add_argument("path", metavar="<path.wshard>", help="W-SHARD file to verify")
    p_verify.add_argument(
        "--strict", action="store_true",
        help="Also re-hash all xxHash64 block-name entries against the stored index values",
    )
    p_verify.add_argument(
        "--identity", action="store_true",
        help="Also verify cryptographic meta/identity SHA-256 leaf map over all blocks",
    )
    p_verify.add_argument(
        "--expected", metavar="<64hex>", default=None,
        help="Verify meta/identity matches this expected 64-hex SHA-256 digest (implies --identity)",
    )

    # ---- convert ----
    p_convert = sub.add_parser(
        "convert",
        help="Convert between episode formats",
        description=(
            "Convert an episode file from one format to another. Format is auto-detected "
            "from the file extension unless overridden.\n\n"
            "Supported round-trips: wshard <-> dreamerv3 (NPZ)."
        ),
    )
    p_convert.add_argument("input",  metavar="<input>",  help="Input file path")
    p_convert.add_argument("output", metavar="<output>", help="Output file path")
    p_convert.add_argument(
        "--input-format", metavar="FMT", default=None,
        dest="input_format",
        help="Override input format (wshard, dreamerv3, npz)",
    )
    p_convert.add_argument(
        "--output-format", metavar="FMT", default=None,
        dest="output_format",
        help="Override output format (wshard, dreamerv3, npz)",
    )

    # ---- export ----
    p_export = sub.add_parser(
        "export",
        help="Export a .wshard file to another format",
        description=(
            "Sugar over 'wshard convert' with the input fixed to W-SHARD format. "
            "Default output path is <input-stem>.<ext-for-format>.\n\n"
            "Supported export formats: wshard, dreamerv3 / npz."
        ),
    )
    p_export.add_argument("path", metavar="<path.wshard>", help="Source W-SHARD file")
    p_export.add_argument(
        "--format", "-f", metavar="FMT", required=True,
        help="Target format: wshard, dreamerv3/npz",
    )
    p_export.add_argument(
        "-o", "--output", metavar="OUTPUT", default=None,
        help="Output file path (default: <stem>.<ext-for-format>)",
    )

    # ---- pack ----
    p_pack = sub.add_parser(
        "pack",
        help="Pack .wshard files/dirs into a 64B-aligned .wpack bundle",
    )
    p_pack.add_argument("inputs", nargs="+", metavar="<path>", help="Input .wshard files or directories")
    p_pack.add_argument("-o", "--output", required=True, metavar="<out.wpack>", help="Output .wpack path")
    p_pack.add_argument("--no-verify", action="store_true", help="Skip full verify_identity before packing")
    p_pack.add_argument("--allow-unsealed", action="store_true", help="Allow legacy unsealed .wshard inputs")
    p_pack.add_argument(
        "--index-compression", choices=["zstd", "none"], default="zstd",
        help="Compression for meta/pack_index (default: zstd)",
    )

    # ---- unpack ----
    p_unpack = sub.add_parser(
        "unpack",
        help="Unpack episodes from a .wpack bundle",
    )
    p_unpack.add_argument("path", metavar="<file.wpack>", help="Input .wpack bundle")
    p_unpack.add_argument("-o", "--output", required=True, metavar="<out_dir>", help="Output directory")
    p_unpack.add_argument("--episodes", default=None, metavar="id1,id2", help="Comma-separated episode IDs")
    p_unpack.add_argument("--no-verify", action="store_true", help="Skip on-disk verify_identity after unpack")

    # ---- qa ----
    from wshard.qa import add_qa_parser, cmd_qa
    add_qa_parser(sub)

    # ---- doctor ----
    p_doctor = sub.add_parser(
        "doctor",
        help="Show package version and dependency status",
        description=(
            "Print wshard package version, Python version, and the install status of "
            "all required and optional dependencies. Exits 0 if all required deps are "
            "present, 1 if any are missing."
        ),
    )

    return parser


def _get_wshard_version() -> str:
    try:
        from importlib.metadata import version
        v = version("wshard")
        return f"wshard {v}"
    except Exception:
        try:
            import wshard as _w
            return f"wshard {_w.__version__}"
        except Exception:
            return "wshard (unknown version)"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.subcommand is None:
        parser.print_help()
        sys.exit(2)

    from wshard.qa import cmd_qa
    dispatch = {
        "inspect": cmd_inspect,
        "verify":  cmd_verify,
        "qa":      cmd_qa,
        "pack":    cmd_pack,
        "unpack":  cmd_unpack,
        "convert": cmd_convert,
        "export":  cmd_export,
        "doctor":  cmd_doctor,
    }

    handler = dispatch.get(args.subcommand)
    if handler is None:
        print(f"error: unknown subcommand {args.subcommand!r}", file=sys.stderr)
        parser.print_help(sys.stderr)
        sys.exit(2)

    sys.exit(handler(args))


if __name__ == "__main__":
    main()

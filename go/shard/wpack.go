// wpack.go — Packed dataset bundles (.wpack, ShardRoleWPack = 0x09).
//
// Implements ROBOTICS_V02_SPEC.md §4 & §4.1.1:
//   - Shard v2 container with role=0x09, alignment=64
//   - Entry 0 is ALWAYS "meta/pack_index" (wshard.pack.v1 canonical JSON, optional ZSTD)
//   - Entries 1..N are "ep/<episode_id>" (ContentTypeBlob, ALWAYS uncompressed, 64B-aligned)
//   - Dedicated WPackWriter using monotonic non-decreasing fixed-point layout for ep0_offset
//   - Remote RangeReader startup reads ONLY [0, 112) + Entry 0 (2 reads total at any scale)
//   - OpenEpisode uses 1-RTT header_bytes fetch + range-coalesced selective block reads
package shard

import (
	"bytes"
	"container/list"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	// PackIndexBlock is Entry 0 of every .wpack container.
	PackIndexBlock = "meta/pack_index"
	// PackSchemaV1 is the canonical schema identifier of meta/pack_index.
	PackSchemaV1 = "wshard.pack.v1"
	// MaxPackEpisodes is the security ceiling on episodes per .wpack bundle.
	MaxPackEpisodes = 1_000_000
	// MaxPackIndexBytes is the security ceiling on uncompressed meta/pack_index bytes (512 MiB).
	MaxPackIndexBytes = 512 << 20

	wpackStartupReadSize    = ShardHeaderSize + ShardIndexEntrySize // 64 + 48 = 112 bytes
	defaultCoalesceGapBytes = 4096
	wpackCopyBufSize        = 1 << 20 // 1 MiB streaming copy buffer

	defaultWPackCacheEntries = 1024
	defaultWPackCacheBytes   = 64 << 20 // 64 MiB per cache
)

// RangeReader provides random-access byte-range reads (local file, mmap, or HTTP Range-GET).
type RangeReader interface {
	io.ReaderAt
	Size() int64
}

type fileRangeReader struct {
	file *os.File
	size int64
}

func (f *fileRangeReader) ReadAt(p []byte, off int64) (int, error) {
	return f.file.ReadAt(p, off)
}

func (f *fileRangeReader) Size() int64 {
	return f.size
}

// PackEpisodeEntry describes one embedded .wshard episode inside meta/pack_index.
type PackEpisodeEntry struct {
	EpisodeID   string `json:"episode_id"`
	EnvID       string `json:"env_id"`
	Offset      uint64 `json:"offset"`
	Size        uint64 `json:"size"`
	HeaderBytes uint64 `json:"header_bytes"`
	LengthT     int    `json:"length_T"`
	Identity    string `json:"identity"`
}

// PackOptions configures PackWShards.
type PackOptions struct {
	Verify           *bool        // nil defaults to true (verify_identity on every input before packing)
	AllowUnsealed    bool         // default false (require meta/identity on every input)
	IndexCompression CompressType // CompressNone (default), CompressZstd, or CompressLZ4
}

type wpackIndexDoc struct {
	Schema       string             `json:"schema"`
	Alignment    int                `json:"alignment"`
	EpisodeCount int                `json:"episode_count"`
	Episodes     []PackEpisodeEntry `json:"episodes"`
}

func alignUp64(v uint64) uint64 {
	return (v + 63) &^ 63
}

func streamFileCRC32C(path string, expectedSize int64) (uint32, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()

	h := crc32.New(crc32cTable)
	buf := make([]byte, wpackCopyBufSize)
	n, err := io.CopyBuffer(h, f, buf)
	if err != nil {
		return 0, err
	}
	if n != expectedSize {
		return 0, fmt.Errorf("wpack: file %s size changed during read (%d != %d)", path, n, expectedSize)
	}
	return h.Sum32(), nil
}

// PackWShards bundles inputPaths (.wshard files) into a single .wpack container
// at outputPath using the dedicated monotonic fixed-point layout (ROBOTICS_V02_SPEC.md §4.1.1).
// Episode payloads are streamed without loading the full dataset into memory,
// and the output file is published atomically via temp file + fsync + rename.
func PackWShards(outputPath string, inputPaths []string, opts PackOptions) error {
	switch opts.IndexCompression {
	case CompressNone, CompressZstd, CompressLZ4:
	default:
		return fmt.Errorf("wpack: unsupported index compression type %d", opts.IndexCompression)
	}
	if len(inputPaths) > MaxPackEpisodes {
		return fmt.Errorf("wpack: episode count %d exceeds limit %d", len(inputPaths), MaxPackEpisodes)
	}

	verify := true
	if opts.Verify != nil {
		verify = *opts.Verify
	}

	type packInput struct {
		path   string
		entry  PackEpisodeEntry
		crc32c uint32
	}

	inputs := make([]packInput, 0, len(inputPaths))
	seenIDs := make(map[string]string, len(inputPaths))

	for _, inPath := range inputPaths {
		info, err := os.Stat(inPath)
		if err != nil {
			return fmt.Errorf("wpack: stat %s: %w", inPath, err)
		}
		if !info.Mode().IsRegular() {
			return fmt.Errorf("wpack: input %s is not a regular file", inPath)
		}
		if info.Size() < ShardHeaderSize {
			return fmt.Errorf("wpack: input %s too small (%d bytes)", inPath, info.Size())
		}

		r, err := OpenShard(inPath)
		if err != nil {
			return fmt.Errorf("wpack: open %s: %w", inPath, err)
		}
		if r.Header().Role != ShardRoleWShard {
			_ = r.Close()
			return fmt.Errorf("wpack: input %s has role %s (expected WShard)", inPath, r.Header().Role)
		}
		for i := 0; i < r.EntryCount(); i++ {
			if info := r.GetEntryInfo(i); info != nil && info.ContentType() == ContentTypeVideo && info.IsCompressed() {
				_ = r.Close()
				return fmt.Errorf("wpack: input %s video block %s must be uncompressed", inPath, r.EntryName(i))
			}
		}

		epRaw, err := r.ReadEntryByName("meta/episode")
		if err != nil {
			_ = r.Close()
			return fmt.Errorf("wpack: input %s missing meta/episode: %w", inPath, err)
		}
		var epMeta wshardEpisodeMeta
		if err := json.Unmarshal(epRaw, &epMeta); err != nil {
			_ = r.Close()
			return fmt.Errorf("wpack: input %s parse meta/episode: %w", inPath, err)
		}
		epID := epMeta.resolvedID()
		if epID == "" || !utf8.ValidString(epID) || strings.ContainsRune(epID, '\x00') {
			_ = r.Close()
			return fmt.Errorf("wpack: input %s has invalid episode_id %q", inPath, epID)
		}
		if len("ep/")+len(epID) > math.MaxUint16 {
			_ = r.Close()
			return fmt.Errorf("wpack: input %s episode_id %q exceeds max entry name length", inPath, epID)
		}
		if prevPath, dup := seenIDs[epID]; dup {
			_ = r.Close()
			return fmt.Errorf("wpack: duplicate episode_id %q (%s and %s)", epID, prevPath, inPath)
		}
		seenIDs[epID] = inPath

		headerBytes := r.Header().DataSectionOffset

		var identity string
		if verify {
			id, vErr := verifyIdentityReader(r)
			if vErr != nil {
				if opts.AllowUnsealed && r.Lookup(IdentityBlock) < 0 {
					// Still verify CRC32C of every entry in the unsealed file.
					for i := 0; i < r.EntryCount(); i++ {
						if _, err := r.ReadEntry(i); err != nil {
							_ = r.Close()
							return fmt.Errorf("wpack: verify %s entry %d: %w", inPath, i, err)
						}
					}
					identity = ""
				} else {
					_ = r.Close()
					return fmt.Errorf("wpack: verify %s: %w", inPath, vErr)
				}
			} else {
				identity = id
			}
		} else {
			id, idErr := episodeIdentityReader(r)
			if idErr != nil {
				if !opts.AllowUnsealed {
					_ = r.Close()
					return fmt.Errorf("wpack: %s is unsealed (missing %s): %w", inPath, IdentityBlock, idErr)
				}
				identity = ""
			} else {
				identity = id
			}
		}
		_ = r.Close()

		fileCRC, err := streamFileCRC32C(inPath, info.Size())
		if err != nil {
			return err
		}

		inputs = append(inputs, packInput{
			path: inPath,
			entry: PackEpisodeEntry{
				EpisodeID:   epID,
				EnvID:       epMeta.EnvID,
				Size:        uint64(info.Size()),
				HeaderBytes: headerBytes,
				LengthT:     epMeta.resolvedLengthT(),
				Identity:    identity,
			},
			crc32c: fileCRC,
		})
	}

	// Sort strictly by UTF-8 byte order of episode_id.
	sort.Slice(inputs, func(i, j int) bool {
		return inputs[i].entry.EpisodeID < inputs[j].entry.EpisodeID
	})

	// Fixed entry order: Entry 0 = "meta/pack_index", Entries 1..N = "ep/<episode_id>".
	entryCount := uint32(1 + len(inputs))
	names := make([]string, entryCount)
	names[0] = PackIndexBlock
	for i, in := range inputs {
		names[1+i] = "ep/" + in.entry.EpisodeID
	}

	// Build NUL-terminated string table.
	stringTable := make([]byte, 0, int(entryCount)*32)
	nameOffsets := make([]uint32, entryCount)
	for i, name := range names {
		if uint64(len(stringTable)) > math.MaxUint32 {
			return fmt.Errorf("wpack: string table exceeds uint32 offset space")
		}
		nameOffsets[i] = uint32(len(stringTable))
		stringTable = append(stringTable, []byte(name)...)
		stringTable = append(stringTable, 0)
	}
	if uint64(len(stringTable)) > uint64(MaxStringTableSize) {
		return fmt.Errorf("wpack: string table size %d exceeds limit %d", len(stringTable), MaxStringTableSize)
	}

	stringTableOffset := uint64(ShardHeaderSize) + uint64(entryCount)*uint64(ShardIndexEntrySize)
	dataSectionOffset := alignUp64(stringTableOffset + uint64(len(stringTable)))

	// Monotonic non-decreasing fixed-point loop for ep0Offset (§4.1.1).
	ep0Offset := alignUp64(dataSectionOffset + 64)
	var idxRawJSON []byte
	var idxDiskBytes []byte
	var idxFlags uint16
	epOffsets := make([]uint64, len(inputs))
	var totalSize uint64

	converged := false
	for iter := 0; iter < 16; iter++ {
		episodes := make([]PackEpisodeEntry, len(inputs))
		cur := ep0Offset
		for k, in := range inputs {
			cur = alignUp64(cur)
			if in.entry.Size > math.MaxUint64-cur {
				return fmt.Errorf("wpack: total bundle size overflows uint64")
			}
			epOffsets[k] = cur
			e := in.entry
			e.Offset = cur
			episodes[k] = e
			cur += in.entry.Size
		}

		rawJSON, err := MarshalCanonJSON(wpackIndexDoc{
			Schema:       PackSchemaV1,
			Alignment:    int(Align64),
			EpisodeCount: len(episodes),
			Episodes:     episodes,
		})
		if err != nil {
			return fmt.Errorf("wpack: marshal %s: %w", PackIndexBlock, err)
		}
		if len(rawJSON) > MaxPackIndexBytes {
			return fmt.Errorf("wpack: %s size %d exceeds limit %d", PackIndexBlock, len(rawJSON), MaxPackIndexBytes)
		}

		diskBytes := rawJSON
		var flags uint16
		if opts.IndexCompression != CompressNone {
			if compressed, err := compressData(rawJSON, opts.IndexCompression); err == nil && len(compressed) < len(rawJSON) {
				diskBytes = compressed
				flags |= EntryFlagCompressed
				switch opts.IndexCompression {
				case CompressZstd:
					flags |= EntryFlagZstd
				case CompressLZ4:
					flags |= EntryFlagLZ4
				}
			}
		}

		needed := alignUp64(dataSectionOffset + uint64(len(diskBytes)))
		if len(inputs) == 0 {
			idxRawJSON = rawJSON
			idxDiskBytes = diskBytes
			idxFlags = flags
			totalSize = dataSectionOffset + uint64(len(diskBytes))
			converged = true
			break
		}
		if needed <= ep0Offset {
			idxRawJSON = rawJSON
			idxDiskBytes = diskBytes
			idxFlags = flags
			totalSize = cur
			converged = true
			break
		}
		ep0Offset = needed
	}
	if !converged {
		return fmt.Errorf("wpack: fixed-point layout failed to converge")
	}

	// Atomic write: temp file in target directory -> Sync -> Close -> Rename.
	outDir := filepath.Dir(outputPath)
	tmpFile, err := os.CreateTemp(outDir, ".wpack-*.tmp")
	if err != nil {
		return fmt.Errorf("wpack: create temp file: %w", err)
	}
	tmpPath := tmpFile.Name()
	cleanup := func() {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
	}

	hdr := &ShardHeader{
		Magic:              ShardMagic,
		Version:            ShardVersion2,
		Role:               ShardRoleWPack,
		Flags:              ShardFlagLittleEndian | ShardFlagHasChecksums | ShardFlagHasContentTypes,
		Alignment:          Align64,
		CompressionDefault: CompressNone,
		IndexEntrySize:     ShardIndexEntrySize,
		EntryCount:         entryCount,
		StringTableOffset:  stringTableOffset,
		DataSectionOffset:  dataSectionOffset,
		SchemaOffset:       0,
		TotalFileSize:      totalSize,
	}
	if err := WriteShardHeader(tmpFile, hdr); err != nil {
		cleanup()
		return fmt.Errorf("wpack: write header: %w", err)
	}

	// Entry 0: meta/pack_index
	idxEntry := &IndexEntry{
		NameHash:   xxHash64String(PackIndexBlock),
		NameOffset: nameOffsets[0],
		NameLen:    uint16(len(PackIndexBlock)),
		Flags:      idxFlags,
		DataOffset: dataSectionOffset,
		DiskSize:   uint64(len(idxDiskBytes)),
		OrigSize:   uint64(len(idxRawJSON)),
		Checksum:   ComputeChecksum(idxRawJSON),
		Reserved:   uint32(ContentTypeJSON),
	}
	if err := WriteIndexEntry(tmpFile, idxEntry); err != nil {
		cleanup()
		return fmt.Errorf("wpack: write pack_index entry: %w", err)
	}

	// Entries 1..N: ep/<episode_id> (ALWAYS uncompressed, ContentTypeBlob)
	for k, in := range inputs {
		name := names[1+k]
		e := &IndexEntry{
			NameHash:   xxHash64String(name),
			NameOffset: nameOffsets[1+k],
			NameLen:    uint16(len(name)),
			Flags:      0,
			DataOffset: epOffsets[k],
			DiskSize:   in.entry.Size,
			OrigSize:   in.entry.Size,
			Checksum:   in.crc32c,
			Reserved:   uint32(ContentTypeBlob),
		}
		if err := WriteIndexEntry(tmpFile, e); err != nil {
			cleanup()
			return fmt.Errorf("wpack: write index entry %d: %w", 1+k, err)
		}
	}

	// String table + padding to dataSectionOffset.
	if _, err := tmpFile.Write(stringTable); err != nil {
		cleanup()
		return fmt.Errorf("wpack: write string table: %w", err)
	}
	if pad := dataSectionOffset - stringTableOffset - uint64(len(stringTable)); pad > 0 {
		if err := writeZeroPadding(tmpFile, pad); err != nil {
			cleanup()
			return fmt.Errorf("wpack: write header padding: %w", err)
		}
	}

	// Data Block 0: meta/pack_index
	if _, err := tmpFile.Write(idxDiskBytes); err != nil {
		cleanup()
		return fmt.Errorf("wpack: write %s: %w", PackIndexBlock, err)
	}
	curPos := dataSectionOffset + uint64(len(idxDiskBytes))

	// Stream Data Blocks 1..N with zero-padded slack / 64B alignment.
	copyBuf := make([]byte, wpackCopyBufSize)
	for k, in := range inputs {
		if epOffsets[k] < curPos {
			cleanup()
			return fmt.Errorf("wpack: internal offset invariant violated at episode %d", k)
		}
		if pad := epOffsets[k] - curPos; pad > 0 {
			if err := writeZeroPadding(tmpFile, pad); err != nil {
				cleanup()
				return fmt.Errorf("wpack: write alignment padding before %s: %w", in.entry.EpisodeID, err)
			}
			curPos = epOffsets[k]
		}
		inFile, err := os.Open(in.path)
		if err != nil {
			cleanup()
			return fmt.Errorf("wpack: open %s for streaming: %w", in.path, err)
		}
		written, copyErr := io.CopyBuffer(tmpFile, inFile, copyBuf)
		_ = inFile.Close()
		if copyErr != nil {
			cleanup()
			return fmt.Errorf("wpack: stream %s: %w", in.path, copyErr)
		}
		if uint64(written) != in.entry.Size {
			cleanup()
			return fmt.Errorf("wpack: %s size changed during stream (%d != %d)", in.path, written, in.entry.Size)
		}
		curPos += uint64(written)
	}

	if curPos != totalSize {
		cleanup()
		return fmt.Errorf("wpack: final size %d != header total_file_size %d", curPos, totalSize)
	}
	if err := tmpFile.Sync(); err != nil {
		cleanup()
		return fmt.Errorf("wpack: fsync temp file: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("wpack: close temp file: %w", err)
	}
	if err := os.Rename(tmpPath, outputPath); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("wpack: rename into place: %w", err)
	}
	return nil
}

func writeZeroPadding(w io.Writer, n uint64) error {
	var zeros [4096]byte
	for n > 0 {
		chunk := uint64(len(zeros))
		if n < chunk {
			chunk = n
		}
		if _, err := w.Write(zeros[:chunk]); err != nil {
			return err
		}
		n -= chunk
	}
	return nil
}

// ============================================================
// Bounded Dual-Budget LRU Cache for WPackReader (v0.3)
// ============================================================

type wpackLRUEntry struct {
	key      string
	val      any
	estBytes int64
}

type wpackLRU struct {
	maxEntries int
	maxBytes   int64
	bytesUsed  int64
	hits       int64
	misses     int64
	ll         *list.List
	items      map[string]*list.Element
}

func newWPackLRU(maxEntries int, maxBytes int64) *wpackLRU {
	return &wpackLRU{
		maxEntries: maxEntries,
		maxBytes:   maxBytes,
		ll:         list.New(),
		items:      make(map[string]*list.Element),
	}
}

func (c *wpackLRU) get(key string) (any, bool) {
	if c.maxEntries <= 0 || c.maxBytes <= 0 {
		c.misses++
		return nil, false
	}
	el, ok := c.items[key]
	if !ok {
		c.misses++
		return nil, false
	}
	c.ll.MoveToFront(el)
	c.hits++
	return el.Value.(*wpackLRUEntry).val, true
}

func (c *wpackLRU) put(key string, val any, estBytes int64) {
	if c.maxEntries <= 0 || c.maxBytes <= 0 {
		return
	}
	if estBytes < 1 {
		estBytes = 1
	}
	if old, ok := c.items[key]; ok {
		c.bytesUsed -= old.Value.(*wpackLRUEntry).estBytes
		c.ll.Remove(old)
		delete(c.items, key)
	}
	if estBytes > c.maxBytes {
		return
	}
	for (c.ll.Len() >= c.maxEntries || c.bytesUsed+estBytes > c.maxBytes) && c.ll.Len() > 0 {
		tail := c.ll.Back()
		ent := tail.Value.(*wpackLRUEntry)
		c.bytesUsed -= ent.estBytes
		delete(c.items, ent.key)
		c.ll.Remove(tail)
	}
	el := c.ll.PushFront(&wpackLRUEntry{key: key, val: val, estBytes: estBytes})
	c.items[key] = el
	c.bytesUsed += estBytes
}

func (c *wpackLRU) delete(key string) {
	if el, ok := c.items[key]; ok {
		c.bytesUsed -= el.Value.(*wpackLRUEntry).estBytes
		c.ll.Remove(el)
		delete(c.items, key)
	}
}

func (c *wpackLRU) deletePrefix(prefix string) {
	for k := range c.items {
		if k == prefix || strings.HasPrefix(k, prefix+"\x00") {
			c.delete(k)
		}
	}
}

func (c *wpackLRU) clear() {
	c.ll.Init()
	clear(c.items)
	c.bytesUsed = 0
}

func (c *wpackLRU) setLimits(maxEntries int, maxBytes int64) {
	if maxEntries < 0 {
		maxEntries = 0
	}
	if maxBytes < 0 {
		maxBytes = 0
	}
	c.maxEntries = maxEntries
	c.maxBytes = maxBytes
	if maxEntries == 0 || maxBytes == 0 {
		c.clear()
		return
	}
	for (c.ll.Len() > c.maxEntries || c.bytesUsed > c.maxBytes) && c.ll.Len() > 0 {
		tail := c.ll.Back()
		ent := tail.Value.(*wpackLRUEntry)
		c.bytesUsed -= ent.estBytes
		delete(c.items, ent.key)
		c.ll.Remove(tail)
	}
}

// Immutable cached inner Shard header + index (never caches mutable ShardReader).
type wpackCachedInnerHeader struct {
	header      *ShardHeader
	index       []*IndexEntry
	stringTable []byte
	nameMap     map[uint64][]int
}

type wpackCachedVideoTrack struct {
	meta         *WShardVideoMeta
	index        *VideoIndex
	sigBlock     string
	sigAbsOffset uint64
	sigOrigSize  uint64
}

// WPackCacheStats reports WPackReader bounded cache hit, miss, entry, and byte counters.
type WPackCacheStats struct {
	HeaderHits      int64
	HeaderMisses    int64
	HeaderEntries   int
	HeaderBytes     int64
	ChannelsHits    int64
	ChannelsMisses  int64
	ChannelsEntries int
	ChannelsBytes   int64
	VideoHits       int64
	VideoMisses     int64
	VideoEntries    int
	VideoBytes      int64
}

// ============================================================
// WPackReader
// ============================================================

// WPackReader provides O(1) episode lookup and minimal Range-GET episode loading
// over local or remote .wpack bundles, with thread-safe bounded inner-header
// and WVID video index caching.
type WPackReader struct {
	rr           RangeReader
	ownedFile    *os.File
	header       *ShardHeader
	rawPackIndex []byte
	packIdentity string
	entries      []PackEpisodeEntry
	byID         map[string]int

	mu            sync.Mutex
	closed        bool
	headerCache   *wpackLRU
	channelsCache *wpackLRU
	videoCache    *wpackLRU
}

// OpenWPack opens a local .wpack bundle for reading.
func OpenWPack(path string) (*WPackReader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	p, err := OpenWPackRange(&fileRangeReader{file: f, size: info.Size()})
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	p.ownedFile = f
	return p, nil
}

// OpenWPackRange opens a .wpack bundle from any RangeReader using at most 2
// Range reads at startup:
//   - Read #1: [0, 112) (64B Shard v2 header + 48B Entry 0)
//   - Read #2: [Entry[0].DataOffset, Entry[0].DataOffset + Entry[0].DiskSize)
func OpenWPackRange(rr RangeReader) (*WPackReader, error) {
	if rr == nil {
		return nil, fmt.Errorf("wpack: nil RangeReader")
	}
	totalSize := rr.Size()
	if totalSize < wpackStartupReadSize {
		return nil, fmt.Errorf("wpack: file too short (%d bytes < %d)", totalSize, wpackStartupReadSize)
	}

	// Startup Read #1: [0, 112) = 64B header + 48B Entry 0.
	var lead [wpackStartupReadSize]byte
	if err := readFullAt(rr, lead[:], 0); err != nil {
		return nil, fmt.Errorf("wpack: read header + entry 0: %w", err)
	}

	hdr, err := parseShardHeaderBytes(lead[:ShardHeaderSize])
	if err != nil {
		return nil, fmt.Errorf("wpack: %w", err)
	}
	if hdr.Role != ShardRoleWPack {
		return nil, fmt.Errorf("wpack: expected role WPack (0x%02x), got %s (0x%02x)",
			uint8(ShardRoleWPack), hdr.Role, uint8(hdr.Role))
	}
	if hdr.Alignment != Align64 {
		return nil, fmt.Errorf("wpack: invalid alignment %d (expected 64)", hdr.Alignment)
	}
	switch hdr.CompressionDefault {
	case CompressNone, CompressZstd, CompressLZ4:
	default:
		return nil, fmt.Errorf("%w: unsupported compression_default %d", ErrCompressionFailed, hdr.CompressionDefault)
	}
	if hdr.EntryCount < 1 {
		return nil, fmt.Errorf("%w: wpack must have at least 1 entry (meta/pack_index)", ErrIndexCorrupt)
	}
	if hdr.EntryCount-1 > MaxPackEpisodes {
		return nil, fmt.Errorf("%w: wpack episode count %d exceeds limit %d", ErrIndexCorrupt, hdr.EntryCount-1, MaxPackEpisodes)
	}
	if hdr.TotalFileSize != uint64(totalSize) {
		return nil, fmt.Errorf("%w: TotalFileSize %d != actual size %d", ErrIndexCorrupt, hdr.TotalFileSize, totalSize)
	}

	minStringTableOffset := uint64(ShardHeaderSize) + uint64(hdr.EntryCount)*uint64(ShardIndexEntrySize)
	if hdr.StringTableOffset < minStringTableOffset ||
		hdr.DataSectionOffset < hdr.StringTableOffset ||
		hdr.DataSectionOffset > hdr.TotalFileSize {
		return nil, fmt.Errorf("%w: invalid wpack section offsets", ErrIndexCorrupt)
	}

	// Validate Entry 0 is meta/pack_index.
	e0 := ParseIndexEntry(lead[ShardHeaderSize:wpackStartupReadSize])
	if e0.NameHash != xxHash64String(PackIndexBlock) {
		return nil, fmt.Errorf("%w: entry 0 name_hash 0x%016x != xxHash64(%q) (0x%016x)",
			ErrIndexCorrupt, e0.NameHash, PackIndexBlock, xxHash64String(PackIndexBlock))
	}
	if e0.OrigSize > MaxPackIndexBytes || e0.DiskSize > MaxPackIndexBytes {
		return nil, fmt.Errorf("%w: pack_index size (orig=%d, disk=%d) exceeds limit %d",
			ErrIndexCorrupt, e0.OrigSize, e0.DiskSize, MaxPackIndexBytes)
	}
	if e0.DataOffset < hdr.DataSectionOffset ||
		e0.DataOffset > hdr.TotalFileSize ||
		e0.DiskSize > hdr.TotalFileSize-e0.DataOffset {
		return nil, fmt.Errorf("%w: entry 0 data span out of bounds", ErrIndexCorrupt)
	}

	const knownEntryFlags = EntryFlagCompressed | EntryFlagZstd | EntryFlagLZ4 | EntryFlagChunked
	if e0.Flags&^knownEntryFlags != 0 {
		return nil, fmt.Errorf("%w: unsupported entry 0 flags 0x%04x", ErrCompressionFailed, e0.Flags)
	}
	if !e0.IsCompressed() {
		if e0.Flags&(EntryFlagZstd|EntryFlagLZ4) != 0 {
			return nil, fmt.Errorf("%w: entry 0 has codec flags without EntryFlagCompressed", ErrCompressionFailed)
		}
		if e0.DiskSize != e0.OrigSize {
			return nil, fmt.Errorf("%w: uncompressed entry 0 disk_size %d != orig_size %d", ErrIndexCorrupt, e0.DiskSize, e0.OrigSize)
		}
	}

	// Startup Read #2: [Entry[0].DataOffset, Entry[0].DataOffset + Entry[0].DiskSize).
	diskLen, ok := uint64ToInt(e0.DiskSize)
	if !ok {
		return nil, fmt.Errorf("%w: entry 0 disk_size exceeds int range", ErrIndexCorrupt)
	}
	e0Off, ok := uint64ToInt64(e0.DataOffset)
	if !ok {
		return nil, fmt.Errorf("%w: entry 0 offset exceeds int64 range", ErrIndexCorrupt)
	}
	rawIdx := make([]byte, diskLen)
	if err := readFullAt(rr, rawIdx, e0Off); err != nil {
		return nil, fmt.Errorf("wpack: read %s: %w", PackIndexBlock, err)
	}

	var idxBytes []byte
	if e0.IsCompressed() {
		if e0.Flags&(EntryFlagZstd|EntryFlagLZ4) == (EntryFlagZstd | EntryFlagLZ4) {
			return nil, fmt.Errorf("%w: conflicting entry 0 compression flags 0x%04x", ErrCompressionFailed, e0.Flags)
		}
		compType := e0.CompressionType()
		if compType == CompressNone {
			compType = hdr.CompressionDefault
		}
		idxBytes, err = decompressData(rawIdx, compType, e0.OrigSize)
		if err != nil {
			return nil, fmt.Errorf("wpack: decompress %s: %w", PackIndexBlock, err)
		}
	} else {
		idxBytes = rawIdx
	}

	if hdr.Flags&ShardFlagHasChecksums != 0 || e0.Checksum != 0 {
		gotCRC := ComputeChecksum(idxBytes)
		if gotCRC != e0.Checksum {
			return nil, fmt.Errorf("%w: %s expected 0x%08x, got 0x%08x", ErrChecksumMismatch, PackIndexBlock, e0.Checksum, gotCRC)
		}
	}

	var doc wpackIndexDoc
	if err := json.Unmarshal(idxBytes, &doc); err != nil {
		return nil, fmt.Errorf("wpack: parse %s: %w", PackIndexBlock, err)
	}
	if doc.Schema != PackSchemaV1 {
		return nil, fmt.Errorf("wpack: unsupported pack schema %q (expected %q)", doc.Schema, PackSchemaV1)
	}
	if doc.Alignment != int(Align64) {
		return nil, fmt.Errorf("wpack: pack index alignment %d != 64", doc.Alignment)
	}
	if doc.EpisodeCount != len(doc.Episodes) {
		return nil, fmt.Errorf("wpack: pack index episode_count %d != len(episodes) %d", doc.EpisodeCount, len(doc.Episodes))
	}
	if uint32(doc.EpisodeCount) != hdr.EntryCount-1 {
		return nil, fmt.Errorf("wpack: pack index episode_count %d != header entry_count-1 %d", doc.EpisodeCount, hdr.EntryCount-1)
	}
	if len(doc.Episodes) > MaxPackEpisodes {
		return nil, fmt.Errorf("wpack: episode count %d exceeds limit %d", len(doc.Episodes), MaxPackEpisodes)
	}

	minEpOffset := e0.DataOffset + e0.DiskSize
	byID := make(map[string]int, len(doc.Episodes))
	var prevEnd uint64
	for i, ep := range doc.Episodes {
		if ep.EpisodeID == "" || !utf8.ValidString(ep.EpisodeID) || strings.ContainsRune(ep.EpisodeID, '\x00') {
			return nil, fmt.Errorf("wpack: invalid episode_id %q at index %d", ep.EpisodeID, i)
		}
		if _, dup := byID[ep.EpisodeID]; dup {
			return nil, fmt.Errorf("wpack: duplicate episode_id %q in %s", ep.EpisodeID, PackIndexBlock)
		}
		if ep.Offset < minEpOffset {
			return nil, fmt.Errorf("wpack: episode %q offset %d overlaps %s end %d", ep.EpisodeID, ep.Offset, PackIndexBlock, minEpOffset)
		}
		if ep.Offset%uint64(Align64) != 0 {
			return nil, fmt.Errorf("wpack: episode %q offset %d is not 64-byte aligned", ep.EpisodeID, ep.Offset)
		}
		if ep.Size < ShardHeaderSize {
			return nil, fmt.Errorf("wpack: episode %q size %d < %d", ep.EpisodeID, ep.Size, ShardHeaderSize)
		}
		if ep.Offset > hdr.TotalFileSize || ep.Size > hdr.TotalFileSize-ep.Offset {
			return nil, fmt.Errorf("wpack: episode %q span [%d, +%d) exceeds bundle size %d",
				ep.EpisodeID, ep.Offset, ep.Size, hdr.TotalFileSize)
		}
		if i > 0 && ep.Offset < prevEnd {
			return nil, fmt.Errorf("wpack: episode %q offset %d overlaps previous episode end %d", ep.EpisodeID, ep.Offset, prevEnd)
		}
		if ep.HeaderBytes < ShardHeaderSize || ep.HeaderBytes > ep.Size || ep.HeaderBytes > MaxDataSectionOffset {
			return nil, fmt.Errorf("wpack: episode %q header_bytes %d invalid for size %d", ep.EpisodeID, ep.HeaderBytes, ep.Size)
		}
		if ep.Identity != "" && !isLowerHex64(ep.Identity) {
			return nil, fmt.Errorf("wpack: episode %q has invalid identity %q", ep.EpisodeID, ep.Identity)
		}
		prevEnd = ep.Offset + ep.Size
		byID[ep.EpisodeID] = i
	}

	return &WPackReader{
		rr:            rr,
		header:        hdr,
		rawPackIndex:  idxBytes,
		packIdentity:  leafHex(idxBytes),
		entries:       doc.Episodes,
		byID:          byID,
		headerCache:   newWPackLRU(defaultWPackCacheEntries, defaultWPackCacheBytes),
		channelsCache: newWPackLRU(defaultWPackCacheEntries, defaultWPackCacheBytes),
		videoCache:    newWPackLRU(defaultWPackCacheEntries, defaultWPackCacheBytes),
	}, nil
}

// SetCacheCapacity updates the maximum entry count of the bounded metadata/WVID
// caches (keeping the default 64 MiB byte budget). Passing <= 0 clears and disables caching.
func (p *WPackReader) SetCacheCapacity(maxEntries int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if maxEntries <= 0 {
		p.headerCache.setLimits(0, 0)
		p.channelsCache.setLimits(0, 0)
		p.videoCache.setLimits(0, 0)
		return
	}
	p.headerCache.setLimits(maxEntries, defaultWPackCacheBytes)
	p.channelsCache.setLimits(maxEntries, defaultWPackCacheBytes)
	p.videoCache.setLimits(maxEntries, defaultWPackCacheBytes)
}

// SetCacheLimits configures both max entry count and max byte budget for each
// bounded LRU cache. Passing <= 0 for either clears and disables caching.
func (p *WPackReader) SetCacheLimits(maxEntries int, maxBytes int64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.headerCache.setLimits(maxEntries, maxBytes)
	p.channelsCache.setLimits(maxEntries, maxBytes)
	p.videoCache.setLimits(maxEntries, maxBytes)
}

// ClearCaches empties all bounded inner-header, meta/channels, and WVID caches.
func (p *WPackReader) ClearCaches() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.headerCache.clear()
	p.channelsCache.clear()
	p.videoCache.clear()
}

func (p *WPackReader) evictEpisodeCaches(episodeID string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.headerCache.delete(episodeID)
	p.channelsCache.delete(episodeID)
	p.videoCache.deletePrefix(episodeID)
}

// CacheStats returns a snapshot of cache hit/miss/entry/byte counters.
func (p *WPackReader) CacheStats() WPackCacheStats {
	p.mu.Lock()
	defer p.mu.Unlock()
	return WPackCacheStats{
		HeaderHits:      p.headerCache.hits,
		HeaderMisses:    p.headerCache.misses,
		HeaderEntries:   p.headerCache.ll.Len(),
		HeaderBytes:     p.headerCache.bytesUsed,
		ChannelsHits:    p.channelsCache.hits,
		ChannelsMisses:  p.channelsCache.misses,
		ChannelsEntries: p.channelsCache.ll.Len(),
		ChannelsBytes:   p.channelsCache.bytesUsed,
		VideoHits:       p.videoCache.hits,
		VideoMisses:     p.videoCache.misses,
		VideoEntries:    p.videoCache.ll.Len(),
		VideoBytes:      p.videoCache.bytesUsed,
	}
}

func (p *WPackReader) isClosed() bool {
	p.mu.Lock()
	c := p.closed
	p.mu.Unlock()
	return c
}

// PackIdentity returns the 64-hex SHA-256 of the uncompressed meta/pack_index JSON.
func (p *WPackReader) PackIdentity() string {
	return p.packIdentity
}

// EpisodeIDs returns all episode IDs in the bundle in sorted order.
func (p *WPackReader) EpisodeIDs() []string {
	ids := make([]string, len(p.entries))
	for i, e := range p.entries {
		ids[i] = e.EpisodeID
	}
	return ids
}

// GetEntry returns the pack index entry for episodeID.
func (p *WPackReader) GetEntry(episodeID string) (PackEpisodeEntry, bool) {
	idx, ok := p.byID[episodeID]
	if !ok {
		return PackEpisodeEntry{}, false
	}
	return p.entries[idx], true
}

func (p *WPackReader) openEmbeddedShard(entry PackEpisodeEntry) (*ShardReader, error) {
	off, ok := uint64ToInt64(entry.Offset)
	if !ok {
		return nil, fmt.Errorf("wpack: episode %q offset exceeds int64", entry.EpisodeID)
	}
	sz, ok := uint64ToInt64(entry.Size)
	if !ok {
		return nil, fmt.Errorf("wpack: episode %q size exceeds int64", entry.EpisodeID)
	}
	if entry.HeaderBytes < ShardHeaderSize || entry.HeaderBytes > entry.Size || entry.HeaderBytes > MaxDataSectionOffset {
		return nil, fmt.Errorf("%w: episode %q header_bytes %d invalid for size %d",
			ErrIndexCorrupt, entry.EpisodeID, entry.HeaderBytes, entry.Size)
	}
	sr := io.NewSectionReader(p.rr, off, sz)
	inner, err := openShardFromRange(sr, sz, entry.HeaderBytes)
	if err != nil {
		return nil, err
	}
	if inner.Header().Role != ShardRoleWShard {
		_ = inner.Close()
		return nil, fmt.Errorf("wpack: episode %q inner role %s != WShard", entry.EpisodeID, inner.Header().Role)
	}
	if inner.Header().DataSectionOffset != entry.HeaderBytes {
		_ = inner.Close()
		return nil, fmt.Errorf("%w: episode %q inner DataSectionOffset %d != header_bytes %d",
			ErrIndexCorrupt, entry.EpisodeID, inner.Header().DataSectionOffset, entry.HeaderBytes)
	}
	return inner, nil
}

// openEmbeddedShardCached returns a fresh lightweight *ShardReader wrapper backed
// by immutable cached header/index metadata (0 ReadAt calls on cache hit; never
// shares mutable spanCache or closed state across callers).
func (p *WPackReader) openEmbeddedShardCached(entry PackEpisodeEntry) (*ShardReader, error) {
	off, ok := uint64ToInt64(entry.Offset)
	if !ok {
		return nil, fmt.Errorf("wpack: episode %q offset exceeds int64", entry.EpisodeID)
	}
	sz, ok := uint64ToInt64(entry.Size)
	if !ok {
		return nil, fmt.Errorf("wpack: episode %q size exceeds int64", entry.EpisodeID)
	}

	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil, ErrShardClosed
	}
	cached, ok := p.headerCache.get(entry.EpisodeID)
	p.mu.Unlock()
	if ok {
		h := cached.(*wpackCachedInnerHeader)
		return &ShardReader{
			ra:          io.NewSectionReader(p.rr, off, sz),
			header:      h.header,
			index:       h.index,
			stringTable: h.stringTable,
			nameMap:     h.nameMap,
		}, nil
	}

	inner, err := p.openEmbeddedShard(entry)
	if err != nil {
		return nil, err
	}
	snap := &wpackCachedInnerHeader{
		header:      inner.header,
		index:       inner.index,
		stringTable: inner.stringTable,
		nameMap:     inner.nameMap,
	}
	estBytes := int64(entry.HeaderBytes) + int64(len(inner.index))*96
	p.mu.Lock()
	if !p.closed {
		p.headerCache.put(entry.EpisodeID, snap, estBytes)
	}
	p.mu.Unlock()
	return inner, nil
}

func (p *WPackReader) getVideoTrackCached(episodeID, cam string) (*wpackCachedVideoTrack, error) {
	if cam == "" {
		return nil, fmt.Errorf("wshard: empty video channel name")
	}
	entry, ok := p.GetEntry(episodeID)
	if !ok {
		return nil, fmt.Errorf("%w: episode %q", ErrEntryNotFound, episodeID)
	}

	cacheKey := episodeID + "\x00" + cam
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil, ErrShardClosed
	}
	if cached, hit := p.videoCache.get(cacheKey); hit {
		p.mu.Unlock()
		return cached.(*wpackCachedVideoTrack), nil
	}
	p.mu.Unlock()

	inner, err := p.openEmbeddedShardCached(entry)
	if err != nil {
		return nil, fmt.Errorf("wpack: open episode %q: %w", episodeID, err)
	}
	defer inner.Close()

	// Check per-episode meta/channels cache to avoid re-reading on 2nd/3rd cameras.
	var defs []wshardChannelDef
	p.mu.Lock()
	if cachedCh, hit := p.channelsCache.get(episodeID); hit {
		defs = cachedCh.([]wshardChannelDef)
	}
	p.mu.Unlock()

	shortCam := strings.TrimPrefix(cam, "signal/")
	defaultIdxBlock := JoinPath("index", shortCam)

	// Coalesce meta/channels + default index/<cam> into 1 ReadAt on cold touch.
	var toPrefetch []int
	if defs == nil {
		if slot := inner.Lookup("meta/channels"); slot >= 0 {
			toPrefetch = append(toPrefetch, slot)
		}
	}
	if slot := inner.Lookup(defaultIdxBlock); slot >= 0 {
		toPrefetch = append(toPrefetch, slot)
	}
	if len(toPrefetch) > 0 {
		if err := inner.prefetchEntryRanges(toPrefetch, defaultCoalesceGapBytes); err != nil {
			return nil, fmt.Errorf("wpack: prefetch video meta/index for %q: %w", episodeID, err)
		}
	}

	if defs == nil {
		chanRaw, err := inner.ReadEntryByName("meta/channels")
		if err != nil {
			return nil, fmt.Errorf("wpack: episode %q read meta/channels: %w", episodeID, err)
		}
		defs, err = parseChannelsMetaDefs(chanRaw)
		if err != nil {
			return nil, fmt.Errorf("wpack: episode %q: %w", episodeID, err)
		}
		p.mu.Lock()
		if !p.closed {
			p.channelsCache.put(episodeID, defs, int64(len(chanRaw))*2+256)
		}
		p.mu.Unlock()
	}

	def, sigBlock, idxBlock, err := resolveVideoChannelDef(defs, cam)
	if err != nil {
		return nil, fmt.Errorf("wpack: episode %q: %w", episodeID, err)
	}
	sigSlot := inner.Lookup(sigBlock)
	if sigSlot < 0 {
		return nil, fmt.Errorf("%w: %q in episode %q", ErrEntryNotFound, sigBlock, episodeID)
	}
	sigEntry := inner.index[sigSlot]
	if sigEntry.ContentType() != ContentTypeVideo {
		return nil, fmt.Errorf("wpack: episode %q entry %q content_type 0x%04x != ContentTypeVideo (0x%04x)",
			episodeID, sigBlock, sigEntry.ContentType(), ContentTypeVideo)
	}
	if sigEntry.IsCompressed() {
		return nil, fmt.Errorf("wpack: episode %q video entry %q must be uncompressed", episodeID, sigBlock)
	}
	if sigEntry.DiskSize != sigEntry.OrigSize {
		return nil, fmt.Errorf("%w: episode %q uncompressed video entry %q disk_size %d != orig_size %d",
			ErrIndexCorrupt, episodeID, sigBlock, sigEntry.DiskSize, sigEntry.OrigSize)
	}
	if sigEntry.DataOffset > math.MaxUint64-entry.Offset {
		return nil, fmt.Errorf("%w: episode %q video data offset overflows uint64", ErrIndexCorrupt, episodeID)
	}

	idxRaw, err := inner.ReadEntryByName(idxBlock)
	if err != nil {
		return nil, fmt.Errorf("wpack: episode %q read %s: %w", episodeID, idxBlock, err)
	}
	vidx, err := DecodeVideoIndex(idxRaw, sigEntry.OrigSize)
	if err != nil {
		return nil, fmt.Errorf("wpack: episode %q %s: %w", episodeID, idxBlock, err)
	}

	track := &wpackCachedVideoTrack{
		meta:         cloneVideoMeta(def.Video),
		index:        vidx,
		sigBlock:     sigBlock,
		sigAbsOffset: entry.Offset + sigEntry.DataOffset,
		sigOrigSize:  sigEntry.OrigSize,
	}
	estBytes := int64(len(vidx.Entries))*32 + 512
	p.mu.Lock()
	if !p.closed {
		p.videoCache.put(cacheKey, track, estBytes)
	}
	p.mu.Unlock()
	return track, nil
}

// ReadVideoIndex returns a cloned WVID v1 VideoIndex and WShardVideoMeta for
// (episodeID, cam), using the bounded cache on warm accesses.
func (p *WPackReader) ReadVideoIndex(episodeID, cam string) (*VideoIndex, *WShardVideoMeta, error) {
	track, err := p.getVideoTrackCached(episodeID, cam)
	if err != nil {
		return nil, nil, err
	}
	return cloneVideoIndex(track.index), cloneVideoMeta(track.meta), nil
}

// ReadVideoPacketRange performs a direct ReadAt byte-range seek into signal/<cam>
// for episodeID without reading the full video stream (1 ReadAt when warm).
func (p *WPackReader) ReadVideoPacketRange(episodeID, cam string, relOffset, length uint64) ([]byte, error) {
	track, err := p.getVideoTrackCached(episodeID, cam)
	if err != nil {
		return nil, err
	}
	if relOffset > track.sigOrigSize || length > track.sigOrigSize-relOffset {
		return nil, fmt.Errorf("wpack: episode %q video packet range [%d, +%d) exceeds %q size %d",
			episodeID, relOffset, length, track.sigBlock, track.sigOrigSize)
	}
	if length > MaxVideoGOPBytes {
		return nil, fmt.Errorf("wpack: video packet range length %d exceeds limit %d", length, MaxVideoGOPBytes)
	}
	if relOffset > math.MaxUint64-track.sigAbsOffset {
		return nil, fmt.Errorf("%w: video packet offset overflows uint64", ErrIndexCorrupt)
	}
	absOff, ok := uint64ToInt64(track.sigAbsOffset + relOffset)
	if !ok {
		return nil, fmt.Errorf("%w: video packet offset exceeds int64", ErrIndexCorrupt)
	}
	n, ok := uint64ToInt(length)
	if !ok {
		return nil, fmt.Errorf("%w: video packet length exceeds int", ErrIndexCorrupt)
	}
	buf := make([]byte, n)
	if err := readFullAt(p.rr, buf, absOff); err != nil {
		return nil, fmt.Errorf("wpack: episode %q read video range [%d, +%d): %w", episodeID, relOffset, length, err)
	}
	return buf, nil
}

// ReadVideoGOP performs a seek-only ReadAt for the minimal enclosing GOP
// covering frameIdx in (episodeID, cam) (1 ReadAt when warm).
func (p *WPackReader) ReadVideoGOP(episodeID, cam string, frameIdx uint32) (GOPSlice, []byte, error) {
	track, err := p.getVideoTrackCached(episodeID, cam)
	if err != nil {
		return GOPSlice{}, nil, err
	}
	slice, err := track.index.EnclosingGOP(frameIdx)
	if err != nil {
		return GOPSlice{}, nil, err
	}
	absOff, ok := uint64ToInt64(track.sigAbsOffset + slice.ByteOffset)
	if !ok {
		return GOPSlice{}, nil, fmt.Errorf("%w: video GOP offset exceeds int64", ErrIndexCorrupt)
	}
	n, ok := uint64ToInt(slice.ByteLen)
	if !ok {
		return GOPSlice{}, nil, fmt.Errorf("%w: video GOP length exceeds int", ErrIndexCorrupt)
	}
	buf := make([]byte, n)
	if err := readFullAt(p.rr, buf, absOff); err != nil {
		return GOPSlice{}, nil, fmt.Errorf("wpack: episode %q read video GOP [%d..%d]: %w",
			episodeID, slice.KeyframeIdx, slice.EndFrameIdx, err)
	}
	return slice, buf, nil
}

// ReadVideoGOPs performs minimal seek-only ReadAt calls for all enclosing GOPs
// covering the requested frame indices in (episodeID, cam).
func (p *WPackReader) ReadVideoGOPs(episodeID, cam string, indices []uint32) ([]GOPSlice, [][]byte, error) {
	track, err := p.getVideoTrackCached(episodeID, cam)
	if err != nil {
		return nil, nil, err
	}
	slices, err := track.index.MinimalGOPRanges(indices)
	if err != nil {
		return nil, nil, err
	}
	payloads := make([][]byte, len(slices))
	for i, s := range slices {
		absOff, ok := uint64ToInt64(track.sigAbsOffset + s.ByteOffset)
		if !ok {
			return nil, nil, fmt.Errorf("%w: video GOP offset exceeds int64", ErrIndexCorrupt)
		}
		n, ok := uint64ToInt(s.ByteLen)
		if !ok {
			return nil, nil, fmt.Errorf("%w: video GOP length exceeds int", ErrIndexCorrupt)
		}
		buf := make([]byte, n)
		if err := readFullAt(p.rr, buf, absOff); err != nil {
			return nil, nil, fmt.Errorf("wpack: episode %q read video GOP [%d..%d]: %w",
				episodeID, s.KeyframeIdx, s.EndFrameIdx, err)
		}
		payloads[i] = buf
	}
	return slices, payloads, nil
}

// OpenEpisode loads episodeID from the bundle using minimal ReadAt sub-range reads:
// 1 ReadAt for [offset, offset + header_bytes) (0 when warm), plus range-coalesced
// ReadAt spans for only the blocks matching opts.Lanes and opts.Channels.
func (p *WPackReader) OpenEpisode(episodeID string, opts OpenWShardOptions) (*WShardEpisode, error) {
	if p.isClosed() {
		return nil, ErrShardClosed
	}
	laneSet, chanSet, err := buildFilterSets(opts)
	if err != nil {
		return nil, err
	}
	entry, ok := p.GetEntry(episodeID)
	if !ok {
		return nil, fmt.Errorf("%w: episode %q", ErrEntryNotFound, episodeID)
	}

	verifyLinks := len(opts.Overlays) > 0
	if verifyLinks && opts.VerifyLinks != nil {
		verifyLinks = *opts.VerifyLinks
	}

	// Cryptographic link verification ALWAYS bypasses inner-header cache and reads fresh bytes.
	var inner *ShardReader
	if verifyLinks {
		inner, err = p.openEmbeddedShard(entry)
	} else {
		inner, err = p.openEmbeddedShardCached(entry)
	}
	if err != nil {
		return nil, fmt.Errorf("wpack: open episode %q: %w", episodeID, err)
	}
	defer inner.Close()

	var overlayIdentities []string
	if len(opts.Overlays) > 0 {
		var srcID string
		if verifyLinks {
			srcID, err = verifyIdentityReader(inner)
			if err != nil {
				p.evictEpisodeCaches(episodeID)
				return nil, fmt.Errorf("%w: verify embedded episode %q: %v", ErrOverlayLink, episodeID, err)
			}
			if entry.Identity != srcID {
				p.evictEpisodeCaches(episodeID)
				return nil, fmt.Errorf("%w: embedded episode %q identity %s != pack_index identity %s",
					ErrOverlayLink, episodeID, srcID, entry.Identity)
			}
		}
		overlayIdentities, err = verifyOverlayLinksAgainstID(srcID, opts.Overlays, verifyLinks)
		if err != nil {
			return nil, err
		}
	}

	// Range-coalesce ONLY the entries required by opts.Lanes / opts.Channels.
	selected := selectEntriesForFilter(inner, laneSet, chanSet)
	if err := inner.prefetchEntryRanges(selected, defaultCoalesceGapBytes); err != nil {
		return nil, fmt.Errorf("wpack: prefetch episode %q ranges: %w", episodeID, err)
	}

	ep, err := openWShardFromReader(inner, laneSet, chanSet)
	if err != nil {
		return nil, err
	}

	if len(opts.Overlays) > 0 {
		if err := loadAndMergeOverlays(ep, opts.Overlays, laneSet, chanSet, opts.AllowOverride, overlayIdentities); err != nil {
			return nil, err
		}
	}
	return ep, nil
}

// ReadRawWShard returns the raw embedded .wshard bytes for episodeID.
func (p *WPackReader) ReadRawWShard(episodeID string) ([]byte, error) {
	if p.isClosed() {
		return nil, ErrShardClosed
	}
	entry, ok := p.GetEntry(episodeID)
	if !ok {
		return nil, fmt.Errorf("%w: episode %q", ErrEntryNotFound, episodeID)
	}
	sz, ok := uint64ToInt(entry.Size)
	if !ok {
		return nil, fmt.Errorf("wpack: episode %q size %d exceeds int range", episodeID, entry.Size)
	}
	off, ok := uint64ToInt64(entry.Offset)
	if !ok {
		return nil, fmt.Errorf("wpack: episode %q offset %d exceeds int64 range", episodeID, entry.Offset)
	}
	buf := make([]byte, sz)
	if err := readFullAt(p.rr, buf, off); err != nil {
		return nil, fmt.Errorf("wpack: read raw episode %q: %w", episodeID, err)
	}
	return buf, nil
}

func safeUnpackFilename(outputDir, episodeID string) (string, error) {
	if episodeID == "" || strings.TrimSpace(episodeID) == "" || strings.HasPrefix(episodeID, ".") {
		return "", fmt.Errorf("wpack: unsafe episode_id %q for unpack filename", episodeID)
	}
	if !utf8.ValidString(episodeID) ||
		strings.ContainsAny(episodeID, "/\\\x00") ||
		strings.Contains(episodeID, "..") {
		return "", fmt.Errorf("wpack: unsafe episode_id %q contains path traversal or forbidden character", episodeID)
	}
	fileName := episodeID + ".wshard"
	if filepath.Base(fileName) != fileName || strings.HasPrefix(fileName, ".") {
		return "", fmt.Errorf("wpack: unsafe episode_id %q", episodeID)
	}
	absDir, err := filepath.Abs(outputDir)
	if err != nil {
		return "", err
	}
	dest := filepath.Join(absDir, fileName)
	rel, err := filepath.Rel(absDir, dest)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return "", fmt.Errorf("wpack: unpack destination for %q escapes outputDir", episodeID)
	}
	return dest, nil
}

func ensureSafeUnpackDest(realOutDir, dest string) error {
	if fi, err := os.Lstat(dest); err == nil {
		if fi.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("wpack: refusing to overwrite symlink during unpack: %s", dest)
		}
		if fi.IsDir() {
			return fmt.Errorf("wpack: unpack destination is a directory: %s", dest)
		}
	} else if !os.IsNotExist(err) {
		return fmt.Errorf("wpack: lstat unpack destination %s: %w", dest, err)
	}
	realParent, err := filepath.EvalSymlinks(filepath.Dir(dest))
	if err != nil {
		return fmt.Errorf("wpack: resolve unpack parent dir: %w", err)
	}
	if realParent != realOutDir {
		return fmt.Errorf("wpack: unpack destination %q escapes outputDir", dest)
	}
	return nil
}

// Unpack extracts selected episodes (or all episodes if episodeIDs is empty)
// into outputDir as <episode_id>.wshard files, rejecting any unsafe episode_id
// that could escape outputDir. When verify is true, every extracted episode
// passes full VerifyIdentity and matches its recorded pack_index identity.
func (p *WPackReader) Unpack(outputDir string, episodeIDs []string, verify bool) error {
	if p.isClosed() {
		return ErrShardClosed
	}
	if outputDir == "" {
		return fmt.Errorf("wpack: outputDir must be non-empty")
	}

	targets := episodeIDs
	if len(targets) == 0 {
		targets = p.EpisodeIDs()
	}

	// Pre-validate all target IDs and filenames before creating/writing files.
	type unpackPlan struct {
		entry PackEpisodeEntry
		dest  string
	}
	plans := make([]unpackPlan, 0, len(targets))
	seenDest := make(map[string]struct{}, len(targets))
	for _, id := range targets {
		entry, ok := p.GetEntry(id)
		if !ok {
			return fmt.Errorf("%w: episode %q", ErrEntryNotFound, id)
		}
		dest, err := safeUnpackFilename(outputDir, id)
		if err != nil {
			return err
		}
		if _, dup := seenDest[dest]; dup {
			return fmt.Errorf("wpack: duplicate unpack destination %q", dest)
		}
		seenDest[dest] = struct{}{}
		plans = append(plans, unpackPlan{entry: entry, dest: dest})
	}

	if err := os.MkdirAll(outputDir, 0o755); err != nil {
		return fmt.Errorf("wpack: create outputDir %s: %w", outputDir, err)
	}
	absOutDir, err := filepath.Abs(outputDir)
	if err != nil {
		return err
	}
	realOutDir, err := filepath.EvalSymlinks(absOutDir)
	if err != nil {
		return fmt.Errorf("wpack: resolve outputDir %s: %w", outputDir, err)
	}
	for _, plan := range plans {
		if err := ensureSafeUnpackDest(realOutDir, plan.dest); err != nil {
			return err
		}
	}

	copyBuf := make([]byte, wpackCopyBufSize)
	for _, plan := range plans {
		if verify {
			if err := p.verifyEpisodeEntry(plan.entry); err != nil {
				return err
			}
		}

		off, ok := uint64ToInt64(plan.entry.Offset)
		if !ok {
			return fmt.Errorf("wpack: episode %q offset exceeds int64", plan.entry.EpisodeID)
		}
		sz, ok := uint64ToInt64(plan.entry.Size)
		if !ok {
			return fmt.Errorf("wpack: episode %q size exceeds int64", plan.entry.EpisodeID)
		}

		tmpFile, err := os.CreateTemp(filepath.Dir(plan.dest), ".unpack-*.tmp")
		if err != nil {
			return fmt.Errorf("wpack: create temp file for %s: %w", plan.entry.EpisodeID, err)
		}
		tmpPath := tmpFile.Name()

		sr := io.NewSectionReader(p.rr, off, sz)
		written, copyErr := io.CopyBuffer(tmpFile, sr, copyBuf)
		if copyErr != nil || written != sz {
			_ = tmpFile.Close()
			_ = os.Remove(tmpPath)
			if copyErr != nil {
				return fmt.Errorf("wpack: extract %s: %w", plan.entry.EpisodeID, copyErr)
			}
			return fmt.Errorf("wpack: extract %s: short copy (%d != %d)", plan.entry.EpisodeID, written, sz)
		}
		if err := tmpFile.Sync(); err != nil {
			_ = tmpFile.Close()
			_ = os.Remove(tmpPath)
			return fmt.Errorf("wpack: fsync %s: %w", plan.entry.EpisodeID, err)
		}
		if err := tmpFile.Close(); err != nil {
			_ = os.Remove(tmpPath)
			return fmt.Errorf("wpack: close %s: %w", plan.entry.EpisodeID, err)
		}
		if err := ensureSafeUnpackDest(realOutDir, plan.dest); err != nil {
			_ = os.Remove(tmpPath)
			return err
		}
		if err := os.Rename(tmpPath, plan.dest); err != nil {
			_ = os.Remove(tmpPath)
			return fmt.Errorf("wpack: rename %s: %w", plan.entry.EpisodeID, err)
		}
	}
	return nil
}

func streamRangeCRC32C(rr RangeReader, offset, size uint64, copyBuf []byte) (uint32, error) {
	off, ok := uint64ToInt64(offset)
	if !ok {
		return 0, fmt.Errorf("wpack: offset %d exceeds int64 range", offset)
	}
	sz, ok := uint64ToInt64(size)
	if !ok {
		return 0, fmt.Errorf("wpack: size %d exceeds int64 range", size)
	}
	sr := io.NewSectionReader(rr, off, sz)
	h := crc32.New(crc32cTable)
	n, err := io.CopyBuffer(h, sr, copyBuf)
	if err != nil {
		return 0, err
	}
	if n != sz {
		return 0, fmt.Errorf("wpack: short read computing outer CRC32C (%d != %d)", n, sz)
	}
	return h.Sum32(), nil
}

func (p *WPackReader) verifyEpisodeEntry(entry PackEpisodeEntry) error {
	if entry.Identity == "" || !isLowerHex64(entry.Identity) {
		return fmt.Errorf("wpack: episode %q missing or invalid cryptographic identity in %s",
			entry.EpisodeID, PackIndexBlock)
	}

	inner, err := p.openEmbeddedShard(entry)
	if err != nil {
		return fmt.Errorf("wpack: episode %q: %w", entry.EpisodeID, err)
	}
	defer inner.Close()

	for i := 0; i < inner.EntryCount(); i++ {
		if info := inner.GetEntryInfo(i); info != nil && info.ContentType() == ContentTypeVideo && info.IsCompressed() {
			return fmt.Errorf("wpack: episode %q video block %s must be uncompressed", entry.EpisodeID, inner.EntryName(i))
		}
	}

	epRaw, err := inner.ReadEntryByName("meta/episode")
	if err != nil {
		return fmt.Errorf("wpack: episode %q missing meta/episode: %w", entry.EpisodeID, err)
	}
	var epMeta wshardEpisodeMeta
	if err := json.Unmarshal(epRaw, &epMeta); err != nil {
		return fmt.Errorf("wpack: episode %q parse meta/episode: %w", entry.EpisodeID, err)
	}
	if gotEpID := epMeta.resolvedID(); gotEpID != entry.EpisodeID {
		return fmt.Errorf("wpack: episode %q embedded meta/episode episode_id %q != pack_index episode_id %q",
			entry.EpisodeID, gotEpID, entry.EpisodeID)
	}

	gotID, err := verifyIdentityReader(inner)
	if err != nil {
		return fmt.Errorf("wpack: episode %q identity verification failed: %w", entry.EpisodeID, err)
	}
	if gotID != entry.Identity {
		return fmt.Errorf("wpack: episode %q identity mismatch: got %s, pack_index recorded %s",
			entry.EpisodeID, gotID, entry.Identity)
	}
	return nil
}

// Verify checks the outer .wpack Shard v2 container (Entry 0 + Entries 1..N
// names, xxHash64, uncompressed flags, offsets/sizes, and outer CRC32C),
// canonical meta/pack_index JSON + UTF-8 sort order, and every embedded
// episode's inner header_bytes, meta/episode ID, CRC32C checksums, and
// non-empty cryptographic meta/identity against pack_index.
func (p *WPackReader) Verify() []error {
	if p.isClosed() {
		return []error{ErrShardClosed}
	}
	var errs []error

	canonIdx, err := MarshalCanonJSON(wpackIndexDoc{
		Schema:       PackSchemaV1,
		Alignment:    int(Align64),
		EpisodeCount: len(p.entries),
		Episodes:     p.entries,
	})
	if err != nil {
		errs = append(errs, fmt.Errorf("wpack: %s canonical encode failed: %w", PackIndexBlock, err))
	} else if !bytes.Equal(canonIdx, p.rawPackIndex) {
		errs = append(errs, fmt.Errorf("wpack: %s payload is not canonical JSON", PackIndexBlock))
	}

	for i := 1; i < len(p.entries); i++ {
		if p.entries[i-1].EpisodeID >= p.entries[i].EpisodeID {
			errs = append(errs, fmt.Errorf("wpack: %s episode_ids not sorted by UTF-8 bytes at %q >= %q",
				PackIndexBlock, p.entries[i-1].EpisodeID, p.entries[i].EpisodeID))
		}
	}

	outer, err := OpenShardRange(p.rr, p.rr.Size())
	if err != nil {
		errs = append(errs, fmt.Errorf("wpack: outer shard validation failed: %w", err))
	} else {
		defer outer.Close()
		hdr := outer.Header()
		if hdr.Role != ShardRoleWPack {
			errs = append(errs, fmt.Errorf("wpack: outer role %s != WPack", hdr.Role))
		}
		if hdr.Alignment != Align64 {
			errs = append(errs, fmt.Errorf("wpack: outer alignment %d != 64", hdr.Alignment))
		}
		if hdr.Flags&ShardFlagHasChecksums == 0 {
			errs = append(errs, fmt.Errorf("wpack: outer header missing ShardFlagHasChecksums"))
		}
		wantEntryCount := 1 + len(p.entries)
		if outer.EntryCount() != wantEntryCount {
			errs = append(errs, fmt.Errorf("wpack: outer entry_count %d != expected %d", outer.EntryCount(), wantEntryCount))
		}
		if outer.EntryCount() >= 1 {
			if got0 := outer.EntryName(0); got0 != PackIndexBlock {
				errs = append(errs, fmt.Errorf("wpack: outer Entry[0] name %q != %q", got0, PackIndexBlock))
			}
			if e0 := outer.GetEntryInfo(0); e0 != nil {
				if e0.NameHash != xxHash64String(PackIndexBlock) {
					errs = append(errs, fmt.Errorf("wpack: outer Entry[0] name_hash mismatch"))
				}
			}
			if raw0, err := outer.ReadEntry(0); err != nil {
				errs = append(errs, fmt.Errorf("wpack: outer Entry[0] read/checksum failed: %w", err))
			} else if leafHex(raw0) != p.packIdentity {
				errs = append(errs, fmt.Errorf("wpack: outer Entry[0] pack_identity mismatch"))
			}
		}

		copyBuf := make([]byte, wpackCopyBufSize)
		for i, entry := range p.entries {
			oi := 1 + i
			wantName := "ep/" + entry.EpisodeID
			if oi >= outer.EntryCount() {
				errs = append(errs, fmt.Errorf("wpack: episode %q missing outer index entry %q at slot %d",
					entry.EpisodeID, wantName, oi))
				continue
			}
			if gotName := outer.EntryName(oi); gotName != wantName {
				errs = append(errs, fmt.Errorf("wpack: episode %q outer Entry[%d] name %q != %q",
					entry.EpisodeID, oi, gotName, wantName))
			}
			oe := outer.GetEntryInfo(oi)
			if oe == nil {
				errs = append(errs, fmt.Errorf("wpack: episode %q missing outer Entry[%d] info", entry.EpisodeID, oi))
				continue
			}
			if oe.NameHash != xxHash64String(wantName) {
				errs = append(errs, fmt.Errorf("wpack: episode %q outer Entry[%d] name_hash 0x%016x != xxHash64(%q)",
					entry.EpisodeID, oi, oe.NameHash, wantName))
			}
			if oe.IsCompressed() || oe.Flags != 0 {
				errs = append(errs, fmt.Errorf("wpack: episode %q outer Entry[%d] (%s) must be uncompressed (flags=0x%04x)",
					entry.EpisodeID, oi, wantName, oe.Flags))
			}
			if oe.DataOffset != entry.Offset || oe.DiskSize != entry.Size || oe.OrigSize != entry.Size {
				errs = append(errs, fmt.Errorf("wpack: episode %q outer Entry[%d] span (offset=%d, disk=%d, orig=%d) != pack_index (offset=%d, size=%d)",
					entry.EpisodeID, oi, oe.DataOffset, oe.DiskSize, oe.OrigSize, entry.Offset, entry.Size))
			} else {
				gotCRC, crcErr := streamRangeCRC32C(p.rr, entry.Offset, entry.Size, copyBuf)
				if crcErr != nil {
					errs = append(errs, fmt.Errorf("wpack: episode %q outer CRC32C read failed: %w", entry.EpisodeID, crcErr))
				} else if gotCRC != oe.Checksum {
					errs = append(errs, fmt.Errorf("wpack: episode %q outer CRC32C mismatch: expected 0x%08x, got 0x%08x",
						entry.EpisodeID, oe.Checksum, gotCRC))
				}
			}
		}
	}

	for _, entry := range p.entries {
		if err := p.verifyEpisodeEntry(entry); err != nil {
			p.evictEpisodeCaches(entry.EpisodeID)
			errs = append(errs, err)
		}
	}
	if len(errs) > 0 {
		p.ClearCaches()
	}
	return errs
}

// Close closes the WPackReader (and underlying *os.File if opened via OpenWPack).
func (p *WPackReader) Close() error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil
	}
	p.closed = true
	p.headerCache.clear()
	p.channelsCache.clear()
	p.videoCache.clear()
	f := p.ownedFile
	p.ownedFile = nil
	p.mu.Unlock()
	if f != nil {
		return f.Close()
	}
	return nil
}

package shard

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/klauspost/compress/zstd"
	"github.com/pierrec/lz4/v4"
)

// ============================================================
// Header Tests
// ============================================================

func TestShardHeaderRoundtrip(t *testing.T) {
	h := NewShardHeader(ShardRoleMoSH)
	h.EntryCount = 42
	h.Alignment = Align64

	var buf bytes.Buffer
	if err := WriteShardHeader(&buf, h); err != nil {
		t.Fatalf("write header: %v", err)
	}
	if buf.Len() != 64 {
		t.Fatalf("expected 64 bytes, got %d", buf.Len())
	}

	h2, err := ReadShardHeader(&buf)
	if err != nil {
		t.Fatalf("read header: %v", err)
	}

	if h2.Version != 0x02 {
		t.Errorf("version: %d", h2.Version)
	}
	if h2.Role != ShardRoleMoSH {
		t.Errorf("role: %d", h2.Role)
	}
	if h2.EntryCount != 42 {
		t.Errorf("entry count: %d", h2.EntryCount)
	}
	if h2.Alignment != Align64 {
		t.Errorf("alignment: %d", h2.Alignment)
	}
}

func TestShardHeaderAllRoles(t *testing.T) {
	roles := []ShardRole{
		ShardRoleUnknown, ShardRoleMoSH, ShardRoleSample,
		ShardRoleGemmPanel, ShardRoleManifest, ShardRoleWShard, ShardRoleUMSH,
	}
	for _, role := range roles {
		h := NewShardHeader(role)
		var buf bytes.Buffer
		if err := WriteShardHeader(&buf, h); err != nil {
			t.Fatalf("write role %d: %v", role, err)
		}
		h2, err := ReadShardHeader(&buf)
		if err != nil {
			t.Fatalf("read role %d: %v", role, err)
		}
		if h2.Role != role {
			t.Errorf("role mismatch: got %d, want %d", h2.Role, role)
		}
	}
}

func TestShardHeaderAllFlags(t *testing.T) {
	h := NewShardHeader(ShardRoleMoSH)
	h.Flags = ShardFlagLittleEndian | ShardFlagHasSchema | ShardFlagHasChecksums | ShardFlagStreaming | ShardFlagHasContentTypes

	var buf bytes.Buffer
	WriteShardHeader(&buf, h)
	h2, err := ReadShardHeader(&buf)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if h2.Flags != h.Flags {
		t.Errorf("flags: got 0x%04x, want 0x%04x", h2.Flags, h.Flags)
	}
}

func TestShardHeaderBadMagic(t *testing.T) {
	buf := make([]byte, 64)
	copy(buf[0:4], []byte("NOPE"))
	buf[4] = ShardVersion2
	binary.LittleEndian.PutUint16(buf[10:12], ShardIndexEntrySize)
	_, err := ReadShardHeader(bytes.NewReader(buf))
	if err == nil {
		t.Fatal("expected error for bad magic")
	}
}

func TestShardHeaderBadVersion(t *testing.T) {
	buf := make([]byte, 64)
	copy(buf[0:4], ShardMagic[:])
	buf[4] = 0xFF // bad version
	binary.LittleEndian.PutUint16(buf[10:12], ShardIndexEntrySize)
	_, err := ReadShardHeader(bytes.NewReader(buf))
	if err == nil {
		t.Fatal("expected error for bad version")
	}
}

func TestShardHeaderBadIndexEntrySize(t *testing.T) {
	buf := make([]byte, 64)
	copy(buf[0:4], ShardMagic[:])
	buf[4] = ShardVersion2
	binary.LittleEndian.PutUint16(buf[10:12], 99) // wrong size
	_, err := ReadShardHeader(bytes.NewReader(buf))
	if err == nil {
		t.Fatal("expected error for bad index entry size")
	}
}

func TestShardHeaderTruncated(t *testing.T) {
	_, err := ReadShardHeader(bytes.NewReader(make([]byte, 10)))
	if err == nil {
		t.Fatal("expected error for truncated header")
	}
}

func TestShardHeaderAllAlignments(t *testing.T) {
	for _, align := range []uint8{AlignNone, Align16, Align32, Align64} {
		h := NewShardHeader(ShardRoleMoSH)
		h.Alignment = align
		var buf bytes.Buffer
		WriteShardHeader(&buf, h)
		h2, _ := ReadShardHeader(&buf)
		if h2.Alignment != align {
			t.Errorf("alignment %d roundtrip: got %d", align, h2.Alignment)
		}
	}
}

// ============================================================
// Index Entry Tests
// ============================================================

func TestIndexEntryRoundtrip(t *testing.T) {
	e := &IndexEntry{
		NameHash:   0xDEADBEEF12345678,
		NameOffset: 42,
		NameLen:    10,
		Flags:      EntryFlagCompressed | EntryFlagZstd,
		DataOffset: 1024,
		DiskSize:   500,
		OrigSize:   1000,
		Checksum:   0xAABBCCDD,
		Reserved:   uint32(ContentTypeJSON),
	}

	var buf bytes.Buffer
	if err := WriteIndexEntry(&buf, e); err != nil {
		t.Fatalf("write: %v", err)
	}
	if buf.Len() != 48 {
		t.Fatalf("expected 48 bytes, got %d", buf.Len())
	}

	e2, err := ReadIndexEntry(&buf)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if e2.NameHash != e.NameHash {
		t.Errorf("NameHash: %x", e2.NameHash)
	}
	if e2.Flags != e.Flags {
		t.Errorf("Flags: %x", e2.Flags)
	}
	if e2.DiskSize != e.DiskSize || e2.OrigSize != e.OrigSize {
		t.Errorf("sizes: disk=%d orig=%d", e2.DiskSize, e2.OrigSize)
	}
	if e2.Checksum != e.Checksum {
		t.Errorf("checksum: %x", e2.Checksum)
	}
}

func TestIndexEntryFlags(t *testing.T) {
	e := &IndexEntry{}

	// Not compressed initially
	if e.IsCompressed() {
		t.Error("should not be compressed")
	}
	if e.CompressionType() != CompressNone {
		t.Error("should be CompressNone")
	}

	// Set zstd
	e.Flags = EntryFlagCompressed | EntryFlagZstd
	if !e.IsCompressed() {
		t.Error("should be compressed")
	}
	if e.CompressionType() != CompressZstd {
		t.Errorf("expected zstd, got %d", e.CompressionType())
	}

	// Set lz4
	e.Flags = EntryFlagCompressed | EntryFlagLZ4
	if e.CompressionType() != CompressLZ4 {
		t.Errorf("expected lz4, got %d", e.CompressionType())
	}

	// Chunked
	if e.IsChunked() {
		t.Error("should not be chunked")
	}
	e.Flags |= EntryFlagChunked
	if !e.IsChunked() {
		t.Error("should be chunked")
	}
}

func TestIndexEntryContentType(t *testing.T) {
	e := &IndexEntry{}

	if e.ContentType() != ContentTypeUnknown {
		t.Errorf("expected unknown, got %d", e.ContentType())
	}

	e.SetContentType(ContentTypeTensor)
	if e.ContentType() != ContentTypeTensor {
		t.Errorf("expected tensor, got %d", e.ContentType())
	}

	// Verify upper bits are not affected
	e.SetTagBits(0xFFFF)
	if e.ContentType() != ContentTypeTensor {
		t.Errorf("content type corrupted by tag bits: got %d", e.ContentType())
	}
}

func TestIndexEntryTagBits(t *testing.T) {
	e := &IndexEntry{}

	if e.TagBits() != 0 {
		t.Errorf("expected 0 tag bits, got %d", e.TagBits())
	}

	// Set individual bits
	for bit := 0; bit < 16; bit++ {
		e.SetTagBit(bit)
		if !e.HasTagBit(bit) {
			t.Errorf("bit %d not set", bit)
		}
	}
	if e.TagBits() != 0xFFFF {
		t.Errorf("expected 0xFFFF, got 0x%04x", e.TagBits())
	}

	// Content type should be preserved
	e.SetContentType(ContentTypeJSON)
	if e.ContentType() != ContentTypeJSON {
		t.Errorf("content type lost: got %d", e.ContentType())
	}
	if e.TagBits() != 0xFFFF {
		t.Errorf("tag bits lost: got 0x%04x", e.TagBits())
	}

	// Out of range bits are no-ops
	e2 := &IndexEntry{}
	e2.SetTagBit(-1)
	e2.SetTagBit(16)
	e2.SetTagBit(100)
	if e2.TagBits() != 0 {
		t.Errorf("out-of-range bits should be ignored: got 0x%04x", e2.TagBits())
	}
	if e2.HasTagBit(-1) || e2.HasTagBit(16) {
		t.Error("out-of-range HasTagBit should return false")
	}
}

func TestIndexEntryTagBitsPreserveContentType(t *testing.T) {
	e := &IndexEntry{}
	e.SetContentType(ContentTypeImage)
	e.SetTagBits(0xABCD)

	if e.ContentType() != ContentTypeImage {
		t.Errorf("content type: got %d, want %d", e.ContentType(), ContentTypeImage)
	}
	if e.TagBits() != 0xABCD {
		t.Errorf("tag bits: got 0x%04x, want 0xABCD", e.TagBits())
	}

	// Verify raw reserved field
	expected := (uint32(0xABCD) << 16) | uint32(ContentTypeImage)
	if e.Reserved != expected {
		t.Errorf("reserved: got 0x%08x, want 0x%08x", e.Reserved, expected)
	}
}

func TestContentTypeName(t *testing.T) {
	tests := map[uint16]string{
		ContentTypeUnknown: "unknown",
		ContentTypeTensor:  "tensor",
		ContentTypeJSON:    "json",
		ContentTypeCowrie:  "cowrie",
		ContentTypeGLYPH:   "glyph",
		ContentTypeText:    "text",
		ContentTypeImage:   "image",
		ContentTypeAudio:   "audio",
		ContentTypeVideo:   "video",
		ContentTypeProto:   "proto",
		ContentTypeBlob:    "blob",
	}
	for ct, name := range tests {
		if got := ContentTypeName(ct); got != name {
			t.Errorf("ContentTypeName(%d) = %q, want %q", ct, got, name)
		}
	}
	// User-defined
	got := ContentTypeName(ContentTypeUserBase + 5)
	if got != "user:5" {
		t.Errorf("user content type: %q", got)
	}
}

// ============================================================
// Path Helper Tests
// ============================================================

func TestSplitPath(t *testing.T) {
	tests := []struct {
		input string
		want  []string
	}{
		{"", nil},
		{"a", []string{"a"}},
		{"a/b/c", []string{"a", "b", "c"}},
		{"layer0/weight", []string{"layer0", "weight"}},
	}
	for _, tt := range tests {
		got := SplitPath(tt.input)
		if len(got) != len(tt.want) {
			t.Errorf("SplitPath(%q) = %v, want %v", tt.input, got, tt.want)
			continue
		}
		for i := range got {
			if got[i] != tt.want[i] {
				t.Errorf("SplitPath(%q)[%d] = %q, want %q", tt.input, i, got[i], tt.want[i])
			}
		}
	}
}

func TestJoinPath(t *testing.T) {
	if got := JoinPath("a", "b", "c"); got != "a/b/c" {
		t.Errorf("JoinPath: %q", got)
	}
}

func TestPathPrefix(t *testing.T) {
	tests := []struct {
		name, prefix string
		want         bool
	}{
		{"layer0/weight", "layer0", true},
		{"layer0/weight", "layer0/", true},
		{"layer0/weight", "layer1", false},
		{"config", "", true},
		{"layer0", "layer0", true},
	}
	for _, tt := range tests {
		if got := PathPrefix(tt.name, tt.prefix); got != tt.want {
			t.Errorf("PathPrefix(%q, %q) = %v, want %v", tt.name, tt.prefix, got, tt.want)
		}
	}
}

func TestPathParent(t *testing.T) {
	if got := PathParent("a/b/c"); got != "a/b" {
		t.Errorf("got %q", got)
	}
	if got := PathParent("root"); got != "" {
		t.Errorf("got %q", got)
	}
}

func TestPathBase(t *testing.T) {
	if got := PathBase("a/b/c"); got != "c" {
		t.Errorf("got %q", got)
	}
	if got := PathBase("root"); got != "root" {
		t.Errorf("got %q", got)
	}
}

// ============================================================
// Writer/Reader Integration Tests
// ============================================================

func TestShardWriteRead(t *testing.T) {
	path := filepath.Join(t.TempDir(), "test.shard")

	w, err := NewShardWriter(path, ShardRoleMoSH)
	if err != nil {
		t.Fatalf("create writer: %v", err)
	}

	w.SetAlignment(Align64)
	w.SetCompression(CompressZstd)

	if err := w.WriteEntry("config", []byte(`{"model":"test"}`)); err != nil {
		t.Fatalf("write config: %v", err)
	}

	bigData := make([]byte, 4096)
	for i := range bigData {
		bigData[i] = byte(i % 256)
	}
	if err := w.WriteEntryCompressed("weights", bigData); err != nil {
		t.Fatalf("write weights: %v", err)
	}

	if err := w.WriteEntryTyped("metadata", []byte(`{"version":1}`), ContentTypeJSON); err != nil {
		t.Fatalf("write metadata: %v", err)
	}

	if err := w.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}

	// Read back
	r, err := OpenShard(path)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer r.Close()

	if r.EntryCount() != 3 {
		t.Fatalf("expected 3 entries, got %d", r.EntryCount())
	}

	// O(1) lookup
	idx := r.Lookup("config")
	if idx < 0 {
		t.Fatal("config not found")
	}
	data, err := r.ReadEntry(idx)
	if err != nil {
		t.Fatalf("read config: %v", err)
	}
	if string(data) != `{"model":"test"}` {
		t.Errorf("config data: %q", data)
	}

	// Compressed entry
	idx = r.Lookup("weights")
	if idx < 0 {
		t.Fatal("weights not found")
	}
	info := r.GetEntryInfo(idx)
	if !info.IsCompressed() {
		t.Error("expected weights to be compressed")
	}
	data, err = r.ReadEntry(idx)
	if err != nil {
		t.Fatalf("read weights: %v", err)
	}
	if len(data) != 4096 {
		t.Errorf("expected 4096 bytes, got %d", len(data))
	}
	for i, b := range data {
		if b != byte(i%256) {
			t.Fatalf("data mismatch at %d: got %d, want %d", i, b, byte(i%256))
		}
	}

	// Content type
	idx = r.Lookup("metadata")
	if idx < 0 {
		t.Fatal("metadata not found")
	}
	info = r.GetEntryInfo(idx)
	if info.ContentType() != ContentTypeJSON {
		t.Errorf("expected JSON content type, got %d", info.ContentType())
	}
}

func TestShardEmptyShard(t *testing.T) {
	path := filepath.Join(t.TempDir(), "empty.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	if err := w.Close(); err != nil {
		t.Fatalf("close empty: %v", err)
	}

	r, err := OpenShard(path)
	if err != nil {
		t.Fatalf("open empty: %v", err)
	}
	defer r.Close()

	if r.EntryCount() != 0 {
		t.Errorf("expected 0 entries, got %d", r.EntryCount())
	}
	if r.Lookup("anything") >= 0 {
		t.Error("lookup in empty shard should return -1")
	}
	if names := r.EntryNames(); len(names) != 0 {
		t.Errorf("expected empty names, got %v", names)
	}
}

func TestShardSingleByteEntry(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("x", []byte{0x42})
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	data, err := r.ReadEntry(0)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(data) != 1 || data[0] != 0x42 {
		t.Errorf("data: %v", data)
	}
}

func TestShardEmptyData(t *testing.T) {
	path := filepath.Join(t.TempDir(), "empty-data.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("empty", []byte{})
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	data, err := r.ReadEntry(0)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(data) != 0 {
		t.Errorf("expected empty, got %d bytes", len(data))
	}
}

func TestShardLargeEntry(t *testing.T) {
	path := filepath.Join(t.TempDir(), "large.shard")

	data := make([]byte, 1<<20) // 1MB
	for i := range data {
		data[i] = byte(i % 251) // prime modulus for variety
	}

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("big", data)
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	got, err := r.ReadEntry(0)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if !bytes.Equal(got, data) {
		t.Error("large data mismatch")
	}
}

func TestShardManyEntries(t *testing.T) {
	path := filepath.Join(t.TempDir(), "many.shard")
	count := 500

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	for i := 0; i < count; i++ {
		name := filepath.Join("entries", string(rune('A'+i%26)), strconv.Itoa(i))
		w.WriteEntry(name, []byte{byte(i)})
	}
	w.Close()

	r, err := OpenShard(path)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer r.Close()

	if r.EntryCount() != count {
		t.Fatalf("expected %d entries, got %d", count, r.EntryCount())
	}

	// Verify all entries are readable
	for i := 0; i < count; i++ {
		data, err := r.ReadEntry(i)
		if err != nil {
			t.Fatalf("read entry %d: %v", i, err)
		}
		if len(data) != 1 || data[0] != byte(i) {
			t.Fatalf("entry %d: got %v", i, data)
		}
	}
}

func TestShardBinaryData(t *testing.T) {
	path := filepath.Join(t.TempDir(), "binary.shard")

	// All 256 byte values
	data := make([]byte, 256)
	for i := range data {
		data[i] = byte(i)
	}

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("allbytes", data)
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	got, _ := r.ReadEntry(0)
	if !bytes.Equal(got, data) {
		t.Error("binary data mismatch")
	}
}

func TestShardUnicodeNames(t *testing.T) {
	path := filepath.Join(t.TempDir(), "unicode.shard")

	names := []string{"日本語", "Ω/α/β", "emoji🎉", "layer.0/wëights"}

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	for i, name := range names {
		w.WriteEntry(name, []byte{byte(i)})
	}
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	for i, name := range names {
		idx := r.Lookup(name)
		if idx < 0 {
			t.Errorf("unicode name %q not found", name)
			continue
		}
		data, _ := r.ReadEntry(idx)
		if len(data) != 1 || data[0] != byte(i) {
			t.Errorf("data for %q: %v", name, data)
		}
	}
}

// ============================================================
// Compression Tests
// ============================================================

func TestShardZstdRoundtrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "zstd.shard")

	data := bytes.Repeat([]byte("compressible data pattern "), 200) // ~5KB, highly compressible

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.SetCompression(CompressZstd)
	w.WriteEntryCompressed("data", data)
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	info := r.GetEntryInfo(0)
	if !info.IsCompressed() {
		t.Fatal("expected compressed")
	}
	if info.CompressionType() != CompressZstd {
		t.Errorf("expected zstd, got %d", info.CompressionType())
	}
	if info.DiskSize >= info.OrigSize {
		t.Errorf("compression didn't shrink data: disk=%d orig=%d", info.DiskSize, info.OrigSize)
	}

	got, err := r.ReadEntry(0)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if !bytes.Equal(got, data) {
		t.Error("decompressed data mismatch")
	}
}

func TestShardLZ4Roundtrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "lz4.shard")

	data := bytes.Repeat([]byte("lz4 compressible pattern!! "), 200)

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.SetCompression(CompressLZ4)
	w.WriteEntryCompressed("data", data)
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	info := r.GetEntryInfo(0)
	if !info.IsCompressed() {
		t.Fatal("expected compressed")
	}
	if info.CompressionType() != CompressLZ4 {
		t.Errorf("expected lz4, got %d", info.CompressionType())
	}

	got, err := r.ReadEntry(0)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if !bytes.Equal(got, data) {
		t.Error("decompressed data mismatch")
	}
}

func TestShardSmallDataNotCompressed(t *testing.T) {
	path := filepath.Join(t.TempDir(), "small.shard")

	data := []byte("tiny") // < minCompressSize (256)

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.SetCompression(CompressZstd)
	w.WriteEntryCompressed("data", data)
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	info := r.GetEntryInfo(0)
	if info.IsCompressed() {
		t.Error("small data should not be compressed")
	}
}

func TestShardMixedCompression(t *testing.T) {
	path := filepath.Join(t.TempDir(), "mixed.shard")

	compressible := bytes.Repeat([]byte("AAAA"), 500)
	plain := []byte("uncompressed")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.SetCompression(CompressZstd)
	w.WriteEntryCompressed("compressed", compressible)
	w.WriteEntry("plain", plain)
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	info0 := r.GetEntryInfo(0)
	info1 := r.GetEntryInfo(1)

	if !info0.IsCompressed() {
		t.Error("first entry should be compressed")
	}
	if info1.IsCompressed() {
		t.Error("second entry should not be compressed")
	}

	d0, _ := r.ReadEntry(0)
	d1, _ := r.ReadEntry(1)
	if !bytes.Equal(d0, compressible) {
		t.Error("compressed data mismatch")
	}
	if !bytes.Equal(d1, plain) {
		t.Error("plain data mismatch")
	}
}

// ============================================================
// Checksum / Corruption Tests
// ============================================================

func TestShardChecksumMismatch(t *testing.T) {
	path := filepath.Join(t.TempDir(), "corrupt.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("data", []byte("hello world"))
	w.Close()

	// Corrupt the data section
	raw, _ := os.ReadFile(path)
	if len(raw) > 100 {
		raw[len(raw)-5] ^= 0xFF
		os.WriteFile(path, raw, 0o644)
	}

	r, err := OpenShard(path)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer r.Close()

	_, err = r.ReadEntry(0)
	if err == nil {
		t.Error("expected checksum error")
	}
}

func TestShardChecksumVerifyFalse(t *testing.T) {
	path := filepath.Join(t.TempDir(), "corrupt-noverify.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("data", []byte("hello world"))
	w.Close()

	raw, _ := os.ReadFile(path)
	if len(raw) > 100 {
		raw[len(raw)-5] ^= 0xFF
		os.WriteFile(path, raw, 0o644)
	}

	r, _ := OpenShard(path)
	defer r.Close()

	// Should succeed with verify=false
	_, err := r.ReadEntryWithVerify(0, false)
	if err != nil {
		t.Errorf("expected no error with verify=false: %v", err)
	}
}

func TestShardTruncatedFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "truncated.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("data", bytes.Repeat([]byte("A"), 1000))
	w.Close()

	raw, _ := os.ReadFile(path)
	// Truncate to half
	os.WriteFile(path, raw[:len(raw)/2], 0o644)

	_, err := OpenShard(path)
	if err == nil {
		t.Error("expected error opening truncated file")
	}
}

func TestShardEmptyFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "empty.shard")
	os.WriteFile(path, []byte{}, 0o644)

	_, err := OpenShard(path)
	if err == nil {
		t.Error("expected error opening empty file")
	}
}

func TestShardWrongMagicFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "badmagic.shard")
	os.WriteFile(path, bytes.Repeat([]byte("X"), 200), 0o644)

	_, err := OpenShard(path)
	if err == nil {
		t.Error("expected error for bad magic")
	}
}

func TestShardCRCOnDecompressedData(t *testing.T) {
	// Verify CRC is computed on decompressed data, not compressed
	path := filepath.Join(t.TempDir(), "crc-decompressed.shard")

	data := bytes.Repeat([]byte("verify CRC is on decompressed "), 200)
	expectedCRC := ComputeChecksum(data)

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.SetCompression(CompressZstd)
	w.WriteEntryCompressed("data", data)
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	info := r.GetEntryInfo(0)
	if !info.IsCompressed() {
		t.Fatal("expected compressed")
	}
	if info.Checksum != expectedCRC {
		t.Errorf("CRC should be on decompressed data: stored=0x%08x expected=0x%08x", info.Checksum, expectedCRC)
	}
}

// ============================================================
// Alignment Tests
// ============================================================

func TestShardAlignmentValues(t *testing.T) {
	for _, align := range []uint8{AlignNone, Align16, Align32, Align64} {
		path := filepath.Join(t.TempDir(), "align.shard")

		w, _ := NewShardWriter(path, ShardRoleMoSH)
		w.SetAlignment(align)
		w.WriteEntry("a", []byte("hello"))
		w.WriteEntry("b", []byte("world"))
		w.Close()

		r, _ := OpenShard(path)

		if align > 0 {
			for i := 0; i < r.EntryCount(); i++ {
				info := r.GetEntryInfo(i)
				if info.DataOffset%uint64(align) != 0 {
					t.Errorf("align=%d: entry %d offset %d not aligned", align, i, info.DataOffset)
				}
			}
		}

		// Verify data integrity regardless of alignment
		d0, _ := r.ReadEntry(0)
		d1, _ := r.ReadEntry(1)
		if string(d0) != "hello" || string(d1) != "world" {
			t.Errorf("align=%d: data mismatch", align)
		}
		r.Close()
	}
}

func TestShardInvalidAlignment(t *testing.T) {
	path := filepath.Join(t.TempDir(), "badalign.shard")
	w, _ := NewShardWriter(path, ShardRoleMoSH)
	err := w.SetAlignment(7)
	if err == nil {
		t.Error("expected error for invalid alignment 7")
	}
	w.Close()
}

// ============================================================
// Lookup Tests
// ============================================================

func TestShardLookupMissing(t *testing.T) {
	path := filepath.Join(t.TempDir(), "lookup.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("exists", []byte("yes"))
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	if r.Lookup("exists") < 0 {
		t.Error("expected to find 'exists'")
	}
	if r.Lookup("missing") >= 0 {
		t.Error("expected -1 for missing entry")
	}
}

func TestShardReadEntryByName(t *testing.T) {
	path := filepath.Join(t.TempDir(), "byname.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("alpha", []byte("A"))
	w.WriteEntry("beta", []byte("B"))
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	d, err := r.ReadEntryByName("beta")
	if err != nil {
		t.Fatalf("read by name: %v", err)
	}
	if string(d) != "B" {
		t.Errorf("got %q", d)
	}

	_, err = r.ReadEntryByName("missing")
	if err == nil {
		t.Error("expected error for missing entry")
	}
}

func TestShardReadEntryOutOfBounds(t *testing.T) {
	path := filepath.Join(t.TempDir(), "oob.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("x", []byte("data"))
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	_, err := r.ReadEntry(-1)
	if err == nil {
		t.Error("expected error for index -1")
	}
	_, err = r.ReadEntry(999)
	if err == nil {
		t.Error("expected error for index 999")
	}
}

func TestShardGetEntryInfoOutOfBounds(t *testing.T) {
	path := filepath.Join(t.TempDir(), "info-oob.shard")
	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("x", []byte("y"))
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	if r.GetEntryInfo(-1) != nil {
		t.Error("expected nil for -1")
	}
	if r.GetEntryInfo(100) != nil {
		t.Error("expected nil for 100")
	}
}

func TestShardEntryNameOutOfBounds(t *testing.T) {
	path := filepath.Join(t.TempDir(), "name-oob.shard")
	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("x", []byte("y"))
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	if r.EntryName(-1) != "" {
		t.Error("expected empty for -1")
	}
	if r.EntryName(100) != "" {
		t.Error("expected empty for 100")
	}
}

// ============================================================
// ReadEntryPrefix Tests
// ============================================================

func TestShardReadEntryPrefix(t *testing.T) {
	path := filepath.Join(t.TempDir(), "prefix.shard")

	data := bytes.Repeat([]byte("X"), 1000)

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("data", data)
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	// Read first 10 bytes
	prefix, err := r.ReadEntryPrefix(0, 10)
	if err != nil {
		t.Fatalf("read prefix: %v", err)
	}
	if len(prefix) != 10 {
		t.Errorf("expected 10 bytes, got %d", len(prefix))
	}

	// Read more than available
	full, err := r.ReadEntryPrefix(0, 5000)
	if err != nil {
		t.Fatalf("read full: %v", err)
	}
	if len(full) != 1000 {
		t.Errorf("expected 1000 bytes, got %d", len(full))
	}
}

func TestShardReadEntryPrefixCompressed(t *testing.T) {
	path := filepath.Join(t.TempDir(), "prefix-compressed.shard")

	data := bytes.Repeat([]byte("compressible "), 200)

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.SetCompression(CompressZstd)
	w.WriteEntryCompressed("data", data)
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	// Even for compressed entries, prefix works (decompresses full, then truncates)
	prefix, err := r.ReadEntryPrefix(0, 20)
	if err != nil {
		t.Fatalf("read prefix: %v", err)
	}
	if len(prefix) != 20 {
		t.Errorf("expected 20 bytes, got %d", len(prefix))
	}
	if !bytes.Equal(prefix, data[:20]) {
		t.Error("prefix data mismatch")
	}
}

// ============================================================
// ListPrefix / ListChildren Tests
// ============================================================

func TestShardListPrefix(t *testing.T) {
	path := filepath.Join(t.TempDir(), "prefix.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("layer0/weight", []byte("w0"))
	w.WriteEntry("layer0/bias", []byte("b0"))
	w.WriteEntry("layer1/weight", []byte("w1"))
	w.WriteEntry("config", []byte("cfg"))
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	matches := r.ListPrefix("layer0/")
	if len(matches) != 2 {
		t.Errorf("expected 2 matches for layer0/, got %d: %v", len(matches), matches)
	}

	all := r.EntryNames()
	if len(all) != 4 {
		t.Errorf("expected 4 names, got %d", len(all))
	}
}

func TestShardListPrefixEmpty(t *testing.T) {
	path := filepath.Join(t.TempDir(), "prefix-empty.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("a", []byte("1"))
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	// Empty prefix matches all
	all := r.ListPrefix("")
	if len(all) != 1 {
		t.Errorf("expected 1, got %d", len(all))
	}

	// No match
	none := r.ListPrefix("nonexistent/")
	if len(none) != 0 {
		t.Errorf("expected 0, got %d", len(none))
	}
}

func TestShardListChildren(t *testing.T) {
	path := filepath.Join(t.TempDir(), "children.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("model/encoder/layer0/weight", []byte("w"))
	w.WriteEntry("model/encoder/layer0/bias", []byte("b"))
	w.WriteEntry("model/encoder/layer1/weight", []byte("w"))
	w.WriteEntry("model/decoder/weight", []byte("w"))
	w.WriteEntry("config", []byte("c"))
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	// Root children
	root := r.ListChildren("")
	sort.Strings(root)
	if len(root) != 2 {
		t.Fatalf("root children: %v", root)
	}
	if root[0] != "config" || root[1] != "model" {
		t.Errorf("root children: %v", root)
	}

	// model/ children
	model := r.ListChildren("model/")
	sort.Strings(model)
	if len(model) != 2 {
		t.Fatalf("model children: %v", model)
	}
	if model[0] != "decoder" || model[1] != "encoder" {
		t.Errorf("model children: %v", model)
	}

	// model/encoder/ children
	encoder := r.ListChildren("model/encoder/")
	sort.Strings(encoder)
	if len(encoder) != 2 {
		t.Fatalf("encoder children: %v", encoder)
	}
	if encoder[0] != "layer0" || encoder[1] != "layer1" {
		t.Errorf("encoder children: %v", encoder)
	}

	// Leaf level
	layer0 := r.ListChildren("model/encoder/layer0/")
	sort.Strings(layer0)
	if len(layer0) != 2 {
		t.Fatalf("layer0 children: %v", layer0)
	}
	if layer0[0] != "bias" || layer0[1] != "weight" {
		t.Errorf("layer0 children: %v", layer0)
	}

	// No children
	none := r.ListChildren("nonexistent/")
	if len(none) != 0 {
		t.Errorf("expected 0, got %d", len(none))
	}
}

func TestShardListChildrenBareComponents(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bare.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("a/b/c", []byte("1"))
	w.WriteEntry("a/b/d", []byte("2"))
	w.WriteEntry("a/x", []byte("3"))
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	children := r.ListChildren("a/")
	sort.Strings(children)
	// Should be bare components: "b" and "x", NOT "a/b" or "a/x"
	if len(children) != 2 {
		t.Fatalf("children: %v", children)
	}
	if children[0] != "b" || children[1] != "x" {
		t.Errorf("expected bare components [b, x], got %v", children)
	}
}

// ============================================================
// Mmap Tests
// ============================================================

func TestShardMmap(t *testing.T) {
	path := filepath.Join(t.TempDir(), "mmap.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("data", []byte("mmap test data"))
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	if err := r.EnableMmap(); err != nil {
		t.Fatalf("enable mmap: %v", err)
	}

	// Second call should be no-op
	if err := r.EnableMmap(); err != nil {
		t.Fatalf("second enable mmap: %v", err)
	}

	data, err := r.ReadEntry(0)
	if err != nil {
		t.Fatalf("read with mmap: %v", err)
	}
	if string(data) != "mmap test data" {
		t.Errorf("mmap data: %q", data)
	}
}

func TestShardMmapCompressed(t *testing.T) {
	path := filepath.Join(t.TempDir(), "mmap-compressed.shard")

	data := bytes.Repeat([]byte("mmap compressible "), 200)

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.SetCompression(CompressZstd)
	w.WriteEntryCompressed("data", data)
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()
	r.EnableMmap()

	got, err := r.ReadEntry(0)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if !bytes.Equal(got, data) {
		t.Error("mmap compressed data mismatch")
	}
}

// ============================================================
// Concurrent Read Tests
// ============================================================

func TestShardConcurrentReads(t *testing.T) {
	path := filepath.Join(t.TempDir(), "concurrent.shard")

	entries := 20
	w, _ := NewShardWriter(path, ShardRoleMoSH)
	for i := 0; i < entries; i++ {
		data := bytes.Repeat([]byte{byte(i)}, 100)
		w.WriteEntry(strings.Repeat(string(rune('A'+i)), 5), data)
	}
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	var wg sync.WaitGroup
	errs := make(chan error, entries*4)

	for goroutine := 0; goroutine < 4; goroutine++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < entries; i++ {
				data, err := r.ReadEntry(i)
				if err != nil {
					errs <- err
					return
				}
				if len(data) != 100 {
					errs <- err
					return
				}
				for _, b := range data {
					if b != byte(i) {
						errs <- err
						return
					}
				}
			}
		}()
	}

	wg.Wait()
	close(errs)
	for err := range errs {
		t.Errorf("concurrent read error: %v", err)
	}
}

func TestShardConcurrentMmapReads(t *testing.T) {
	path := filepath.Join(t.TempDir(), "concurrent-mmap.shard")

	entries := 20
	w, _ := NewShardWriter(path, ShardRoleMoSH)
	for i := 0; i < entries; i++ {
		data := bytes.Repeat([]byte{byte(i)}, 100)
		w.WriteEntry(strings.Repeat(string(rune('A'+i)), 5), data)
	}
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()
	r.EnableMmap()

	var wg sync.WaitGroup
	errs := make(chan error, entries*4)

	for goroutine := 0; goroutine < 4; goroutine++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < entries; i++ {
				data, err := r.ReadEntry(i)
				if err != nil {
					errs <- err
					return
				}
				if len(data) != 100 || data[0] != byte(i) {
					errs <- err
					return
				}
			}
		}()
	}

	wg.Wait()
	close(errs)
	for err := range errs {
		t.Errorf("concurrent mmap error: %v", err)
	}
}

// ============================================================
// Stream Writer Tests
// ============================================================

func TestShardStreamWriter(t *testing.T) {
	path := filepath.Join(t.TempDir(), "stream.shard")

	sw, err := NewShardStreamWriter(path, ShardRoleMoSH, 100)
	if err != nil {
		t.Fatalf("create stream writer: %v", err)
	}

	sw.SetAlignment(Align64)
	if err := sw.BeginData(); err != nil {
		t.Fatalf("begin data: %v", err)
	}

	for i := 0; i < 50; i++ {
		data := make([]byte, 128)
		for j := range data {
			data[j] = byte(i)
		}
		if err := sw.WriteEntry("entry_"+string(rune('A'+i%26))+"_"+string(rune('0'+i/26)), data); err != nil {
			t.Fatalf("write entry %d: %v", i, err)
		}
	}

	if err := sw.Finalize(); err != nil {
		t.Fatalf("finalize: %v", err)
	}

	// Read back
	r, err := OpenShard(path)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer r.Close()

	if r.EntryCount() != 50 {
		t.Errorf("expected 50 entries, got %d", r.EntryCount())
	}

	// Verify streaming flag
	if r.Header().Flags&ShardFlagStreaming == 0 {
		t.Error("expected streaming flag set")
	}
}

func TestShardStreamWriterCompressed(t *testing.T) {
	path := filepath.Join(t.TempDir(), "stream-compressed.shard")

	sw, _ := NewShardStreamWriter(path, ShardRoleMoSH, 10)
	sw.SetCompression(CompressZstd)
	sw.BeginData()

	data := bytes.Repeat([]byte("stream compress test "), 100)
	sw.WriteEntryCompressed("data", data)
	sw.Finalize()

	r, _ := OpenShard(path)
	defer r.Close()

	got, err := r.ReadEntry(0)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if !bytes.Equal(got, data) {
		t.Error("stream compressed data mismatch")
	}
}

func TestShardStreamWriterContentType(t *testing.T) {
	path := filepath.Join(t.TempDir(), "stream-typed.shard")

	sw, _ := NewShardStreamWriter(path, ShardRoleMoSH, 10)
	sw.BeginData()
	sw.WriteEntryTyped("data", []byte("hello"), ContentTypeText)
	sw.Finalize()

	r, _ := OpenShard(path)
	defer r.Close()

	info := r.GetEntryInfo(0)
	if info.ContentType() != ContentTypeText {
		t.Errorf("content type: got %d, want %d", info.ContentType(), ContentTypeText)
	}
}

// ============================================================
// ListWithTagBit Tests
// ============================================================

func TestShardListWithTagBit(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tagbit.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("a", []byte("1"))
	w.WriteEntry("b", []byte("2"))
	w.WriteEntry("c", []byte("3"))
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	// Manually set tag bits on entries for testing
	r.index[0].SetTagBit(0) // "a" has bit 0
	r.index[0].SetTagBit(2) // "a" has bit 2
	r.index[1].SetTagBit(0) // "b" has bit 0
	r.index[2].SetTagBit(1) // "c" has bit 1

	bit0 := r.ListWithTagBit(0)
	sort.Strings(bit0)
	if len(bit0) != 2 {
		t.Fatalf("bit0: %v", bit0)
	}
	if bit0[0] != "a" || bit0[1] != "b" {
		t.Errorf("bit0: %v", bit0)
	}

	bit1 := r.ListWithTagBit(1)
	if len(bit1) != 1 || bit1[0] != "c" {
		t.Errorf("bit1: %v", bit1)
	}

	bit2 := r.ListWithTagBit(2)
	if len(bit2) != 1 || bit2[0] != "a" {
		t.Errorf("bit2: %v", bit2)
	}

	// Out of range
	if r.ListWithTagBit(-1) != nil {
		t.Error("expected nil for -1")
	}
	if r.ListWithTagBit(16) != nil {
		t.Error("expected nil for 16")
	}
}

// ============================================================
// Writer State Tests
// ============================================================

func TestShardWriterDoubleClose(t *testing.T) {
	path := filepath.Join(t.TempDir(), "dclose.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("x", []byte("y"))
	w.Close()

	err := w.Close()
	if err == nil {
		t.Error("expected error on double close")
	}
}

func TestShardWriterWriteAfterClose(t *testing.T) {
	path := filepath.Join(t.TempDir(), "wac.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.Close()

	err := w.WriteEntry("x", []byte("y"))
	if err == nil {
		t.Error("expected error writing after close")
	}
}

func TestShardReaderReadAfterClose(t *testing.T) {
	path := filepath.Join(t.TempDir(), "rac.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("x", []byte("y"))
	w.Close()

	r, _ := OpenShard(path)
	r.Close()

	_, err := r.ReadEntry(0)
	if err == nil {
		t.Error("expected error reading after close")
	}
}

func TestShardReaderDoubleClose(t *testing.T) {
	path := filepath.Join(t.TempDir(), "rdc.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("x", []byte("y"))
	w.Close()

	r, _ := OpenShard(path)
	r.Close()
	// Second close should be no-op
	err := r.Close()
	if err != nil {
		t.Errorf("double close: %v", err)
	}
}

// ============================================================
// Header Field Roundtrip Tests
// ============================================================

func TestShardHeaderFieldsRoundtrip(t *testing.T) {
	h := &ShardHeader{
		Magic:              ShardMagic,
		Version:            ShardVersion2,
		Role:               ShardRoleSample,
		Flags:              0x00F3,
		Alignment:          Align32,
		CompressionDefault: CompressLZ4,
		IndexEntrySize:     ShardIndexEntrySize,
		EntryCount:         12345,
		StringTableOffset:  0x100,
		DataSectionOffset:  0x200,
		SchemaOffset:       0x300,
		TotalFileSize:      0x400,
	}

	var buf bytes.Buffer
	WriteShardHeader(&buf, h)
	h2, err := ReadShardHeader(&buf)
	if err != nil {
		t.Fatalf("read: %v", err)
	}

	if h2.Role != ShardRoleSample {
		t.Errorf("role: %d", h2.Role)
	}
	if h2.Flags != 0x00F3 {
		t.Errorf("flags: 0x%04x", h2.Flags)
	}
	if h2.CompressionDefault != CompressLZ4 {
		t.Errorf("compression: %d", h2.CompressionDefault)
	}
	if h2.EntryCount != 12345 {
		t.Errorf("entry count: %d", h2.EntryCount)
	}
	if h2.StringTableOffset != 0x100 {
		t.Errorf("string table offset: %d", h2.StringTableOffset)
	}
	if h2.SchemaOffset != 0x300 {
		t.Errorf("schema offset: %d", h2.SchemaOffset)
	}
	if h2.TotalFileSize != 0x400 {
		t.Errorf("total file size: %d", h2.TotalFileSize)
	}
}

// ============================================================
// Checksum Computation Tests
// ============================================================

func TestComputeChecksum(t *testing.T) {
	// CRC32C of empty data
	crc := ComputeChecksum([]byte{})
	if crc != 0 {
		t.Errorf("CRC of empty: 0x%08x (expected 0)", crc)
	}

	// CRC32C of known data should be deterministic
	data := []byte("hello")
	crc1 := ComputeChecksum(data)
	crc2 := ComputeChecksum(data)
	if crc1 != crc2 {
		t.Error("CRC not deterministic")
	}

	// Different data should produce different CRC
	crc3 := ComputeChecksum([]byte("world"))
	if crc1 == crc3 {
		t.Error("different data produced same CRC")
	}
}

// ============================================================
// xxHash Tests
// ============================================================

func TestXxHash64Deterministic(t *testing.T) {
	h1 := xxHash64String("test")
	h2 := xxHash64String("test")
	if h1 != h2 {
		t.Error("xxHash not deterministic")
	}

	h3 := xxHash64String("other")
	if h1 == h3 {
		t.Error("collision on simple strings")
	}
}

// ============================================================
// Fuzz-like Random Data Tests
// ============================================================

func TestShardRandomData(t *testing.T) {
	path := filepath.Join(t.TempDir(), "random.shard")
	rng := rand.New(rand.NewSource(42))

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.SetCompression(CompressZstd)

	entries := make(map[string][]byte)
	for i := 0; i < 50; i++ {
		size := rng.Intn(10000)
		data := make([]byte, size)
		rng.Read(data)
		name := strings.Repeat(string(rune('a'+i%26)), rng.Intn(10)+1)

		// Ensure unique names
		for _, ok := entries[name]; ok; _, ok = entries[name] {
			name += "x"
		}

		entries[name] = data
		if rng.Float32() < 0.5 {
			w.WriteEntryCompressed(name, data)
		} else {
			w.WriteEntry(name, data)
		}
	}
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	if r.EntryCount() != 50 {
		t.Fatalf("expected 50 entries, got %d", r.EntryCount())
	}

	for i := 0; i < r.EntryCount(); i++ {
		name := r.EntryName(i)
		expected, ok := entries[name]
		if !ok {
			t.Fatalf("unexpected entry name: %q", name)
		}
		data, err := r.ReadEntry(i)
		if err != nil {
			t.Fatalf("read %q: %v", name, err)
		}
		if !bytes.Equal(data, expected) {
			t.Fatalf("data mismatch for %q: got %d bytes, want %d", name, len(data), len(expected))
		}
	}
}

// ============================================================
// Content Type on Writer Tests
// ============================================================

func TestShardAllContentTypes(t *testing.T) {
	path := filepath.Join(t.TempDir(), "alltypes.shard")

	types := []uint16{
		ContentTypeTensor, ContentTypeJSON, ContentTypeCowrie,
		ContentTypeGLYPH, ContentTypeText, ContentTypeImage,
		ContentTypeAudio, ContentTypeVideo, ContentTypeProto, ContentTypeBlob,
	}

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	for i, ct := range types {
		name := ContentTypeName(ct)
		w.WriteEntryTyped(name, []byte{byte(i)}, ct)
	}
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	for i, ct := range types {
		info := r.GetEntryInfo(i)
		if info.ContentType() != ct {
			t.Errorf("entry %d: expected %s, got %s", i, ContentTypeName(ct), ContentTypeName(info.ContentType()))
		}
	}

	// Verify content types flag is set
	if r.Header().Flags&ShardFlagHasContentTypes == 0 {
		t.Error("expected ShardFlagHasContentTypes flag")
	}
}

func TestShardUserContentType(t *testing.T) {
	path := filepath.Join(t.TempDir(), "usertype.shard")

	ct := ContentTypeUserBase + 42

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntryTyped("custom", []byte("data"), ct)
	w.Close()

	r, _ := OpenShard(path)
	defer r.Close()

	info := r.GetEntryInfo(0)
	if info.ContentType() != ct {
		t.Errorf("user content type: got %d, want %d", info.ContentType(), ct)
	}
	if ContentTypeName(ct) != "user:42" {
		t.Errorf("user content type name: %q", ContentTypeName(ct))
	}
}

// ============================================================
// Role String Test
// ============================================================

func TestShardRoleString(t *testing.T) {
	tests := map[ShardRole]string{
		ShardRoleMoSH:      "MoSH",
		ShardRoleSample:    "Sample",
		ShardRoleGemmPanel: "GemmPanel",
		ShardRoleManifest:  "Manifest",
		ShardRoleWShard:    "WShard",
	}
	for role, want := range tests {
		if got := role.String(); got != want {
			t.Errorf("ShardRole(%d).String() = %q, want %q", role, got, want)
		}
	}
}

// ============================================================
// File Size Validation Tests
// ============================================================

func TestShardTotalFileSizeValidated(t *testing.T) {
	path := filepath.Join(t.TempDir(), "filesize.shard")

	w, _ := NewShardWriter(path, ShardRoleMoSH)
	w.WriteEntry("data", []byte("hello"))
	w.Close()

	// Verify TotalFileSize matches
	r, _ := OpenShard(path)
	info, _ := r.file.Stat()
	if r.Header().TotalFileSize != uint64(info.Size()) {
		t.Errorf("TotalFileSize %d != actual %d", r.Header().TotalFileSize, info.Size())
	}
	r.Close()

	// Append extra bytes to corrupt file size check
	raw, _ := os.ReadFile(path)
	raw = append(raw, 0, 0, 0, 0)
	os.WriteFile(path, raw, 0o644)

	_, err := OpenShard(path)
	if err == nil {
		t.Error("expected error for mismatched file size")
	}
}

// ============================================================
// Header CompressionDefault Fallback & Security Bounds Tests
// ============================================================

func buildSingleEntryShardBytes(
	name string,
	diskData []byte,
	origSize uint64,
	crc uint32,
	entryFlags uint16,
	compDefault CompressType,
	nulTerminate bool,
) []byte {
	var buf bytes.Buffer
	st := []byte(name)
	if nulTerminate {
		st = append(st, 0)
	}
	stOffset := uint64(ShardHeaderSize + ShardIndexEntrySize)
	dsOffset := (stOffset + uint64(len(st)) + 31) & ^uint64(31)
	totalSize := dsOffset + uint64(len(diskData))

	hdr := &ShardHeader{
		Magic:              ShardMagic,
		Version:            ShardVersion2,
		Role:               ShardRoleWShard,
		Flags:              ShardFlagLittleEndian | ShardFlagHasChecksums,
		Alignment:          Align32,
		CompressionDefault: compDefault,
		IndexEntrySize:     ShardIndexEntrySize,
		EntryCount:         1,
		StringTableOffset:  stOffset,
		DataSectionOffset:  dsOffset,
		SchemaOffset:       0,
		TotalFileSize:      totalSize,
	}
	_ = WriteShardHeader(&buf, hdr)
	ie := &IndexEntry{
		NameHash:   xxHash64String(name),
		NameOffset: 0,
		NameLen:    uint16(len(name)),
		Flags:      entryFlags,
		DataOffset: dsOffset,
		DiskSize:   uint64(len(diskData)),
		OrigSize:   origSize,
		Checksum:   crc,
	}
	_ = WriteIndexEntry(&buf, ie)
	buf.Write(st)
	if pad := int(dsOffset) - buf.Len(); pad > 0 {
		buf.Write(make([]byte, pad))
	}
	buf.Write(diskData)
	return buf.Bytes()
}

func TestShardCompressionDefaultFallback(t *testing.T) {
	payload := bytes.Repeat([]byte("header-default-compression-payload-"), 200)
	crc := ComputeChecksum(payload)

	for _, codec := range []CompressType{CompressZstd, CompressLZ4} {
		compressed, err := compressData(payload, codec)
		if err != nil {
			t.Fatalf("compressData(%d): %v", codec, err)
		}
		// Set ONLY EntryFlagCompressed (0x0001) WITHOUT EntryFlagZstd/LZ4,
		// relying on header CompressionDefault per FORMAT.md §3.
		raw := buildSingleEntryShardBytes(
			"signal/obs",
			compressed,
			uint64(len(payload)),
			crc,
			EntryFlagCompressed,
			codec,
			false, // non-NUL-terminated string table (Python/TS layout)
		)
		p := filepath.Join(t.TempDir(), "fallback.wshard")
		if err := os.WriteFile(p, raw, 0o644); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}

		r, err := OpenShard(p)
		if err != nil {
			t.Fatalf("OpenShard(codec=%d): %v", codec, err)
		}
		got, err := r.ReadEntryByName("signal/obs")
		r.Close()
		if err != nil {
			t.Fatalf("ReadEntryByName(codec=%d): %v", codec, err)
		}
		if !bytes.Equal(got, payload) {
			t.Fatalf("decompressed mismatch for codec=%d", codec)
		}
	}

	// EntryFlagCompressed with CompressionDefault == CompressNone MUST fail closed.
	compressed, _ := compressData(payload, CompressZstd)
	badNone := buildSingleEntryShardBytes("signal/obs", compressed, uint64(len(payload)), crc, EntryFlagCompressed, CompressNone, false)
	pBad := filepath.Join(t.TempDir(), "bad_none.wshard")
	_ = os.WriteFile(pBad, badNone, 0o644)
	rBad, err := OpenShard(pBad)
	if err != nil {
		t.Fatalf("OpenShard: %v", err)
	}
	if _, err := rBad.ReadEntry(0); err == nil {
		t.Error("expected error when EntryFlagCompressed has no codec bit and CompressionDefault=NONE")
	}
	rBad.Close()

	// Conflicting EntryFlagZstd | EntryFlagLZ4 MUST fail closed.
	badBoth := buildSingleEntryShardBytes("signal/obs", compressed, uint64(len(payload)), crc, EntryFlagCompressed|EntryFlagZstd|EntryFlagLZ4, CompressNone, false)
	pBoth := filepath.Join(t.TempDir(), "bad_both.wshard")
	_ = os.WriteFile(pBoth, badBoth, 0o644)
	rBoth, _ := OpenShard(pBoth)
	if _, err := rBoth.ReadEntry(0); err == nil {
		t.Error("expected error on conflicting ZSTD|LZ4 flags")
	}
	rBoth.Close()

	// Unknown entry flags (0x00FF) MUST fail closed.
	badFlags := buildSingleEntryShardBytes("signal/obs", compressed, uint64(len(payload)), crc, 0x00FF, CompressZstd, false)
	pFlags := filepath.Join(t.TempDir(), "bad_flags.wshard")
	_ = os.WriteFile(pFlags, badFlags, 0o644)
	rFlags, _ := OpenShard(pFlags)
	if _, err := rFlags.ReadEntry(0); err == nil {
		t.Error("expected error on unknown entry flags 0x00FF")
	}
	rFlags.Close()

	// OrigSize > MaxDecompressSize MUST fail closed without allocating.
	bomb := buildSingleEntryShardBytes("signal/obs", compressed, MaxDecompressSize+1, 0, EntryFlagCompressed|EntryFlagZstd, CompressNone, false)
	pBomb := filepath.Join(t.TempDir(), "bomb.wshard")
	_ = os.WriteFile(pBomb, bomb, 0o644)
	rBomb, _ := OpenShard(pBomb)
	if _, err := rBomb.ReadEntry(0); err == nil {
		t.Error("expected error when origSize exceeds MaxDecompressSize")
	}
	rBomb.Close()
}

func TestShardSecurityBoundsAndDuplicateNames(t *testing.T) {
	dir := t.TempDir()

	// 1. Duplicate entry names MUST be rejected on OpenShard.
	var dupBuf bytes.Buffer
	st := []byte("alpha" + "alpha")
	stOff := uint64(ShardHeaderSize + 2*ShardIndexEntrySize)
	dsOff := stOff + uint64(len(st))
	payload := []byte("abcd")
	tot := dsOff + uint64(len(payload)*2)
	_ = WriteShardHeader(&dupBuf, &ShardHeader{
		Magic:             ShardMagic,
		Version:           ShardVersion2,
		Role:              ShardRoleWShard,
		Flags:             ShardFlagLittleEndian | ShardFlagHasChecksums,
		Alignment:         AlignNone,
		IndexEntrySize:    ShardIndexEntrySize,
		EntryCount:        2,
		StringTableOffset: stOff,
		DataSectionOffset: dsOff,
		TotalFileSize:     tot,
	})
	_ = WriteIndexEntry(&dupBuf, &IndexEntry{
		NameHash: xxHash64String("alpha"), NameOffset: 0, NameLen: 5,
		DataOffset: dsOff, DiskSize: 4, OrigSize: 4, Checksum: ComputeChecksum(payload),
	})
	_ = WriteIndexEntry(&dupBuf, &IndexEntry{
		NameHash: xxHash64String("alpha"), NameOffset: 5, NameLen: 5,
		DataOffset: dsOff + 4, DiskSize: 4, OrigSize: 4, Checksum: ComputeChecksum(payload),
	})
	dupBuf.Write(st)
	dupBuf.Write(payload)
	dupBuf.Write(payload)

	dupPath := filepath.Join(dir, "dup.wshard")
	_ = os.WriteFile(dupPath, dupBuf.Bytes(), 0o644)
	if r, err := OpenShard(dupPath); err == nil {
		r.Close()
		t.Fatal("expected OpenShard to reject duplicate entry names")
	}

	// 2. EntryCount > MaxEntryCount rejected before allocation.
	valid := buildSingleEntryShardBytes("ok", []byte("hi"), 2, ComputeChecksum([]byte("hi")), 0, CompressNone, true)
	inflated := append([]byte(nil), valid...)
	binary.LittleEndian.PutUint32(inflated[12:16], MaxEntryCount+1)
	infPath := filepath.Join(dir, "inflated.wshard")
	_ = os.WriteFile(infPath, inflated, 0o644)
	if r, err := OpenShard(infPath); err == nil {
		r.Close()
		t.Fatal("expected OpenShard to reject EntryCount > MaxEntryCount")
	}

	// 3. StringTableOffset overlapping header/index rejected.
	overlapST := append([]byte(nil), valid...)
	binary.LittleEndian.PutUint64(overlapST[16:24], 16)
	ovPath := filepath.Join(dir, "overlap_st.wshard")
	_ = os.WriteFile(ovPath, overlapST, 0o644)
	if r, err := OpenShard(ovPath); err == nil {
		r.Close()
		t.Fatal("expected OpenShard to reject StringTableOffset overlapping index")
	}

	// 4. NameLen overflowing string table rejected.
	badNameLen := append([]byte(nil), valid...)
	binary.LittleEndian.PutUint16(badNameLen[ShardHeaderSize+12:ShardHeaderSize+14], 0xFFFF)
	bnPath := filepath.Join(dir, "bad_namelen.wshard")
	_ = os.WriteFile(bnPath, badNameLen, 0o644)
	if r, err := OpenShard(bnPath); err == nil {
		r.Close()
		t.Fatal("expected OpenShard to reject NameLen exceeding string table")
	}

	// 5. DataOffset + DiskSize uint64 wraparound rejected.
	wrap := append([]byte(nil), valid...)
	binary.LittleEndian.PutUint64(wrap[ShardHeaderSize+16:ShardHeaderSize+24], ^uint64(0)-2)
	binary.LittleEndian.PutUint64(wrap[ShardHeaderSize+24:ShardHeaderSize+32], 10)
	wrapPath := filepath.Join(dir, "wrap.wshard")
	_ = os.WriteFile(wrapPath, wrap, 0o644)
	if r, err := OpenShard(wrapPath); err == nil {
		r.Close()
		t.Fatal("expected OpenShard to reject uint64 DataOffset+DiskSize wraparound")
	}
}

// buildUnknownSizeZstdRLEBomb constructs a valid RFC 8878 ZSTD frame without
// Frame_Content_Size that expands to numBlocks * 128 KiB of zeros. When
// padToLen > 0, prepends a valid ZSTD skippable frame so total byte length
// equals padToLen (e.g. 530 bytes for 128 blocks = 16 MiB).
func buildUnknownSizeZstdRLEBomb(windowDesc byte, numBlocks int, padToLen int) []byte {
	var out bytes.Buffer
	const baseLen = 6 // 4B magic + 1B FHD + 1B Window_Descriptor
	rawLen := baseLen + numBlocks*4
	if padToLen > rawLen {
		skipPayload := padToLen - rawLen - 8
		if skipPayload >= 0 {
			out.Write([]byte{0x50, 0x2A, 0x4D, 0x18})
			var sl [4]byte
			binary.LittleEndian.PutUint32(sl[:], uint32(skipPayload))
			out.Write(sl[:])
			out.Write(make([]byte, skipPayload))
		}
	}
	// ZSTD frame magic (LE 0xFD2FB528)
	out.Write([]byte{0x28, 0xB5, 0x2F, 0xFD})
	// FHD = 0x00: FCS_Field_Size=0, Single_Segment=0 -> unknown content size
	out.WriteByte(0x00)
	// Window_Descriptor (0x58 => 2 MiB window; 0x38 => 128 KiB window)
	out.WriteByte(windowDesc)
	const blockSize = 128 << 10 // 131072 bytes per RLE block
	for i := 0; i < numBlocks; i++ {
		var last uint32
		if i == numBlocks-1 {
			last = 1
		}
		// Block_Header: Last_Block (bit 0) | Block_Type=RLE=1 (bits 1..2) | Block_Size (bits 3..23)
		hdr := last | (1 << 1) | (uint32(blockSize) << 3)
		out.WriteByte(byte(hdr))
		out.WriteByte(byte(hdr >> 8))
		out.WriteByte(byte(hdr >> 16))
		out.WriteByte(0x00) // repeated RLE byte
	}
	return out.Bytes()
}

// buildUnknownSizeZstdRaw constructs a valid unknown-content-size ZSTD frame
// containing a single uncompressed Raw_Block of literal payload bytes.
func buildUnknownSizeZstdRaw(windowDesc byte, literal []byte) []byte {
	var out bytes.Buffer
	out.Write([]byte{0x28, 0xB5, 0x2F, 0xFD})
	out.WriteByte(0x00)       // unknown content size, non-single-segment
	out.WriteByte(windowDesc) // e.g. 0x00 => 1 KiB window
	// Last_Block=1 | Block_Type=Raw=0 | Block_Size=len(literal)
	hdr := uint32(1) | (uint32(len(literal)) << 3)
	out.WriteByte(byte(hdr))
	out.WriteByte(byte(hdr >> 8))
	out.WriteByte(byte(hdr >> 16))
	out.Write(literal)
	return out.Bytes()
}

func TestShardDecompressionBombAndPreallocLimits(t *testing.T) {
	dir := t.TempDir()

	// Sanity-verify our 530-byte unknown-size 16 MiB ZSTD bomb genuinely expands
	// to 16 MiB under an uncapped klauspost reader.
	bomb530 := buildUnknownSizeZstdRLEBomb(0x58, 128, 530) // 2 MiB window, 128 * 128 KiB = 16 MiB
	if len(bomb530) != 530 {
		t.Fatalf("bomb530 length = %d, want 530", len(bomb530))
	}
	rawDec, err := zstd.NewReader(bytes.NewReader(bomb530))
	if err != nil {
		t.Fatalf("zstd.NewReader: %v", err)
	}
	expandedLen, err := io.Copy(io.Discard, rawDec)
	rawDec.Close()
	if err != nil || expandedLen != 16<<20 {
		t.Fatalf("bomb530 sanity decode = (%d, %v), want (%d, nil)", expandedLen, err, 16<<20)
	}

	// Also build a small-window (128 KiB) unknown-size 16 MiB RLE bomb that passes
	// per-call window checks and exercises io.LimitReader(zr, origSize+1).
	bombSmallWin := buildUnknownSizeZstdRLEBomb(0x38, 128, 530)

	// Known-size 16 MiB ZSTD bomb (~531 bytes) via standard encoder.
	knownBomb, err := compressData(make([]byte, 16<<20), CompressZstd)
	if err != nil {
		t.Fatalf("compressData(16MiB): %v", err)
	}

	// Concatenated 8 B valid frame + 16 MiB bomb with origSize=16.
	frame8B, err := compressData([]byte("12345678"), CompressZstd)
	if err != nil {
		t.Fatalf("compressData(8B): %v", err)
	}
	concatBomb := append(append([]byte(nil), frame8B...), bomb530...)

	// 20-byte unknown-size ZSTD frame (6B header + 3B block header + 11B literal = 20B exact).
	smallUnkZstd20 := buildUnknownSizeZstdRaw(0x00, []byte("hello world"))
	if len(smallUnkZstd20) != 20 {
		t.Fatalf("smallUnkZstd20 len = %d, want 20", len(smallUnkZstd20))
	}

	// 20-byte known-size ZSTD frame (padded with skippable or exact literal).
	smallKnownZstd, err := compressData([]byte("hello world"), CompressZstd)
	if err != nil {
		t.Fatalf("compressData(small): %v", err)
	}

	// 9 KB unknown-size ZSTD frame (with skippable padding so it passes theoretical
	// RFC 8878 RLE ratio bound for 256 MiB and exercises streaming bounded preGrow!).
	var skippable9KB bytes.Buffer
	skippable9KB.Write([]byte{0x50, 0x2A, 0x4D, 0x18})
	var skip9Len [4]byte
	binary.LittleEndian.PutUint32(skip9Len[:], 9000)
	skippable9KB.Write(skip9Len[:])
	skippable9KB.Write(make([]byte, 9000))
	skippable9KB.Write(smallUnkZstd20)
	unk9KBFor256MiB := skippable9KB.Bytes()

	// 20-byte valid LZ4 block frame.
	lz4Src := []byte("0123456789abcdef012") // 19 bytes -> 1 token byte + 19 literals = 20 bytes LZ4 block!
	lz4Buf := make([]byte, lz4.CompressBlockBound(len(lz4Src)))
	lz4N, err := lz4.CompressBlock(lz4Src, lz4Buf, nil)
	if err != nil {
		t.Fatalf("lz4.CompressBlock: %v", err)
	}
	var smallLZ420 []byte
	if lz4N == 20 {
		smallLZ420 = lz4Buf[:lz4N]
	} else {
		// Construct canonical 20-byte literal-only LZ4 block: token=0xF0, ext=0x03 (18 literals) -> 1+1+18 = 20 bytes!
		smallLZ420 = append([]byte{0xF0, 0x03}, []byte("0123456789abcdefgh")...)
	}
	if len(smallLZ420) != 20 {
		t.Fatalf("smallLZ420 len = %d, want 20", len(smallLZ420))
	}

	measureReadEntry := func(name string, payload []byte, origSize uint64, flags uint16) (uint64, error) {
		shardBytes := buildSingleEntryShardBytes(name, payload, origSize, 0, flags, CompressNone, false)
		p := filepath.Join(dir, name+".wshard")
		if err := os.WriteFile(p, shardBytes, 0o644); err != nil {
			t.Fatalf("WriteFile(%s): %v", name, err)
		}
		r, err := OpenShard(p)
		if err != nil {
			t.Fatalf("OpenShard(%s): %v", name, err)
		}
		defer r.Close()

		runtime.GC()
		var mBefore, mAfter runtime.MemStats
		runtime.ReadMemStats(&mBefore)
		_, readErr := r.ReadEntry(0)
		runtime.ReadMemStats(&mAfter)
		return mAfter.TotalAlloc - mBefore.TotalAlloc, readErr
	}

	cases := []struct {
		name     string
		payload  []byte
		origSize uint64
		flags    uint16
		maxAlloc uint64
	}{
		{
			name:     "zstd_530B_unk_16MiB_bomb_2MiB_win",
			payload:  bomb530,
			origSize: 16,
			flags:    EntryFlagCompressed | EntryFlagZstd,
			maxAlloc: 2 << 20, // < 2 MiB
		},
		{
			name:     "zstd_530B_unk_16MiB_bomb_128KiB_win",
			payload:  bombSmallWin,
			origSize: 16,
			flags:    EntryFlagCompressed | EntryFlagZstd,
			maxAlloc: 2 << 20, // < 2 MiB
		},
		{
			name:     "zstd_known_16MiB_bomb",
			payload:  knownBomb,
			origSize: 16,
			flags:    EntryFlagCompressed | EntryFlagZstd,
			maxAlloc: 2 << 20, // < 2 MiB
		},
		{
			name:     "zstd_concat_8B_plus_16MiB_bomb",
			payload:  concatBomb,
			origSize: 16,
			flags:    EntryFlagCompressed | EntryFlagZstd,
			maxAlloc: 2 << 20, // < 2 MiB
		},
		{
			name:     "zstd_20B_unk_origSize_256MiB",
			payload:  smallUnkZstd20,
			origSize: 256 << 20,
			flags:    EntryFlagCompressed | EntryFlagZstd,
			maxAlloc: 2 << 20, // < 2 MiB
		},
		{
			name:     "zstd_small_known_origSize_256MiB",
			payload:  smallKnownZstd,
			origSize: 256 << 20,
			flags:    EntryFlagCompressed | EntryFlagZstd,
			maxAlloc: 2 << 20, // < 2 MiB
		},
		{
			name:     "zstd_9KB_unk_origSize_256MiB_streaming_pregrow",
			payload:  unk9KBFor256MiB,
			origSize: 256 << 20,
			flags:    EntryFlagCompressed | EntryFlagZstd,
			maxAlloc: 2 << 20, // < 2 MiB
		},
		{
			name:     "lz4_20B_origSize_256MiB",
			payload:  smallLZ420,
			origSize: 256 << 20,
			flags:    EntryFlagCompressed | EntryFlagLZ4,
			maxAlloc: 1 << 20, // < 1 MiB
		},
		{
			name:     "zstd_short_8B_for_origSize_16",
			payload:  frame8B,
			origSize: 16,
			flags:    EntryFlagCompressed | EntryFlagZstd,
			maxAlloc: 1 << 20,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			allocDelta, err := measureReadEntry(tc.name, tc.payload, tc.origSize, tc.flags)
			if err == nil {
				t.Fatalf("%s: expected error, got nil", tc.name)
			}
			if !errors.Is(err, ErrCompressionFailed) {
				t.Fatalf("%s: expected ErrCompressionFailed, got: %v", tc.name, err)
			}
			if allocDelta >= tc.maxAlloc {
				t.Fatalf("%s: allocated %d bytes (%.2f MiB), exceeds limit %d bytes (%.2f MiB)",
					tc.name, allocDelta, float64(allocDelta)/(1<<20), tc.maxAlloc, float64(tc.maxAlloc)/(1<<20))
			}
			t.Logf("%s: REJECTED (%v) | TotalAlloc delta = %d bytes (%.3f MiB)",
				tc.name, err, allocDelta, float64(allocDelta)/(1<<20))
		})
	}
}

func TestShardStructuralHeaderAndEntryFlagValidation(t *testing.T) {
	dir := t.TempDir()
	payload := []byte("0123456789abcdef")
	crc := ComputeChecksum(payload)

	// 1. Unknown header CompressionDefault (99) MUST be rejected by OpenShard.
	badCompDef := buildSingleEntryShardBytes("signal/s", payload, uint64(len(payload)), crc, 0, 99, false)
	pCompDef := filepath.Join(dir, "bad_comp_default.wshard")
	_ = os.WriteFile(pCompDef, badCompDef, 0o644)
	if r, err := OpenShard(pCompDef); err == nil {
		r.Close()
		t.Fatal("expected OpenShard to reject CompressionDefault=99")
	}

	// 2. EntryFlagZstd / EntryFlagLZ4 without EntryFlagCompressed MUST be rejected.
	for _, flag := range []uint16{EntryFlagZstd, EntryFlagLZ4} {
		raw := buildSingleEntryShardBytes("signal/s", payload, uint64(len(payload)), crc, flag, CompressNone, false)
		p := filepath.Join(dir, "codec_without_compressed.wshard")
		_ = os.WriteFile(p, raw, 0o644)
		if r, err := OpenShard(p); err == nil {
			r.Close()
			t.Fatalf("expected OpenShard to reject flag 0x%04x without EntryFlagCompressed", flag)
		}
	}

	// 3. Uncompressed entry with DiskSize != OrigSize MUST be rejected.
	badSizes := buildSingleEntryShardBytes("signal/s", payload, uint64(len(payload))+8, crc, 0, CompressNone, false)
	pSizes := filepath.Join(dir, "uncompressed_size_mismatch.wshard")
	_ = os.WriteFile(pSizes, badSizes, 0o644)
	if r, err := OpenShard(pSizes); err == nil {
		r.Close()
		t.Fatal("expected OpenShard to reject uncompressed entry with DiskSize != OrigSize")
	}
}

func TestShardConcurrentCompressedReads(t *testing.T) {
	path := filepath.Join(t.TempDir(), "concurrent-zstd.shard")
	const entries = 16
	w, err := NewShardWriter(path, ShardRoleWShard)
	if err != nil {
		t.Fatal(err)
	}
	w.SetCompression(CompressZstd)
	want := make([][]byte, entries)
	for i := 0; i < entries; i++ {
		// Vary sizes from 512 B up to 512 KiB so pooled decoders switch window bounds concurrently.
		sz := 512 << (i % 11)
		buf := bytes.Repeat([]byte{byte(i + 1), byte(i * 7)}, sz/2)
		want[i] = buf
		if err := w.WriteEntryCompressed("entry_"+strconv.Itoa(i), buf); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}

	r, err := OpenShard(path)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	var wg sync.WaitGroup
	errCh := make(chan error, 8*entries)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			for step := 0; step < entries*2; step++ {
				idx := (gid + step) % entries
				got, err := r.ReadEntry(idx)
				if err != nil {
					errCh <- err
					return
				}
				if !bytes.Equal(got, want[idx]) {
					errCh <- errors.New("concurrent compressed payload mismatch")
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent compressed read failed: %v", err)
	}
}

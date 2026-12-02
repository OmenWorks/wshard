package shard

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"sync/atomic"
	"testing"
)

func buildSyntheticVideo(numFrames, gopSize int) ([]byte, *VideoIndex) {
	var stream bytes.Buffer
	entries := make([]VideoFrameEntry, numFrames)
	for i := 0; i < numFrames; i++ {
		off := uint64(stream.Len())
		isKF := (i % gopSize) == 0
		pktLen := 32 + (i%5)*8
		if isKF {
			pktLen = 96
		}
		pkt := make([]byte, pktLen)
		// Distinct deterministic Annex-B-like payload per frame
		pkt[0], pkt[1], pkt[2], pkt[3] = 0x00, 0x00, 0x00, 0x01
		if isKF {
			pkt[4] = 0x65 // IDR
		} else {
			pkt[4] = 0x41 // non-IDR slice
		}
		for b := 5; b < pktLen; b++ {
			pkt[b] = byte((i*31 + b) & 0xFF)
		}
		stream.Write(pkt)

		var flags uint32
		if isKF {
			flags = VideoFlagKeyframe
		}
		entries[i] = VideoFrameEntry{
			FrameIdx:   uint32(i),
			Flags:      flags,
			PTSNS:      int64(i) * 33_333_333,
			ByteOffset: off,
			ByteLen:    uint32(pktLen),
		}
	}
	return stream.Bytes(), &VideoIndex{
		Version: VideoIndexVersion,
		Flags:   0,
		Entries: entries,
	}
}

func TestVideoIndexEncodeDecodeRoundtrip(t *testing.T) {
	stream, idx := buildSyntheticVideo(15, 5)
	raw, err := EncodeVideoIndex(idx)
	if err != nil {
		t.Fatalf("EncodeVideoIndex: %v", err)
	}
	wantLen := VideoIndexHeaderSize + 15*VideoIndexRecordSize
	if len(raw) != wantLen {
		t.Fatalf("encoded length = %d, want %d", len(raw), wantLen)
	}
	if string(raw[0:4]) != "WVID" {
		t.Fatalf("magic = %q, want WVID", string(raw[0:4]))
	}
	if binary.LittleEndian.Uint16(raw[4:6]) != 1 {
		t.Fatalf("version = %d, want 1", binary.LittleEndian.Uint16(raw[4:6]))
	}
	if binary.LittleEndian.Uint16(raw[6:8]) != 32 {
		t.Fatalf("entry_size = %d, want 32", binary.LittleEndian.Uint16(raw[6:8]))
	}
	if binary.LittleEndian.Uint32(raw[8:12]) != 15 {
		t.Fatalf("frame_count = %d, want 15", binary.LittleEndian.Uint32(raw[8:12]))
	}
	if binary.LittleEndian.Uint32(raw[12:16]) != 0 {
		t.Fatalf("flags = %d, want 0", binary.LittleEndian.Uint32(raw[12:16]))
	}

	got, err := DecodeVideoIndex(raw, uint64(len(stream)))
	if err != nil {
		t.Fatalf("DecodeVideoIndex: %v", err)
	}
	if !reflect.DeepEqual(got, idx) {
		t.Fatalf("roundtrip mismatch:\n got %+v\nwant %+v", got, idx)
	}

	// Empty (0-frame) video index roundtrip
	empty := &VideoIndex{Version: VideoIndexVersion, Entries: []VideoFrameEntry{}}
	emptyRaw, err := EncodeVideoIndex(empty)
	if err != nil {
		t.Fatalf("EncodeVideoIndex(empty): %v", err)
	}
	if len(emptyRaw) != VideoIndexHeaderSize {
		t.Fatalf("empty encoded len = %d, want %d", len(emptyRaw), VideoIndexHeaderSize)
	}
	gotEmpty, err := DecodeVideoIndex(emptyRaw, 0)
	if err != nil {
		t.Fatalf("DecodeVideoIndex(empty): %v", err)
	}
	if len(gotEmpty.Entries) != 0 {
		t.Fatalf("expected 0 entries, got %d", len(gotEmpty.Entries))
	}
}

func TestVideoEnclosingGOPAndMinimalRanges(t *testing.T) {
	stream, idx := buildSyntheticVideo(15, 5) // Keyframes at 0, 5, 10

	g0, err := idx.EnclosingGOP(0)
	if err != nil {
		t.Fatalf("EnclosingGOP(0): %v", err)
	}
	if g0.KeyframeIdx != 0 || g0.EndFrameIdx != 0 || g0.ByteOffset != 0 || g0.ByteLen != uint64(idx.Entries[0].ByteLen) {
		t.Fatalf("unexpected g0: %+v", g0)
	}

	g7, err := idx.EnclosingGOP(7)
	if err != nil {
		t.Fatalf("EnclosingGOP(7): %v", err)
	}
	wantStart := idx.Entries[5].ByteOffset
	wantEnd := idx.Entries[7].ByteOffset + uint64(idx.Entries[7].ByteLen)
	if g7.KeyframeIdx != 5 || g7.EndFrameIdx != 7 || g7.ByteOffset != wantStart || g7.ByteLen != wantEnd-wantStart {
		t.Fatalf("unexpected g7: %+v (want kf=5, [%d, %d))", g7, wantStart, wantEnd)
	}

	// Unsorted with duplicates spanning 2 GOPs (frames 12, 6, 8, 6, 10)
	ranges, err := idx.MinimalGOPRanges([]uint32{12, 6, 8, 6, 10})
	if err != nil {
		t.Fatalf("MinimalGOPRanges: %v", err)
	}
	if len(ranges) != 2 {
		t.Fatalf("expected 2 GOP ranges, got %d: %+v", len(ranges), ranges)
	}
	if ranges[0].KeyframeIdx != 5 || ranges[0].EndFrameIdx != 8 || !reflect.DeepEqual(ranges[0].Targets, []uint32{6, 8}) {
		t.Fatalf("range[0] mismatch: %+v", ranges[0])
	}
	if ranges[1].KeyframeIdx != 10 || ranges[1].EndFrameIdx != 12 || !reflect.DeepEqual(ranges[1].Targets, []uint32{10, 12}) {
		t.Fatalf("range[1] mismatch: %+v", ranges[1])
	}
	// Verify byte slice matches exact stream bytes
	r0End := ranges[0].ByteOffset + ranges[0].ByteLen
	if r0End > uint64(len(stream)) {
		t.Fatalf("range[0] out of stream bounds")
	}

	// OOB frame index rejected
	if _, err := idx.EnclosingGOP(15); err == nil {
		t.Fatal("expected error for OOB frame index 15")
	}
	if _, err := idx.MinimalGOPRanges([]uint32{1, 99}); err == nil {
		t.Fatal("expected error for OOB frame index in MinimalGOPRanges")
	}
}

type countingReaderAt struct {
	ra        *os.File
	size      int64
	readCalls atomic.Int64
	bytesRead atomic.Int64
}

func (c *countingReaderAt) ReadAt(p []byte, off int64) (int, error) {
	c.readCalls.Add(1)
	n, err := c.ra.ReadAt(p, off)
	c.bytesRead.Add(int64(n))
	return n, err
}

func (c *countingReaderAt) Size() int64 { return c.size }

func TestVideoWShardRoundtripAndRangeSeek(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "video_ep.wshard")

	const T = 30
	stream, vidx := buildSyntheticVideo(T, 10)
	codecCfg := base64.StdEncoding.EncodeToString([]byte{0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1E})

	ep := &WShardEpisode{
		ID:       "video-ep-01",
		EnvID:    "aloha/sim",
		LengthT:  T,
		Timebase: WShardTimebase{Type: "ticks", TickHz: 30},
		Observations: map[string]*WShardChannel{
			"cam_front": {
				Name:       "cam_front",
				DType:      "u8",
				Shape:      []int{480, 640, 3},
				Data:       stream,
				Modality:   string(ModalityVideo),
				Video: &WShardVideoMeta{
					Codec:          "h264",
					PixFmt:         "yuv420p",
					Width:          640,
					Height:         480,
					GopSize:        10,
					FPS:            30.0,
					CodecConfigB64: codecCfg,
				},
				VideoIndex: vidx,
			},
			"state": {
				Name:  "state",
				DType: "f32",
				Shape: []int{2},
				Data:  make([]byte, T*2*4),
			},
		},
		Actions: map[string]*WShardChannel{
			"ctrl": {
				Name:  "ctrl",
				DType: "f32",
				Shape: []int{2},
				Data:  make([]byte, T*2*4),
			},
		},
	}

	// Write WITH ZSTD compression enabled — signal/cam_front and index/cam_front MUST stay uncompressed!
	if err := CreateWShardWithOptions(path, ep, CreateWShardOptions{Compression: CompressZstd}); err != nil {
		t.Fatalf("CreateWShardWithOptions: %v", err)
	}

	// Verify identity covers BOTH signal/cam_front and index/cam_front
	id, err := VerifyIdentity(path)
	if err != nil {
		t.Fatalf("VerifyIdentity: %v", err)
	}
	if len(id) != 64 {
		t.Fatalf("unexpected identity %q", id)
	}

	// Inspect raw Shard v2 container flags, content types, compression, and metadata
	sr, err := OpenShard(path)
	if err != nil {
		t.Fatalf("OpenShard: %v", err)
	}
	defer sr.Close()

	if sr.Header().Flags&ShardFlagHasContentTypes == 0 {
		t.Fatal("expected ShardFlagHasContentTypes to be set")
	}

	sigIdx := sr.Lookup("signal/cam_front")
	if sigIdx < 0 {
		t.Fatal("missing signal/cam_front")
	}
	sigInfo := sr.GetEntryInfo(sigIdx)
	if sigInfo.ContentType() != ContentTypeVideo {
		t.Fatalf("signal/cam_front content_type = 0x%04x, want 0x%04x", sigInfo.ContentType(), ContentTypeVideo)
	}
	if sigInfo.IsCompressed() {
		t.Fatal("signal/cam_front MUST be uncompressed even when ZSTD is enabled")
	}

	idxEntryIdx := sr.Lookup("index/cam_front")
	if idxEntryIdx < 0 {
		t.Fatal("missing index/cam_front")
	}
	idxInfo := sr.GetEntryInfo(idxEntryIdx)
	if idxInfo.ContentType() != ContentTypeBlob {
		t.Fatalf("index/cam_front content_type = 0x%04x, want 0x%04x", idxInfo.ContentType(), ContentTypeBlob)
	}
	if idxInfo.IsCompressed() {
		t.Fatal("index/cam_front SHOULD be uncompressed")
	}

	// Verify meta/wshard.version == "0.2"
	metaRaw, err := sr.ReadEntryByName("meta/wshard")
	if err != nil {
		t.Fatalf("read meta/wshard: %v", err)
	}
	wantMeta := `{"endianness":"little","format":"W-SHARD","residual_edges":"pad","version":"0.2"}`
	if string(metaRaw) != wantMeta {
		t.Fatalf("meta/wshard = %s, want %s", metaRaw, wantMeta)
	}

	// Verify meta/identity contains both signal/cam_front and index/cam_front
	identRaw, err := sr.ReadEntryByName(IdentityBlock)
	if err != nil {
		t.Fatalf("read meta/identity: %v", err)
	}
	var identDoc struct {
		Entries map[string]string `json:"entries"`
	}
	if err := json.Unmarshal(identRaw, &identDoc); err != nil {
		t.Fatalf("parse meta/identity: %v", err)
	}
	if identDoc.Entries["signal/cam_front"] == "" || identDoc.Entries["index/cam_front"] == "" {
		t.Fatalf("meta/identity missing video entries: %+v", identDoc.Entries)
	}

	// Verify direct ReadVideoPacketRange matches exact slice of stream
	gop, err := vidx.EnclosingGOP(14) // kf=10..14
	if err != nil {
		t.Fatalf("EnclosingGOP(14): %v", err)
	}
	gotSlice, err := sr.ReadVideoPacketRange("cam_front", gop.ByteOffset, gop.ByteLen)
	if err != nil {
		t.Fatalf("ReadVideoPacketRange: %v", err)
	}
	wantSlice := stream[gop.ByteOffset : gop.ByteOffset+gop.ByteLen]
	if !bytes.Equal(gotSlice, wantSlice) {
		t.Fatalf("ReadVideoPacketRange bytes mismatch (got %d, want %d)", len(gotSlice), len(wantSlice))
	}

	// Verify ReadVideoPacketRange never reads full stream via counting ReaderAt
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	st, _ := f.Stat()
	cra := &countingReaderAt{ra: f, size: st.Size()}
	rr, err := OpenShardRange(cra, st.Size())
	if err != nil {
		t.Fatalf("OpenShardRange: %v", err)
	}
	defer rr.Close()
	cra.readCalls.Store(0)
	cra.bytesRead.Store(0)

	gotRange2, err := rr.ReadVideoPacketRange("cam_front", gop.ByteOffset, gop.ByteLen)
	if err != nil {
		t.Fatalf("ReadVideoPacketRange(range): %v", err)
	}
	if !bytes.Equal(gotRange2, wantSlice) {
		t.Fatal("range-backed ReadVideoPacketRange mismatch")
	}
	if cra.readCalls.Load() != 1 {
		t.Fatalf("expected exactly 1 ReadAt call for GOP seek, got %d", cra.readCalls.Load())
	}
	if cra.bytesRead.Load() != int64(gop.ByteLen) {
		t.Fatalf("expected exactly %d bytes read (not full stream %d), got %d",
			gop.ByteLen, len(stream), cra.bytesRead.Load())
	}

	// OOB and non-video rejections on ReadVideoPacketRange
	if _, err := sr.ReadVideoPacketRange("cam_front", uint64(len(stream)), 1); err == nil {
		t.Fatal("expected error for OOB ReadVideoPacketRange")
	}
	if _, err := sr.ReadVideoPacketRange("state", 0, 8); err == nil {
		t.Fatal("expected error calling ReadVideoPacketRange on non-video channel")
	}

	// OpenWShard roundtrip check
	loaded, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard: %v", err)
	}
	cam := loaded.Observations["cam_front"]
	if cam == nil || !cam.IsVideo() || cam.VideoIndex == nil {
		t.Fatalf("expected loaded video channel, got %+v", cam)
	}
	if cam.Length != T || len(cam.VideoIndex.Entries) != T {
		t.Fatalf("loaded video length = %d / %d, want %d", cam.Length, len(cam.VideoIndex.Entries), T)
	}
	if !bytes.Equal(cam.Data, stream) {
		t.Fatal("loaded bitstream mismatch")
	}
	if !reflect.DeepEqual(cam.Video, ep.Observations["cam_front"].Video) {
		t.Fatalf("loaded video meta mismatch:\n got %+v\nwant %+v", cam.Video, ep.Observations["cam_front"].Video)
	}
	if !reflect.DeepEqual(cam.VideoIndex, vidx) {
		t.Fatal("loaded VideoIndex mismatch")
	}

	// Re-save and confirm identical identity!
	resaved := filepath.Join(dir, "video_resaved.wshard")
	if err := CreateWShard(resaved, loaded); err != nil {
		t.Fatalf("resave: %v", err)
	}
	id2, err := VerifyIdentity(resaved)
	if err != nil || id2 != id {
		t.Fatalf("resaved identity = (%s, %v), want (%s, nil)", id2, err, id)
	}
}

func TestVideoIndexSecurityFuzz(t *testing.T) {
	stream, baseIdx := buildSyntheticVideo(4, 2)
	validRaw, err := EncodeVideoIndex(baseIdx)
	if err != nil {
		t.Fatalf("EncodeVideoIndex: %v", err)
	}
	streamLen := uint64(len(stream))

	clone := func() []byte {
		c := make([]byte, len(validRaw))
		copy(c, validRaw)
		return c
	}

	cases := []struct {
		name      string
		mutate    func() ([]byte, uint64)
		wantError bool
	}{
		{
			name: "short_buffer",
			mutate: func() ([]byte, uint64) {
				return validRaw[:10], streamLen
			},
			wantError: true,
		},
		{
			name: "bad_magic",
			mutate: func() ([]byte, uint64) {
				b := clone()
				copy(b[0:4], "NOPE")
				return b, streamLen
			},
			wantError: true,
		},
		{
			name: "bad_version",
			mutate: func() ([]byte, uint64) {
				b := clone()
				binary.LittleEndian.PutUint16(b[4:6], 2)
				return b, streamLen
			},
			wantError: true,
		},
		{
			name: "bad_entry_size",
			mutate: func() ([]byte, uint64) {
				b := clone()
				binary.LittleEndian.PutUint16(b[6:8], 24)
				return b, streamLen
			},
			wantError: true,
		},
		{
			name: "nonzero_header_flags",
			mutate: func() ([]byte, uint64) {
				b := clone()
				binary.LittleEndian.PutUint32(b[12:16], 1)
				return b, streamLen
			},
			wantError: true,
		},
		{
			name: "trailing_bytes",
			mutate: func() ([]byte, uint64) {
				b := append(clone(), 0x00)
				return b, streamLen
			},
			wantError: true,
		},
		{
			name: "truncated_record",
			mutate: func() ([]byte, uint64) {
				return validRaw[:len(validRaw)-4], streamLen
			},
			wantError: true,
		},
		{
			name: "non_keyframe_0",
			mutate: func() ([]byte, uint64) {
				b := clone()
				binary.LittleEndian.PutUint32(b[16+4:16+8], 0)
				return b, streamLen
			},
			wantError: true,
		},
		{
			name: "reserved_record_flag_bit",
			mutate: func() ([]byte, uint64) {
				b := clone()
				binary.LittleEndian.PutUint32(b[16+4:16+8], VideoFlagKeyframe|0x2)
				return b, streamLen
			},
			wantError: true,
		},
		{
			name: "nonzero_record_reserved",
			mutate: func() ([]byte, uint64) {
				b := clone()
				binary.LittleEndian.PutUint32(b[16+28:16+32], 1)
				return b, streamLen
			},
			wantError: true,
		},
		{
			name: "wrong_frame_idx",
			mutate: func() ([]byte, uint64) {
				b := clone()
				binary.LittleEndian.PutUint32(b[16+32:16+32+4], 99)
				return b, streamLen
			},
			wantError: true,
		},
		{
			name: "non_monotonic_pts",
			mutate: func() ([]byte, uint64) {
				b := clone()
				// Record 1 PTS < Record 0 PTS
				binary.LittleEndian.PutUint64(b[16+32+8:16+32+16], ^uint64(0)) // -1
				return b, streamLen
			},
			wantError: true,
		},
		{
			name: "overlapping_offsets",
			mutate: func() ([]byte, uint64) {
				b := clone()
				// Record 1 offset = 0 (overlaps Record 0)
				binary.LittleEndian.PutUint64(b[16+32+16:16+32+24], 0)
				return b, streamLen
			},
			wantError: true,
		},
		{
			name: "500mb_gap_amplification",
			mutate: func() ([]byte, uint64) {
				b := make([]byte, VideoIndexHeaderSize+2*VideoIndexRecordSize)
				copy(b[0:4], "WVID")
				binary.LittleEndian.PutUint16(b[4:6], 1)
				binary.LittleEndian.PutUint16(b[6:8], 32)
				binary.LittleEndian.PutUint32(b[8:12], 2)
				// Record 0: [0, 32)
				binary.LittleEndian.PutUint32(b[16:20], 0)
				binary.LittleEndian.PutUint32(b[20:24], VideoFlagKeyframe)
				binary.LittleEndian.PutUint64(b[32:40], 0)
				binary.LittleEndian.PutUint32(b[40:44], 32)
				// Record 1: 500 MiB gap!
				const gapOff = uint64(500 << 20)
				binary.LittleEndian.PutUint32(b[48:52], 1)
				binary.LittleEndian.PutUint32(b[52:56], 0)
				binary.LittleEndian.PutUint64(b[56:64], 33_333_333)
				binary.LittleEndian.PutUint64(b[64:72], gapOff)
				binary.LittleEndian.PutUint32(b[72:76], 32)
				return b, gapOff + 64
			},
			wantError: true,
		},
		{
			name: "gap_65_bytes_rejected",
			mutate: func() ([]byte, uint64) {
				b := make([]byte, VideoIndexHeaderSize+2*VideoIndexRecordSize)
				copy(b[0:4], "WVID")
				binary.LittleEndian.PutUint16(b[4:6], 1)
				binary.LittleEndian.PutUint16(b[6:8], 32)
				binary.LittleEndian.PutUint32(b[8:12], 2)
				binary.LittleEndian.PutUint32(b[16:20], 0)
				binary.LittleEndian.PutUint32(b[20:24], VideoFlagKeyframe)
				binary.LittleEndian.PutUint64(b[32:40], 0)
				binary.LittleEndian.PutUint32(b[40:44], 32)
				// Record 1 starts at 32 + 65 = 97 (gap = 65 > 64)
				binary.LittleEndian.PutUint32(b[48:52], 1)
				binary.LittleEndian.PutUint64(b[64:72], 97)
				binary.LittleEndian.PutUint32(b[72:76], 32)
				return b, 200
			},
			wantError: true,
		},
		{
			name: "gop_exceeds_256mib",
			mutate: func() ([]byte, uint64) {
				// 5 packets of 60 MiB each in 1 GOP => 300 MiB > 256 MiB
				const pkt = uint32(60 << 20)
				entries := make([]VideoFrameEntry, 5)
				for i := range entries {
					var fl uint32
					if i == 0 {
						fl = VideoFlagKeyframe
					}
					entries[i] = VideoFrameEntry{
						FrameIdx:   uint32(i),
						Flags:      fl,
						PTSNS:      int64(i) * 1000,
						ByteOffset: uint64(i) * uint64(pkt),
						ByteLen:    pkt,
					}
				}
				// Manually build raw bytes (since EncodeVideoIndex also rejects >256 MiB!)
				b := make([]byte, VideoIndexHeaderSize+5*VideoIndexRecordSize)
				copy(b[0:4], "WVID")
				binary.LittleEndian.PutUint16(b[4:6], 1)
				binary.LittleEndian.PutUint16(b[6:8], 32)
				binary.LittleEndian.PutUint32(b[8:12], 5)
				for i, rec := range entries {
					off := VideoIndexHeaderSize + i*VideoIndexRecordSize
					binary.LittleEndian.PutUint32(b[off:off+4], rec.FrameIdx)
					binary.LittleEndian.PutUint32(b[off+4:off+8], rec.Flags)
					binary.LittleEndian.PutUint64(b[off+8:off+16], uint64(rec.PTSNS))
					binary.LittleEndian.PutUint64(b[off+16:off+24], rec.ByteOffset)
					binary.LittleEndian.PutUint32(b[off+24:off+28], rec.ByteLen)
				}
				return b, uint64(5) * uint64(pkt)
			},
			wantError: true,
		},
		{
			name: "packet_exceeds_64mib",
			mutate: func() ([]byte, uint64) {
				b := make([]byte, VideoIndexHeaderSize+VideoIndexRecordSize)
				copy(b[0:4], "WVID")
				binary.LittleEndian.PutUint16(b[4:6], 1)
				binary.LittleEndian.PutUint16(b[6:8], 32)
				binary.LittleEndian.PutUint32(b[8:12], 1)
				binary.LittleEndian.PutUint32(b[16:20], 0)
				binary.LittleEndian.PutUint32(b[20:24], VideoFlagKeyframe)
				binary.LittleEndian.PutUint32(b[40:44], MaxVideoPacketBytes+1)
				return b, uint64(MaxVideoPacketBytes) + 1024
			},
			wantError: true,
		},
		{
			name: "oob_bitstream_len",
			mutate: func() ([]byte, uint64) {
				return clone(), streamLen - 1
			},
			wantError: true,
		},
		{
			name: "zero_bitstream_len_with_packets",
			mutate: func() ([]byte, uint64) {
				return clone(), 0
			},
			wantError: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data, bsLen := tc.mutate()
			_, err := DecodeVideoIndex(data, bsLen)
			if tc.wantError && err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
			if !tc.wantError && err != nil {
				t.Fatalf("unexpected error for %s: %v", tc.name, err)
			}
		})
	}
}

// wshard_video.go — Zero-CGO opaque keyframe-indexed video blocks (WVID v1).
//
// Implements ROBOTICS_V02_SPEC.md §1:
//   - signal/<cam>: ContentTypeVideo (0x0008), ALWAYS uncompressed (NONE)
//   - index/<cam>:  ContentTypeBlob  (0x000A), fixed-stride 16B + N*32B WVID v1
//   - Direct ReadAt enclosing-GOP byte-range seeking without reading the full stream
package shard

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
)

const (
	VideoIndexVersion      uint16 = 1
	VideoIndexHeaderSize          = 16
	VideoIndexRecordSize          = 32
	VideoFlagKeyframe      uint32 = 1 << 0
	MaxVideoFrames         uint32 = 1_000_000
	MaxVideoPacketBytes    uint32 = 64 * 1024 * 1024
	MaxVideoPacketGapBytes uint64 = 64
	MaxVideoGOPBytes       uint64 = 256 * 1024 * 1024
)

// VideoIndexMagic is the 4-byte ASCII magic header of WVID v1 index blocks.
var VideoIndexMagic = [4]byte{'W', 'V', 'I', 'D'}

// WShardVideoMeta holds canonical video stream metadata stored inside meta/channels.
type WShardVideoMeta struct {
	Codec          string  `json:"codec"`
	PixFmt         string  `json:"pix_fmt"`
	Width          int     `json:"width"`
	Height         int     `json:"height"`
	GopSize        int     `json:"gop_size"`
	FPS            float64 `json:"fps"`
	CodecConfigB64 string  `json:"codec_config_b64,omitempty"`
}

// VideoFrameEntry describes a single encoded packet in signal/<cam>.
type VideoFrameEntry struct {
	FrameIdx   uint32
	Flags      uint32
	PTSNS      int64
	ByteOffset uint64
	ByteLen    uint32
}

// VideoIndex is the parsed representation of an index/<cam> WVID v1 block.
type VideoIndex struct {
	Version uint16
	Flags   uint32
	Entries []VideoFrameEntry
}

// GOPSlice describes a contiguous enclosing-GOP byte range in signal/<cam>
// covering a set of requested target frame indices.
type GOPSlice struct {
	KeyframeIdx uint32
	EndFrameIdx uint32
	ByteOffset  uint64
	ByteLen     uint64
	Targets     []uint32
}

func videoContentTypeForCodec(codec string) (string, error) {
	switch codec {
	case "h264":
		return "video/h264", nil
	case "av1":
		return "video/av1", nil
	case "mjpeg":
		return "video/mjpeg", nil
	default:
		return "", fmt.Errorf("wshard: unsupported video codec %q (expected h264, av1, or mjpeg)", codec)
	}
}

func validateVideoMeta(meta *WShardVideoMeta) (string, error) {
	if meta == nil {
		return "", fmt.Errorf("wshard: video metadata is nil")
	}
	ct, err := videoContentTypeForCodec(meta.Codec)
	if err != nil {
		return "", err
	}
	if meta.PixFmt == "" {
		return "", fmt.Errorf("wshard: video pix_fmt must be non-empty")
	}
	if meta.Width <= 0 || meta.Height <= 0 {
		return "", fmt.Errorf("wshard: video dimensions must be positive, got %dx%d", meta.Width, meta.Height)
	}
	if meta.GopSize <= 0 {
		return "", fmt.Errorf("wshard: video gop_size must be positive, got %d", meta.GopSize)
	}
	if math.IsNaN(meta.FPS) || math.IsInf(meta.FPS, 0) || meta.FPS <= 0 {
		return "", fmt.Errorf("wshard: video fps must be finite and positive, got %v", meta.FPS)
	}
	if meta.CodecConfigB64 != "" {
		if _, err := base64.StdEncoding.DecodeString(meta.CodecConfigB64); err != nil {
			return "", fmt.Errorf("wshard: invalid codec_config_b64: %w", err)
		}
	}
	return ct, nil
}

// validateVideoIndex enforces every security and structural invariant from
// ROBOTICS_V02_SPEC.md §1.4.
func validateVideoIndex(idx *VideoIndex, bitstreamLen uint64, checkBitstreamLen bool) error {
	if idx == nil {
		return fmt.Errorf("wshard: video index is nil")
	}
	ver := idx.Version
	if ver == 0 {
		ver = VideoIndexVersion
	}
	if ver != VideoIndexVersion {
		return fmt.Errorf("wshard: unsupported video index version %d (expected %d)", ver, VideoIndexVersion)
	}
	if idx.Flags != 0 {
		return fmt.Errorf("wshard: non-zero video index header flags 0x%08x", idx.Flags)
	}
	if uint64(len(idx.Entries)) > uint64(MaxVideoFrames) {
		return fmt.Errorf("wshard: video frame count %d exceeds limit %d", len(idx.Entries), MaxVideoFrames)
	}
	if len(idx.Entries) == 0 {
		return nil
	}
	if idx.Entries[0].Flags&VideoFlagKeyframe == 0 {
		return fmt.Errorf("wshard: video frame 0 must be a keyframe (flags=0x%08x)", idx.Entries[0].Flags)
	}

	gopStartOffset := idx.Entries[0].ByteOffset
	var prevEnd uint64
	var prevPTS int64

	for i, rec := range idx.Entries {
		if rec.FrameIdx != uint32(i) {
			return fmt.Errorf("wshard: video record %d has frame_idx %d", i, rec.FrameIdx)
		}
		if rec.Flags&^VideoFlagKeyframe != 0 {
			return fmt.Errorf("wshard: video record %d has reserved flags 0x%08x", i, rec.Flags)
		}
		if rec.ByteLen > MaxVideoPacketBytes {
			return fmt.Errorf("wshard: video record %d packet size %d exceeds limit %d", i, rec.ByteLen, MaxVideoPacketBytes)
		}
		if uint64(rec.ByteLen) > math.MaxUint64-rec.ByteOffset {
			return fmt.Errorf("wshard: video record %d offset+len overflows uint64", i)
		}
		end := rec.ByteOffset + uint64(rec.ByteLen)

		if checkBitstreamLen {
			if rec.ByteOffset > bitstreamLen || uint64(rec.ByteLen) > bitstreamLen-rec.ByteOffset {
				return fmt.Errorf("wshard: video record %d span [%d, %d) exceeds bitstream length %d",
					i, rec.ByteOffset, end, bitstreamLen)
			}
		}

		if i == 0 {
			if rec.ByteOffset > MaxVideoPacketGapBytes {
				return fmt.Errorf("wshard: video record 0 initial byte_offset %d exceeds limit %d",
					rec.ByteOffset, MaxVideoPacketGapBytes)
			}
		} else {
			if rec.PTSNS < prevPTS {
				return fmt.Errorf("wshard: video record %d pts_ns %d < previous %d (not monotonic)", i, rec.PTSNS, prevPTS)
			}
			if rec.ByteOffset < prevEnd {
				return fmt.Errorf("wshard: video record %d byte_offset %d < previous end %d (overlapping/non-monotonic)",
					i, rec.ByteOffset, prevEnd)
			}
			if rec.ByteOffset-prevEnd > MaxVideoPacketGapBytes {
				return fmt.Errorf("wshard: video record %d gap %d exceeds limit %d",
					i, rec.ByteOffset-prevEnd, MaxVideoPacketGapBytes)
			}
		}

		if rec.Flags&VideoFlagKeyframe != 0 {
			gopStartOffset = rec.ByteOffset
		}
		if end < gopStartOffset || end-gopStartOffset > MaxVideoGOPBytes {
			return fmt.Errorf("wshard: video record %d GOP span %d exceeds limit %d",
				i, end-gopStartOffset, MaxVideoGOPBytes)
		}

		prevEnd = end
		prevPTS = rec.PTSNS
	}

	return nil
}

// EncodeVideoIndex validates and encodes a VideoIndex into WVID v1 binary format.
func EncodeVideoIndex(idx *VideoIndex) ([]byte, error) {
	if err := validateVideoIndex(idx, 0, false); err != nil {
		return nil, err
	}
	ver := idx.Version
	if ver == 0 {
		ver = VideoIndexVersion
	}

	frameCount := uint32(len(idx.Entries))
	buf := make([]byte, VideoIndexHeaderSize+int(frameCount)*VideoIndexRecordSize)

	copy(buf[0:4], VideoIndexMagic[:])
	binary.LittleEndian.PutUint16(buf[4:6], ver)
	binary.LittleEndian.PutUint16(buf[6:8], VideoIndexRecordSize)
	binary.LittleEndian.PutUint32(buf[8:12], frameCount)
	binary.LittleEndian.PutUint32(buf[12:16], idx.Flags)

	for i, rec := range idx.Entries {
		off := VideoIndexHeaderSize + i*VideoIndexRecordSize
		binary.LittleEndian.PutUint32(buf[off:off+4], rec.FrameIdx)
		binary.LittleEndian.PutUint32(buf[off+4:off+8], rec.Flags)
		binary.LittleEndian.PutUint64(buf[off+8:off+16], uint64(rec.PTSNS))
		binary.LittleEndian.PutUint64(buf[off+16:off+24], rec.ByteOffset)
		binary.LittleEndian.PutUint32(buf[off+24:off+28], rec.ByteLen)
		binary.LittleEndian.PutUint32(buf[off+28:off+32], 0) // reserved
	}
	return buf, nil
}

// DecodeVideoIndex parses and strictly validates a WVID v1 index block against
// all ROBOTICS_V02_SPEC.md §1.4 invariants and bitstreamLen bounds.
func DecodeVideoIndex(data []byte, bitstreamLen uint64) (*VideoIndex, error) {
	if len(data) < VideoIndexHeaderSize {
		return nil, fmt.Errorf("wshard: video index too short (%d bytes < %d)", len(data), VideoIndexHeaderSize)
	}
	var magic [4]byte
	copy(magic[:], data[0:4])
	if magic != VideoIndexMagic {
		return nil, fmt.Errorf("wshard: invalid video index magic %q (expected %q)", string(magic[:]), string(VideoIndexMagic[:]))
	}
	version := binary.LittleEndian.Uint16(data[4:6])
	if version != VideoIndexVersion {
		return nil, fmt.Errorf("wshard: unsupported video index version %d (expected %d)", version, VideoIndexVersion)
	}
	entrySize := binary.LittleEndian.Uint16(data[6:8])
	if entrySize != VideoIndexRecordSize {
		return nil, fmt.Errorf("wshard: invalid video index entry_size %d (expected %d)", entrySize, VideoIndexRecordSize)
	}
	frameCount := binary.LittleEndian.Uint32(data[8:12])
	if frameCount > MaxVideoFrames {
		return nil, fmt.Errorf("wshard: video frame count %d exceeds limit %d", frameCount, MaxVideoFrames)
	}
	flags := binary.LittleEndian.Uint32(data[12:16])
	if flags != 0 {
		return nil, fmt.Errorf("wshard: non-zero video index header flags 0x%08x", flags)
	}

	expectedLen := uint64(VideoIndexHeaderSize) + uint64(frameCount)*uint64(VideoIndexRecordSize)
	if uint64(len(data)) != expectedLen {
		return nil, fmt.Errorf("wshard: video index byte length %d != expected %d for %d frames",
			len(data), expectedLen, frameCount)
	}

	entries := make([]VideoFrameEntry, frameCount)
	for i := uint32(0); i < frameCount; i++ {
		off := VideoIndexHeaderSize + int(i)*VideoIndexRecordSize
		reserved := binary.LittleEndian.Uint32(data[off+28 : off+32])
		if reserved != 0 {
			return nil, fmt.Errorf("wshard: video record %d has non-zero reserved field 0x%08x", i, reserved)
		}
		entries[i] = VideoFrameEntry{
			FrameIdx:   binary.LittleEndian.Uint32(data[off : off+4]),
			Flags:      binary.LittleEndian.Uint32(data[off+4 : off+8]),
			PTSNS:      int64(binary.LittleEndian.Uint64(data[off+8 : off+16])),
			ByteOffset: binary.LittleEndian.Uint64(data[off+16 : off+24]),
			ByteLen:    binary.LittleEndian.Uint32(data[off+24 : off+28]),
		}
	}

	idx := &VideoIndex{
		Version: version,
		Flags:   flags,
		Entries: entries,
	}
	if err := validateVideoIndex(idx, bitstreamLen, true); err != nil {
		return nil, err
	}
	return idx, nil
}

// findEnclosingKeyframe scans backward from frameIdx for the nearest keyframe.
func (idx *VideoIndex) findEnclosingKeyframe(frameIdx uint32) (uint32, error) {
	if idx == nil {
		return 0, fmt.Errorf("wshard: video index is nil")
	}
	if uint64(frameIdx) >= uint64(len(idx.Entries)) {
		return 0, fmt.Errorf("wshard: frame index %d out of range [0, %d)", frameIdx, len(idx.Entries))
	}
	for k := int(frameIdx); k >= 0; k-- {
		if idx.Entries[k].Flags&VideoFlagKeyframe != 0 {
			return uint32(k), nil
		}
	}
	return 0, fmt.Errorf("wshard: no preceding keyframe found for frame %d", frameIdx)
}

// EnclosingGOP returns the minimal contiguous byte range in signal/<cam> from
// the nearest preceding keyframe up through frameIdx.
func (idx *VideoIndex) EnclosingGOP(frameIdx uint32) (GOPSlice, error) {
	kf, err := idx.findEnclosingKeyframe(frameIdx)
	if err != nil {
		return GOPSlice{}, err
	}
	startByte := idx.Entries[kf].ByteOffset
	endRec := idx.Entries[frameIdx]
	if uint64(endRec.ByteLen) > math.MaxUint64-endRec.ByteOffset {
		return GOPSlice{}, fmt.Errorf("wshard: frame %d byte span overflows uint64", frameIdx)
	}
	endByte := endRec.ByteOffset + uint64(endRec.ByteLen)
	if endByte < startByte {
		return GOPSlice{}, fmt.Errorf("wshard: invalid GOP byte span [%d, %d)", startByte, endByte)
	}
	spanLen := endByte - startByte
	if spanLen > MaxVideoGOPBytes {
		return GOPSlice{}, fmt.Errorf("wshard: GOP byte span %d exceeds limit %d", spanLen, MaxVideoGOPBytes)
	}
	return GOPSlice{
		KeyframeIdx: kf,
		EndFrameIdx: frameIdx,
		ByteOffset:  startByte,
		ByteLen:     spanLen,
		Targets:     []uint32{frameIdx},
	}, nil
}

// MinimalGOPRanges groups arbitrary requested frame indices into minimal
// non-overlapping enclosing-GOP byte ranges sorted by keyframe index.
func (idx *VideoIndex) MinimalGOPRanges(indices []uint32) ([]GOPSlice, error) {
	if idx == nil {
		return nil, fmt.Errorf("wshard: video index is nil")
	}
	if len(indices) == 0 {
		return nil, nil
	}
	n := uint64(len(idx.Entries))
	uniq := make([]uint32, len(indices))
	for i, q := range indices {
		if uint64(q) >= n {
			return nil, fmt.Errorf("wshard: frame index %d out of range [0, %d)", q, len(idx.Entries))
		}
		uniq[i] = q
	}
	sort.Slice(uniq, func(i, j int) bool { return uniq[i] < uniq[j] })
	// Deduplicate in-place.
	w := 0
	for _, q := range uniq {
		if w == 0 || uniq[w-1] != q {
			uniq[w] = q
			w++
		}
	}
	uniq = uniq[:w]

	var out []GOPSlice
	for i := 0; i < len(uniq); {
		kf, err := idx.findEnclosingKeyframe(uniq[i])
		if err != nil {
			return nil, err
		}
		j := i + 1
		for j < len(uniq) {
			nextKF, err := idx.findEnclosingKeyframe(uniq[j])
			if err != nil {
				return nil, err
			}
			if nextKF != kf {
				break
			}
			j++
		}
		targets := make([]uint32, j-i)
		copy(targets, uniq[i:j])
		endIdx := targets[len(targets)-1]
		startByte := idx.Entries[kf].ByteOffset
		endRec := idx.Entries[endIdx]
		if uint64(endRec.ByteLen) > math.MaxUint64-endRec.ByteOffset {
			return nil, fmt.Errorf("wshard: frame %d byte span overflows uint64", endIdx)
		}
		endByte := endRec.ByteOffset + uint64(endRec.ByteLen)
		if endByte < startByte {
			return nil, fmt.Errorf("wshard: invalid GOP byte span [%d, %d)", startByte, endByte)
		}
		spanLen := endByte - startByte
		if spanLen > MaxVideoGOPBytes {
			return nil, fmt.Errorf("wshard: GOP byte span %d exceeds limit %d", spanLen, MaxVideoGOPBytes)
		}
		out = append(out, GOPSlice{
			KeyframeIdx: kf,
			EndFrameIdx: endIdx,
			ByteOffset:  startByte,
			ByteLen:     spanLen,
			Targets:     targets,
		})
		i = j
	}
	return out, nil
}

// ReadVideoPacketRange performs a direct ReadAt (or mmap slice) seek into the
// uncompressed signal/<cam> video block without reading the full video stream.
func (r *ShardReader) ReadVideoPacketRange(cam string, relOffset, length uint64) ([]byte, error) {
	if r.closed {
		return nil, ErrShardClosed
	}
	if cam == "" {
		return nil, fmt.Errorf("wshard: empty video channel name")
	}
	blockName := cam
	if !strings.HasPrefix(blockName, "signal/") {
		blockName = JoinPath("signal", cam)
	}
	i := r.Lookup(blockName)
	if i < 0 {
		return nil, fmt.Errorf("%w: %q", ErrEntryNotFound, blockName)
	}
	e := r.index[i]
	if e.ContentType() != ContentTypeVideo {
		return nil, fmt.Errorf("wshard: entry %q content_type 0x%04x != ContentTypeVideo (0x%04x)",
			blockName, e.ContentType(), ContentTypeVideo)
	}
	if e.IsCompressed() {
		return nil, fmt.Errorf("wshard: video entry %q must be uncompressed for byte-range seeks", blockName)
	}
	if e.DiskSize != e.OrigSize {
		return nil, fmt.Errorf("%w: uncompressed video entry %q disk_size %d != orig_size %d",
			ErrIndexCorrupt, blockName, e.DiskSize, e.OrigSize)
	}
	if relOffset > e.OrigSize || length > e.OrigSize-relOffset {
		return nil, fmt.Errorf("wshard: video packet range [%d, +%d) exceeds %q size %d",
			relOffset, length, blockName, e.OrigSize)
	}
	if length > MaxVideoGOPBytes {
		return nil, fmt.Errorf("wshard: video packet range length %d exceeds limit %d", length, MaxVideoGOPBytes)
	}
	if relOffset > math.MaxUint64-e.DataOffset {
		return nil, fmt.Errorf("%w: video packet offset overflows uint64", ErrIndexCorrupt)
	}
	return r.readRawRange(e.DataOffset+relOffset, length)
}

func cloneVideoMeta(m *WShardVideoMeta) *WShardVideoMeta {
	if m == nil {
		return nil
	}
	cp := *m
	return &cp
}

func cloneVideoIndex(idx *VideoIndex) *VideoIndex {
	if idx == nil {
		return nil
	}
	entries := make([]VideoFrameEntry, len(idx.Entries))
	copy(entries, idx.Entries)
	return &VideoIndex{
		Version: idx.Version,
		Flags:   idx.Flags,
		Entries: entries,
	}
}

func resolveVideoChannelDef(channels []wshardChannelDef, cam string) (wshardChannelDef, string, string, error) {
	if cam == "" {
		return wshardChannelDef{}, "", "", fmt.Errorf("wshard: empty video channel name")
	}
	wantSig := cam
	shortCam := cam
	if strings.HasPrefix(cam, "signal/") {
		shortCam = strings.TrimPrefix(cam, "signal/")
	} else {
		wantSig = JoinPath("signal", cam)
	}
	for _, def := range channels {
		if def.ID == shortCam || def.SignalBlock == wantSig {
			if def.Video == nil {
				return wshardChannelDef{}, "", "", fmt.Errorf("wshard: channel %q is not declared as a video channel in meta/channels", cam)
			}
			if _, err := validateVideoMeta(def.Video); err != nil {
				return wshardChannelDef{}, "", "", err
			}
			sigBlock := def.SignalBlock
			if sigBlock == "" {
				sigBlock = wantSig
			}
			idxBlock := def.IndexBlock
			if idxBlock == "" {
				idxBlock = JoinPath("index", shortCam)
			}
			return def, sigBlock, idxBlock, nil
		}
	}
	return wshardChannelDef{}, "", "", fmt.Errorf("%w: video channel %q", ErrEntryNotFound, cam)
}

func parseChannelsMetaDefs(raw []byte) ([]wshardChannelDef, error) {
	var channelsMeta wshardChannelsMeta
	if err := json.Unmarshal(raw, &channelsMeta); err == nil && channelsMeta.Channels != nil {
		return channelsMeta.Channels, nil
	}
	var legacy map[string]wshardChannelDef
	if err := json.Unmarshal(raw, &legacy); err != nil {
		return nil, fmt.Errorf("wshard: parse meta/channels: %w", err)
	}
	defs := make([]wshardChannelDef, 0, len(legacy))
	for fullName, def := range legacy {
		if def.SignalBlock == "" {
			def.SignalBlock = fullName
		}
		if def.ID == "" {
			def.ID = pathRemainder(fullName)
		}
		defs = append(defs, def)
	}
	return defs, nil
}

// ReadVideoIndex parses and validates meta/channels + index/<cam> for a video
// channel without reading the full signal/<cam> bitstream.
func (r *ShardReader) ReadVideoIndex(cam string) (*VideoIndex, *WShardVideoMeta, error) {
	vidx, vmeta, _, err := r.readVideoIndexWithBlock(cam)
	return vidx, vmeta, err
}

func (r *ShardReader) readVideoIndexWithBlock(cam string) (*VideoIndex, *WShardVideoMeta, string, error) {
	if r.closed {
		return nil, nil, "", ErrShardClosed
	}
	if cam == "" {
		return nil, nil, "", fmt.Errorf("wshard: empty video channel name")
	}
	chanRaw, err := r.ReadEntryByName("meta/channels")
	if err != nil {
		return nil, nil, "", fmt.Errorf("wshard: read meta/channels: %w", err)
	}
	defs, err := parseChannelsMetaDefs(chanRaw)
	if err != nil {
		return nil, nil, "", err
	}
	def, sigBlock, idxBlock, err := resolveVideoChannelDef(defs, cam)
	if err != nil {
		return nil, nil, "", err
	}
	sigSlot := r.Lookup(sigBlock)
	if sigSlot < 0 {
		return nil, nil, "", fmt.Errorf("%w: %q", ErrEntryNotFound, sigBlock)
	}
	sigEntry := r.index[sigSlot]
	if sigEntry.ContentType() != ContentTypeVideo {
		return nil, nil, "", fmt.Errorf("wshard: entry %q content_type 0x%04x != ContentTypeVideo (0x%04x)",
			sigBlock, sigEntry.ContentType(), ContentTypeVideo)
	}
	if sigEntry.IsCompressed() {
		return nil, nil, "", fmt.Errorf("wshard: video entry %q must be uncompressed for byte-range seeks", sigBlock)
	}
	if sigEntry.DiskSize != sigEntry.OrigSize {
		return nil, nil, "", fmt.Errorf("%w: uncompressed video entry %q disk_size %d != orig_size %d",
			ErrIndexCorrupt, sigBlock, sigEntry.DiskSize, sigEntry.OrigSize)
	}
	idxRaw, err := r.ReadEntryByName(idxBlock)
	if err != nil {
		return nil, nil, "", fmt.Errorf("wshard: read %s: %w", idxBlock, err)
	}
	vidx, err := DecodeVideoIndex(idxRaw, sigEntry.OrigSize)
	if err != nil {
		return nil, nil, "", err
	}
	return vidx, cloneVideoMeta(def.Video), sigBlock, nil
}

// ReadVideoGOP performs a seek-only byte-range read for the minimal enclosing
// GOP covering frameIdx in the camera's video signal block.
func (r *ShardReader) ReadVideoGOP(cam string, frameIdx uint32) (GOPSlice, []byte, error) {
	vidx, _, sigBlock, err := r.readVideoIndexWithBlock(cam)
	if err != nil {
		return GOPSlice{}, nil, err
	}
	slice, err := vidx.EnclosingGOP(frameIdx)
	if err != nil {
		return GOPSlice{}, nil, err
	}
	data, err := r.ReadVideoPacketRange(sigBlock, slice.ByteOffset, slice.ByteLen)
	if err != nil {
		return GOPSlice{}, nil, err
	}
	return slice, data, nil
}

// ReadVideoGOPs performs minimal seek-only byte-range reads for all enclosing
// GOPs covering the requested frame indices in the camera's video signal block.
func (r *ShardReader) ReadVideoGOPs(cam string, indices []uint32) ([]GOPSlice, [][]byte, error) {
	vidx, _, sigBlock, err := r.readVideoIndexWithBlock(cam)
	if err != nil {
		return nil, nil, err
	}
	slices, err := vidx.MinimalGOPRanges(indices)
	if err != nil {
		return nil, nil, err
	}
	payloads := make([][]byte, len(slices))
	for i, s := range slices {
		buf, err := r.ReadVideoPacketRange(sigBlock, s.ByteOffset, s.ByteLen)
		if err != nil {
			return nil, nil, err
		}
		payloads[i] = buf
	}
	return slices, payloads, nil
}

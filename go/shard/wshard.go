// wshard.go - Typed API for WShard (world-model episode) shard files.
//
// A WShard stores a single RL episode: observations, actions, rewards,
// terminations, plus metadata (env, timebase, channel definitions).
//
// Layout inside the shard (all entries are path-separated):
//
//	meta/wshard       - JSON: format/version metadata
//	meta/episode      - JSON: canonical episode metadata (episode_id, length_T, ...)
//	meta/channels     - JSON: {"channels":[...]} canonical channel definitions
//	signal/<name>     - raw bytes for observation channel <name>
//	action/<name>     - raw bytes for action channel <name>
//	reward            - []float32 LE (optional)
//	done              - []uint8 (0/1 booleans, optional)
package shard

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// ============================================================
// Public types
// ============================================================

const (
	// EventSchemaV1 is the canonical schema identifier for event/<name> blocks.
	EventSchemaV1 = "wshard.event.v1"
	// OverlayBlock is the entry name for derived overlay link metadata.
	OverlayBlock = "meta/overlay"
	// OverlaySchemaV1 is the canonical schema identifier for meta/overlay blocks.
	OverlaySchemaV1 = "wshard.overlay.v1"
)

var (
	// ErrOverlayLink is returned when derived overlay identity or parent-link
	// verification fails (fail-closed).
	ErrOverlayLink = errors.New("wshard: overlay link verification failed")
	// ErrOverlayConflict is returned when an overlay collides with an existing
	// channel/lane key and AllowOverride is false.
	ErrOverlayConflict = errors.New("wshard: overlay channel conflict")
)

// WShardEventSegment represents a single labeled interval in an event/<name> track.
// Timestamps are in episode-relative nanoseconds (relative to timebase.epoch_ns_str).
type WShardEventSegment struct {
	StartNS int64          `json:"start_ns"`
	EndNS   int64          `json:"end_ns"`
	Label   string         `json:"label"`
	Meta    map[string]any `json:"meta"`
}

// WShardEventTrack holds a named track of interval/point event segments.
type WShardEventTrack struct {
	Name     string
	Segments []WShardEventSegment
}

// WShardOverlayMeta holds canonical meta/overlay link metadata for a derived overlay shard.
type WShardOverlayMeta struct {
	Schema          string `json:"schema"`            // "wshard.overlay.v1"
	ParentIdentity  string `json:"parent_identity"`   // 64 lowercase hex
	ParentEpisodeID string `json:"parent_episode_id"`
	OverlayKind     string `json:"overlay_kind"`
	AllowOverride   bool   `json:"allow_override"`
}

// WShardEpisode is the top-level structure for a single episode.
type WShardEpisode struct {
	ID                string
	EnvID             string
	LengthT           int
	Timebase          WShardTimebase
	Observations      map[string]*WShardChannel
	Actions           map[string]*WShardChannel
	Rewards           []float32
	Terminations      []bool
	Truncations       []bool                               // optional "truncation" block
	Omens             map[string]map[string]*WShardChannel // [channelID][modelID] → data
	Uncerts           map[string]*WShardChannel            // full block name → data
	Residuals         map[string]*WShardResidual           // channelID → packed bits
	Events            map[string]*WShardEventTrack         // track name → event/<name>
	Ticks             []int32                              // optional explicit tick indices (defaults to 0..LengthT-1)
	TimestampsNS      []int64                              // optional time/timestamps_ns
	ChunkIndex        *int                                 // nil if not chunked
	TotalChunks       *int
	TimestepRange     [2]int
	hasTimestepRange  bool
	Metadata          map[string]any
	Provenance        *WShardProvenance  // nil means the block is not written
	Overlay           *WShardOverlayMeta // non-nil when episode is a derived overlay shard
	OverlayIdentities []string           // in-memory list of merged overlay identities
}

// WShardResidual holds a compact residual encoding for a channel.
type WShardResidual struct {
	ChannelID string
	Type      string // "sign2nddiff"
	Data      []byte
}

// WShardChannel holds a single named signal channel.
type WShardChannel struct {
	Name           string
	DType          string
	Shape          []int
	Data           []byte
	Modality       string           // empty if N/A
	SamplingRateHz *float64         // nil if unset
	ContentType    string           // empty if unset
	Length         int              // optional per-channel length (video frames or async samples)
	TimeBlock      string           // optional "time/<lane>/<ch>"
	TimestampsNS   []int64          // optional per-channel int64 ns timestamps
	Video          *WShardVideoMeta // non-nil for opaque video channels
	VideoIndex     *VideoIndex      // non-nil for opaque video channels
}

// IsVideo reports whether the channel carries an opaque keyframe-indexed video bitstream.
func (c *WShardChannel) IsVideo() bool {
	return c != nil && c.Video != nil
}

// WShardTimebase describes the episode's time axis.
type WShardTimebase struct {
	Type       string  // "ticks" or "timestamps_ns"
	TickHz     float64 // meaningful only when Type == "ticks"
	EpochNSStr string  // optional base-10 Unix epoch origin in nanoseconds
}

// CreateWShardOptions configures CreateWShardWithOptions.
type CreateWShardOptions struct {
	Compression CompressType // CompressNone (default), CompressZstd, or CompressLZ4
	Align       uint8        // 0 uses default (Align64); otherwise Align16, Align32, or Align64
	Unaligned   bool         // true forces AlignNone (0)
}

// CanonicalLanes is the closed 9-lane set defined in ROBOTICS_V02_SPEC.md §3.2.
var CanonicalLanes = map[string]bool{
	"signal":   true,
	"action":   true,
	"reward":   true,
	"done":     true,
	"omen":     true,
	"uncert":   true,
	"residual": true,
	"event":    true,
	"time":     true,
}

// OpenWShardOptions configures selective pre-seek / pre-decompression reading
// and derived overlay merging.
type OpenWShardOptions struct {
	Channels      []string // nil = load all channels
	Lanes         []string // nil = load all lanes; validated against CanonicalLanes
	Overlays      []string // overlay .wshard paths merged in order
	VerifyLinks   *bool    // nil defaults to true (fail-closed)
	AllowOverride bool     // default false (fail-closed on collision)
}

// ============================================================
// Block naming helpers
// ============================================================

// OmenBlockName returns the block name for an omen channel: "omen/{channelID}/{modelID}".
func OmenBlockName(channelID, modelID string) string {
	return JoinPath("omen", JoinPath(channelID, modelID))
}

// UncertBlockName returns the block name for an uncertainty channel:
// "uncert/{channelID}/{modelID}/{uncertType}".
func UncertBlockName(channelID, modelID, uncertType string) string {
	return JoinPath("uncert", JoinPath(channelID, JoinPath(modelID, uncertType)))
}

// ResidualSign2ndDiffBlockName returns the block name for sign2nddiff residuals:
// "residual/{channelID}/sign2nddiff".
func ResidualSign2ndDiffBlockName(channelID string) string {
	return JoinPath("residual", JoinPath(channelID, "sign2nddiff"))
}

// LatentActionBlockName returns the block name for latent actions:
// "omen/latent_action/{modelID}".
func LatentActionBlockName(modelID string) string {
	return JoinPath("omen", JoinPath("latent_action", modelID))
}

// LatentCodebookBlockName returns the block name for latent action codebooks:
// "omen/latent_action_codebook/{modelID}".
func LatentCodebookBlockName(modelID string) string {
	return JoinPath("omen", JoinPath("latent_action_codebook", modelID))
}

// MultiModalSignalBlockName returns the block name for a multi-modal signal:
// "signal/{group}/{modality}".
func MultiModalSignalBlockName(group string, mod Modality) string {
	return JoinPath("signal", JoinPath(group, string(mod)))
}

// canonicalJSON marshals a metadata block to glyph SPEC-CANON (with RFC 8785
// §3.2.2.2 string escaping) canonical JSON so Go and Python never diverge on
// escaping (<, >, &, U+2028, \b, \f), UTF-8 byte key order, or safe-integer bounds.
func canonicalJSON(v any) ([]byte, error) {
	return MarshalCanonJSON(v)
}

// WShardMetaVersion is meta/wshard's v0.1 "version". It names the metadata schema,
// not the binary container revision in the header, and must match the Python
// writer's WSHARD_VERSION: the block is inside the seal.
const (
	WShardMetaVersion    = "0.1"
	WShardMetaVersionV02 = "0.2"
)

// ============================================================
// Internal JSON structs for meta serialization
// ============================================================

type wshardLegacyAuxChan struct {
	Block string `json:"block"`
	DType string `json:"dtype"`
	Shape []int  `json:"shape"`
}

type wshardMetaBlock struct {
	Format         string                `json:"format,omitempty"`
	Version        string                `json:"version,omitempty"`
	WShardVersion  string                `json:"wshard_version,omitempty"`
	ResidualEdges  string                `json:"residual_edges,omitempty"`
	Timebase       *wshardTimebaseJ      `json:"timebase,omitempty"`
	OmenChannels   []wshardLegacyAuxChan `json:"omen_channels,omitempty"`
	UncertChannels []wshardLegacyAuxChan `json:"uncert_channels,omitempty"`
}

type wshardTimebaseJ struct {
	Type       string  `json:"type"`
	TickHz     float64 `json:"tick_hz,omitempty"`
	DtNS       int64   `json:"dt_ns,omitempty"`
	EpochNSStr string  `json:"epoch_ns_str,omitempty"`
}

type wshardEpisodeMetaWrite struct {
	EpisodeID     string           `json:"episode_id"`
	EnvID         string           `json:"env_id"`
	LengthT       int              `json:"length_T"`
	Timebase      *wshardTimebaseJ `json:"timebase"`
	ChunkIndex    *int             `json:"chunk_index,omitempty"`
	TotalChunks   *int             `json:"total_chunks,omitempty"`
	TimestepRange *[2]int          `json:"timestep_range,omitempty"`
	Metadata      map[string]any   `json:"metadata,omitempty"`
}

type wshardEpisodeMeta struct {
	EpisodeID     string           `json:"episode_id,omitempty"`
	LegacyID      string           `json:"id,omitempty"`
	EnvID         string           `json:"env_id,omitempty"`
	LengthT       *int             `json:"length_T,omitempty"`
	LegacyLengthT *int             `json:"length_t,omitempty"`
	Timebase      *wshardTimebaseJ `json:"timebase,omitempty"`
	ChunkIndex    *int             `json:"chunk_index,omitempty"`
	TotalChunks   *int             `json:"total_chunks,omitempty"`
	TimestepRange *[2]int          `json:"timestep_range,omitempty"`
	Metadata      map[string]any   `json:"metadata,omitempty"`
}

type wshardChannelDef struct {
	ID             string           `json:"id,omitempty"`
	DType          string           `json:"dtype"`
	Shape          []int            `json:"shape"`
	Modality       string           `json:"modality,omitempty"`
	SignalBlock    string           `json:"signal_block,omitempty"`
	SamplingRateHz *float64         `json:"sampling_rate_hz,omitempty"`
	ContentType    string           `json:"content_type,omitempty"`
	IndexBlock     string           `json:"index_block,omitempty"`
	TimeBlock      string           `json:"time_block,omitempty"`
	Length         *int             `json:"length,omitempty"`
	Video          *WShardVideoMeta `json:"video,omitempty"`
}

type wshardChannelsMeta struct {
	Channels []wshardChannelDef `json:"channels"`
}

type wshardEventBlockWrite struct {
	Schema   string               `json:"schema"`
	Segments []WShardEventSegment `json:"segments"`
}

func (m *wshardEpisodeMeta) resolvedID() string {
	if m.EpisodeID != "" {
		return m.EpisodeID
	}
	return m.LegacyID
}

func (m *wshardEpisodeMeta) resolvedLengthT() int {
	if m.LengthT != nil {
		return *m.LengthT
	}
	if m.LegacyLengthT != nil {
		return *m.LegacyLengthT
	}
	return 0
}

func (tb *wshardTimebaseJ) toPublic() WShardTimebase {
	if tb == nil {
		return WShardTimebase{}
	}
	out := WShardTimebase{
		Type:       tb.Type,
		EpochNSStr: tb.EpochNSStr,
	}
	if tb.Type == "ticks" {
		switch {
		case tb.TickHz > 0:
			out.TickHz = tb.TickHz
		case tb.DtNS > 0:
			out.TickHz = 1e9 / float64(tb.DtNS)
		}
	}
	return out
}

func nonNilShape(shape []int) []int {
	if shape == nil {
		return []int{}
	}
	return shape
}

func isLowerHex64(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < 64; i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

func validateOverlayMeta(m *WShardOverlayMeta, allowDefaultSchema bool) (*WShardOverlayMeta, error) {
	if m == nil {
		return nil, fmt.Errorf("%w: overlay metadata is nil", ErrOverlayLink)
	}
	out := *m
	if out.Schema == "" && allowDefaultSchema {
		out.Schema = OverlaySchemaV1
	}
	if out.Schema != OverlaySchemaV1 {
		return nil, fmt.Errorf("%w: invalid overlay schema %q (expected %q)", ErrOverlayLink, out.Schema, OverlaySchemaV1)
	}
	if !isLowerHex64(out.ParentIdentity) {
		return nil, fmt.Errorf("%w: invalid parent_identity %q (expected 64 lowercase hex chars)", ErrOverlayLink, out.ParentIdentity)
	}
	if out.ParentEpisodeID == "" || !utf8.ValidString(out.ParentEpisodeID) {
		return nil, fmt.Errorf("%w: parent_episode_id must be a non-empty valid UTF-8 string", ErrOverlayLink)
	}
	if out.OverlayKind == "" || !utf8.ValidString(out.OverlayKind) {
		return nil, fmt.Errorf("%w: overlay_kind must be a non-empty valid UTF-8 string", ErrOverlayLink)
	}
	return &out, nil
}

func parseOverlayMeta(data []byte) (*WShardOverlayMeta, error) {
	if !utf8.Valid(data) {
		return nil, fmt.Errorf("%w: %s contains invalid UTF-8", ErrOverlayLink, OverlayBlock)
	}
	var raw struct {
		Schema          *string `json:"schema"`
		ParentIdentity  *string `json:"parent_identity"`
		ParentEpisodeID *string `json:"parent_episode_id"`
		OverlayKind     *string `json:"overlay_kind"`
		AllowOverride   *bool   `json:"allow_override"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("%w: parse %s: %v", ErrOverlayLink, OverlayBlock, err)
	}
	if raw.Schema == nil || raw.ParentIdentity == nil || raw.ParentEpisodeID == nil || raw.OverlayKind == nil {
		return nil, fmt.Errorf("%w: %s missing required fields", ErrOverlayLink, OverlayBlock)
	}
	meta := &WShardOverlayMeta{
		Schema:          *raw.Schema,
		ParentIdentity:  *raw.ParentIdentity,
		ParentEpisodeID: *raw.ParentEpisodeID,
		OverlayKind:     *raw.OverlayKind,
	}
	if raw.AllowOverride != nil {
		meta.AllowOverride = *raw.AllowOverride
	}
	return validateOverlayMeta(meta, false)
}

func validateRelPathName(name, kind string) error {
	if name == "" {
		return fmt.Errorf("wshard: %s name must be non-empty", kind)
	}
	if !utf8.ValidString(name) {
		return fmt.Errorf("wshard: %s name contains invalid UTF-8", kind)
	}
	if strings.HasPrefix(name, "/") || strings.HasSuffix(name, "/") {
		return fmt.Errorf("wshard: %s name %q must not have leading or trailing '/'", kind, name)
	}
	if strings.ContainsRune(name, '\x00') || strings.ContainsRune(name, '\\') {
		return fmt.Errorf("wshard: %s name %q contains forbidden character", kind, name)
	}
	for _, seg := range strings.Split(name, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("wshard: %s name %q contains invalid path segment %q", kind, name, seg)
		}
	}
	return nil
}

func encodeEventTrack(name string, track *WShardEventTrack) ([]byte, error) {
	if err := validateRelPathName(name, "event track"); err != nil {
		return nil, err
	}
	if track == nil {
		return nil, fmt.Errorf("wshard: event track %q is nil", name)
	}
	segs := make([]WShardEventSegment, len(track.Segments))
	for i, s := range track.Segments {
		if s.StartNS > maxSafeInt || s.StartNS < -maxSafeInt {
			return nil, fmt.Errorf("wshard: event %q segment %d start_ns %d exceeds +/-2^53-1", name, i, s.StartNS)
		}
		if s.EndNS > maxSafeInt || s.EndNS < -maxSafeInt {
			return nil, fmt.Errorf("wshard: event %q segment %d end_ns %d exceeds +/-2^53-1", name, i, s.EndNS)
		}
		if s.StartNS > s.EndNS {
			return nil, fmt.Errorf("wshard: event %q segment %d start_ns %d > end_ns %d", name, i, s.StartNS, s.EndNS)
		}
		if !utf8.ValidString(s.Label) {
			return nil, fmt.Errorf("wshard: event %q segment %d label has invalid UTF-8", name, i)
		}
		meta := s.Meta
		if meta == nil {
			meta = map[string]any{}
		}
		segs[i] = WShardEventSegment{
			StartNS: s.StartNS,
			EndNS:   s.EndNS,
			Label:   s.Label,
			Meta:    meta,
		}
	}
	sort.Slice(segs, func(i, j int) bool {
		if segs[i].StartNS != segs[j].StartNS {
			return segs[i].StartNS < segs[j].StartNS
		}
		if segs[i].EndNS != segs[j].EndNS {
			return segs[i].EndNS < segs[j].EndNS
		}
		return segs[i].Label < segs[j].Label
	})
	return canonicalJSON(wshardEventBlockWrite{
		Schema:   EventSchemaV1,
		Segments: segs,
	})
}

func decodeEventTrack(name string, data []byte) (*WShardEventTrack, error) {
	if err := validateRelPathName(name, "event track"); err != nil {
		return nil, err
	}
	if !utf8.Valid(data) {
		return nil, fmt.Errorf("wshard: event/%s contains invalid UTF-8", name)
	}
	type rawSeg struct {
		StartNS *json.Number   `json:"start_ns"`
		EndNS   *json.Number   `json:"end_ns"`
		Label   *string        `json:"label"`
		Meta    map[string]any `json:"meta"`
	}
	var doc struct {
		Schema   string   `json:"schema"`
		Segments []rawSeg `json:"segments"`
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := dec.Decode(&doc); err != nil {
		return nil, fmt.Errorf("wshard: parse event/%s: %w", name, err)
	}
	if doc.Schema != EventSchemaV1 {
		return nil, fmt.Errorf("wshard: event/%s invalid schema %q (expected %q)", name, doc.Schema, EventSchemaV1)
	}
	if doc.Segments == nil {
		return nil, fmt.Errorf("wshard: event/%s missing segments array", name)
	}
	segs := make([]WShardEventSegment, len(doc.Segments))
	for i, rs := range doc.Segments {
		if rs.StartNS == nil || rs.EndNS == nil || rs.Label == nil {
			return nil, fmt.Errorf("wshard: event/%s segment %d missing required fields", name, i)
		}
		startNS, err := rs.StartNS.Int64()
		if err != nil {
			return nil, fmt.Errorf("wshard: event/%s segment %d invalid start_ns %q: %w", name, i, rs.StartNS.String(), err)
		}
		endNS, err := rs.EndNS.Int64()
		if err != nil {
			return nil, fmt.Errorf("wshard: event/%s segment %d invalid end_ns %q: %w", name, i, rs.EndNS.String(), err)
		}
		if startNS > maxSafeInt || startNS < -maxSafeInt || endNS > maxSafeInt || endNS < -maxSafeInt {
			return nil, fmt.Errorf("wshard: event/%s segment %d timestamp exceeds +/-2^53-1", name, i)
		}
		if startNS > endNS {
			return nil, fmt.Errorf("wshard: event/%s segment %d start_ns %d > end_ns %d", name, i, startNS, endNS)
		}
		meta := rs.Meta
		if meta == nil {
			meta = map[string]any{}
		}
		segs[i] = WShardEventSegment{
			StartNS: startNS,
			EndNS:   endNS,
			Label:   *rs.Label,
			Meta:    meta,
		}
	}
	return &WShardEventTrack{
		Name:     name,
		Segments: segs,
	}, nil
}

func encodeTimestampsNS(ts []int64) ([]byte, error) {
	for i := 1; i < len(ts); i++ {
		if ts[i] < ts[i-1] {
			return nil, fmt.Errorf("wshard: timestamps_ns not monotonic at index %d (%d < %d)", i, ts[i], ts[i-1])
		}
	}
	buf := make([]byte, len(ts)*8)
	for i, v := range ts {
		binary.LittleEndian.PutUint64(buf[i*8:], uint64(v))
	}
	return buf, nil
}

func decodeTimestampsNS(raw []byte, blockName string) ([]int64, error) {
	if len(raw)%8 != 0 {
		return nil, fmt.Errorf("wshard: %s length %d not multiple of 8", blockName, len(raw))
	}
	out := make([]int64, len(raw)/8)
	for i := range out {
		out[i] = int64(binary.LittleEndian.Uint64(raw[i*8:]))
		if i > 0 && out[i] < out[i-1] {
			return nil, fmt.Errorf("wshard: %s timestamps not monotonic at index %d (%d < %d)", blockName, i, out[i], out[i-1])
		}
	}
	return out, nil
}

func shapeProduct(shape []int) (int, error) {
	prod := 1
	for _, dim := range shape {
		if dim < 0 {
			return 0, fmt.Errorf("wshard: negative shape dimension %d", dim)
		}
		if dim == 0 {
			return 0, nil
		}
		if prod > math.MaxInt/dim {
			return 0, fmt.Errorf("wshard: shape product overflow")
		}
		prod *= dim
	}
	return prod, nil
}

func episodeUsesV02(ep *WShardEpisode) bool {
	if ep == nil {
		return false
	}
	if ep.Overlay != nil || len(ep.Events) > 0 || ep.Timebase.EpochNSStr != "" {
		return true
	}
	check := func(ch *WShardChannel) bool {
		return ch != nil && (ch.Video != nil || ch.VideoIndex != nil || ch.TimestampsNS != nil)
	}
	for _, ch := range ep.Observations {
		if check(ch) {
			return true
		}
	}
	for _, ch := range ep.Actions {
		if check(ch) {
			return true
		}
	}
	for _, models := range ep.Omens {
		for _, ch := range models {
			if check(ch) {
				return true
			}
		}
	}
	for _, ch := range ep.Uncerts {
		if check(ch) {
			return true
		}
	}
	return false
}

func episodeHasAsyncChannel(ep *WShardEpisode) bool {
	if ep == nil {
		return false
	}
	for _, ch := range ep.Observations {
		if ch != nil && ch.TimestampsNS != nil {
			return true
		}
	}
	for _, ch := range ep.Actions {
		if ch != nil && ch.TimestampsNS != nil {
			return true
		}
	}
	for _, models := range ep.Omens {
		for _, ch := range models {
			if ch != nil && ch.TimestampsNS != nil {
				return true
			}
		}
	}
	for _, ch := range ep.Uncerts {
		if ch != nil && ch.TimestampsNS != nil {
			return true
		}
	}
	return false
}

// ============================================================
// Writer
// ============================================================

// CreateWShard writes a WShardEpisode to a new uncompressed shard file at path.
func CreateWShard(path string, ep *WShardEpisode) error {
	return CreateWShardWithOptions(path, ep, CreateWShardOptions{})
}

// CreateOverlayWShard writes a derived overlay shard (with meta/overlay) to path.
func CreateOverlayWShard(path string, ep *WShardEpisode) error {
	return CreateOverlayWShardWithOptions(path, ep, CreateWShardOptions{})
}

// CreateOverlayWShardWithOptions writes a derived overlay shard to path using opts.
func CreateOverlayWShardWithOptions(path string, ep *WShardEpisode, opts CreateWShardOptions) error {
	if ep == nil {
		return fmt.Errorf("wshard: episode is nil")
	}
	if ep.Overlay == nil {
		return fmt.Errorf("%w: CreateOverlayWShard requires ep.Overlay != nil", ErrOverlayLink)
	}
	return CreateWShardWithOptions(path, ep, opts)
}

type preparedChannelWrite struct {
	id          string
	signalBlock string
	ch          *WShardChannel
	def         wshardChannelDef
	contentType uint16
	videoIndex  []byte // encoded WVID bytes if video
	indexBlock  string
	timeBlock   string
	timeBytes   []byte // encoded int64 LE bytes if ch.TimestampsNS != nil
}

func prepareChannelWrite(id, signalBlock string, ch *WShardChannel, ep *WShardEpisode) (*preparedChannelWrite, error) {
	if ch == nil {
		return nil, fmt.Errorf("wshard: channel %q is nil", signalBlock)
	}
	if ch.SamplingRateHz != nil {
		rate := *ch.SamplingRateHz
		if math.IsNaN(rate) || math.IsInf(rate, 0) || rate <= 0 {
			return nil, fmt.Errorf("wshard: channel %q sampling_rate_hz must be finite and positive, got %v", signalBlock, rate)
		}
	}

	pw := &preparedChannelWrite{
		id:          id,
		signalBlock: signalBlock,
		ch:          ch,
		contentType: ContentTypeUnknown,
	}

	isVideo := ch.Video != nil || ch.VideoIndex != nil
	if isVideo {
		if ch.Video == nil || ch.VideoIndex == nil {
			return nil, fmt.Errorf("wshard: video channel %q requires both Video metadata and VideoIndex", signalBlock)
		}
		if !strings.HasPrefix(signalBlock, "signal/") {
			return nil, fmt.Errorf("wshard: video channel %q must be in signal/ lane", signalBlock)
		}
		wantCT, err := validateVideoMeta(ch.Video)
		if err != nil {
			return nil, fmt.Errorf("wshard: channel %q: %w", signalBlock, err)
		}
		if ch.ContentType != "" && ch.ContentType != wantCT {
			return nil, fmt.Errorf("wshard: video channel %q content_type %q != %q", signalBlock, ch.ContentType, wantCT)
		}
		if err := validateVideoIndex(ch.VideoIndex, uint64(len(ch.Data)), true); err != nil {
			return nil, fmt.Errorf("wshard: video channel %q: %w", signalBlock, err)
		}
		idxBytes, err := EncodeVideoIndex(ch.VideoIndex)
		if err != nil {
			return nil, fmt.Errorf("wshard: encode video index for %q: %w", signalBlock, err)
		}
		frameCount := len(ch.VideoIndex.Entries)
		if ch.Length > 0 && ch.Length != frameCount {
			return nil, fmt.Errorf("wshard: video channel %q length %d != VideoIndex frame count %d", signalBlock, ch.Length, frameCount)
		}
		if ch.TimestampsNS == nil {
			if (ep.Overlay == nil || ep.LengthT > 0) && frameCount != ep.LengthT {
				return nil, fmt.Errorf("wshard: uniform video channel %q length %d != episode length_T %d", signalBlock, frameCount, ep.LengthT)
			}
		} else {
			if len(ch.TimestampsNS) != frameCount {
				return nil, fmt.Errorf("wshard: video channel %q timestamps_ns len %d != frame count %d",
					signalBlock, len(ch.TimestampsNS), frameCount)
			}
			for i, entry := range ch.VideoIndex.Entries {
				if ch.TimestampsNS[i] != entry.PTSNS {
					return nil, fmt.Errorf("wshard: video channel %q timestamps_ns[%d]=%d != VideoIndex.Entries[%d].PTSNS=%d",
						signalBlock, i, ch.TimestampsNS[i], i, entry.PTSNS)
				}
			}
		}
		dtype := canonicalDType(ch.DType)
		if dtype == "" {
			dtype = "u8"
		}
		if dtype != "u8" {
			return nil, fmt.Errorf("wshard: video channel %q dtype must be u8, got %q", signalBlock, dtype)
		}
		shape := ch.Shape
		if len(shape) == 0 {
			shape = []int{ch.Video.Height, ch.Video.Width, 3}
		}
		if len(shape) != 3 || shape[0] != ch.Video.Height || shape[1] != ch.Video.Width || shape[2] != 3 {
			return nil, fmt.Errorf("wshard: video channel %q shape %v != [%d %d 3]", signalBlock, shape, ch.Video.Height, ch.Video.Width)
		}
		camName := strings.TrimPrefix(signalBlock, "signal/")
		pw.indexBlock = JoinPath("index", camName)
		pw.videoIndex = idxBytes
		pw.contentType = ContentTypeVideo
		lengthVal := frameCount
		pw.def = wshardChannelDef{
			ID:             id,
			DType:          dtype,
			Shape:          shape,
			Modality:       string(ModalityVideo),
			SignalBlock:    signalBlock,
			SamplingRateHz: ch.SamplingRateHz,
			ContentType:    wantCT,
			IndexBlock:     pw.indexBlock,
			Length:         &lengthVal,
			Video:          ch.Video,
		}
	} else {
		dtype := canonicalDType(ch.DType)
		shape := nonNilShape(ch.Shape)
		elemBytes := dtypeSizeBytes(dtype)
		frameElems, err := shapeProduct(shape)
		if err != nil {
			return nil, fmt.Errorf("wshard: channel %q: %w", signalBlock, err)
		}

		var lengthPtr *int
		if ch.TimestampsNS != nil {
			chLen := len(ch.TimestampsNS)
			if ch.Length > 0 && ch.Length != chLen {
				return nil, fmt.Errorf("wshard: async channel %q length %d != len(TimestampsNS) %d", signalBlock, ch.Length, chLen)
			}
			if elemBytes > 0 && frameElems > 0 {
				wantBytes := chLen * frameElems * elemBytes
				if len(ch.Data) != wantBytes {
					return nil, fmt.Errorf("wshard: async channel %q data len %d != expected %d (%d samples)",
						signalBlock, len(ch.Data), wantBytes, chLen)
				}
			}
			lengthVal := chLen
			lengthPtr = &lengthVal
		} else {
			if ep.Overlay != nil && ep.LengthT == 0 {
				chLen := ch.Length
				if ch.Modality != string(ModalityLanguage) && elemBytes > 0 && frameElems > 0 {
					stepBytes := frameElems * elemBytes
					if len(ch.Data)%stepBytes != 0 {
						return nil, fmt.Errorf("wshard: uniform overlay channel %q data len %d not a multiple of step bytes %d",
							signalBlock, len(ch.Data), stepBytes)
					}
					inferred := len(ch.Data) / stepBytes
					if ch.Length > 0 && ch.Length != inferred {
						return nil, fmt.Errorf("wshard: uniform overlay channel %q length %d != inferred data length %d",
							signalBlock, ch.Length, inferred)
					}
					chLen = inferred
				}
				if chLen != ep.LengthT {
					lengthVal := chLen
					lengthPtr = &lengthVal
				}
			} else {
				if ch.Length > 0 && ch.Length != ep.LengthT {
					return nil, fmt.Errorf("wshard: uniform channel %q length %d != episode length_T %d (set TimestampsNS for multi-rate)",
						signalBlock, ch.Length, ep.LengthT)
				}
				if ep.LengthT > 0 && ch.Modality != string(ModalityLanguage) && elemBytes > 0 && frameElems > 0 && len(ch.Data) > 0 {
					wantBytes := ep.LengthT * frameElems * elemBytes
					if len(ch.Data) != wantBytes {
						return nil, fmt.Errorf("wshard: uniform channel %q data len %d != expected %d for length_T %d (set TimestampsNS for multi-rate)",
							signalBlock, len(ch.Data), wantBytes, ep.LengthT)
					}
				}
			}
		}

		pw.def = wshardChannelDef{
			ID:             id,
			DType:          dtype,
			Shape:          shape,
			Modality:       ch.Modality,
			SignalBlock:    signalBlock,
			SamplingRateHz: ch.SamplingRateHz,
			ContentType:    ch.ContentType,
			Length:         lengthPtr,
		}
	}

	if ch.TimestampsNS != nil {
		tb := ch.TimeBlock
		if tb == "" {
			tb = JoinPath("time", signalBlock)
		} else {
			if !strings.HasPrefix(tb, "time/") {
				return nil, fmt.Errorf("wshard: channel %q time_block %q must start with time/", signalBlock, tb)
			}
			if err := validateRelPathName(strings.TrimPrefix(tb, "time/"), "time_block"); err != nil {
				return nil, err
			}
		}
		tsBytes, err := encodeTimestampsNS(ch.TimestampsNS)
		if err != nil {
			return nil, fmt.Errorf("wshard: channel %q: %w", signalBlock, err)
		}
		pw.timeBlock = tb
		pw.timeBytes = tsBytes
		pw.def.TimeBlock = tb
	}

	return pw, nil
}

// CreateWShardWithOptions writes a WShardEpisode to a new shard file at path
// using the given compression and alignment options.
func CreateWShardWithOptions(path string, ep *WShardEpisode, opts CreateWShardOptions) error {
	if ep == nil {
		return fmt.Errorf("wshard: episode is nil")
	}
	switch opts.Compression {
	case CompressNone, CompressZstd, CompressLZ4:
	default:
		return fmt.Errorf("wshard: unsupported compression type %d", opts.Compression)
	}
	if ep.LengthT < 0 {
		return fmt.Errorf("wshard: negative length_T %d", ep.LengthT)
	}
	if ep.Timebase.EpochNSStr != "" {
		if _, err := strconv.ParseInt(ep.Timebase.EpochNSStr, 10, 64); err != nil {
			return fmt.Errorf("wshard: invalid epoch_ns_str %q: %w", ep.Timebase.EpochNSStr, err)
		}
	}

	var validatedOverlay *WShardOverlayMeta
	if ep.Overlay != nil {
		var err error
		validatedOverlay, err = validateOverlayMeta(ep.Overlay, true)
		if err != nil {
			return err
		}
	}

	hasAsync := episodeHasAsyncChannel(ep)
	if ep.Overlay == nil && !hasAsync && ep.LengthT == 0 {
		return fmt.Errorf("wshard: length_T must be > 0 when no channel has per-channel timestamps_ns")
	}
	if len(ep.TimestampsNS) > 0 {
		if ep.LengthT > 0 && len(ep.TimestampsNS) != ep.LengthT {
			return fmt.Errorf("wshard: episode timestamps_ns len %d != length_T %d", len(ep.TimestampsNS), ep.LengthT)
		}
		if _, err := encodeTimestampsNS(ep.TimestampsNS); err != nil {
			return err
		}
	}

	// Prepare and validate all channels before creating output file so failures
	// leave no partial files on disk.
	obsNames := sortedChannelNames(ep.Observations)
	actNames := sortedChannelNames(ep.Actions)
	omenBlocks := map[string]*WShardChannel{}
	for chID, models := range ep.Omens {
		for modelID, ch := range models {
			omenBlocks[OmenBlockName(chID, modelID)] = ch
		}
	}
	sortedOmenNames := sortedChannelNames(omenBlocks)
	sortedUncertNames := sortedChannelNames(ep.Uncerts)

	prepObs := make([]*preparedChannelWrite, 0, len(obsNames))
	for _, name := range obsNames {
		pw, err := prepareChannelWrite(name, JoinPath("signal", name), ep.Observations[name], ep)
		if err != nil {
			return err
		}
		prepObs = append(prepObs, pw)
	}
	prepAct := make([]*preparedChannelWrite, 0, len(actNames))
	for _, name := range actNames {
		pw, err := prepareChannelWrite(name, JoinPath("action", name), ep.Actions[name], ep)
		if err != nil {
			return err
		}
		prepAct = append(prepAct, pw)
	}
	prepOmen := make([]*preparedChannelWrite, 0, len(sortedOmenNames))
	for _, block := range sortedOmenNames {
		pw, err := prepareChannelWrite(block, block, omenBlocks[block], ep)
		if err != nil {
			return err
		}
		prepOmen = append(prepOmen, pw)
	}
	prepUncert := make([]*preparedChannelWrite, 0, len(sortedUncertNames))
	for _, block := range sortedUncertNames {
		pw, err := prepareChannelWrite(block, block, ep.Uncerts[block], ep)
		if err != nil {
			return err
		}
		prepUncert = append(prepUncert, pw)
	}

	// Prepare and validate all event tracks before creating output file.
	eventNames := make([]string, 0, len(ep.Events))
	for name := range ep.Events {
		eventNames = append(eventNames, name)
	}
	sort.Strings(eventNames)
	eventPayloads := make(map[string][]byte, len(eventNames))
	for _, name := range eventNames {
		payload, err := encodeEventTrack(name, ep.Events[name])
		if err != nil {
			return err
		}
		eventPayloads[name] = payload
	}

	w, err := NewShardWriter(path, ShardRoleWShard)
	if err != nil {
		return fmt.Errorf("wshard: create writer: %w", err)
	}

	cleanup := func() {
		_ = w.Close()
		_ = os.Remove(path)
	}

	if opts.Unaligned {
		if err := w.SetAlignment(AlignNone); err != nil {
			cleanup()
			return err
		}
	} else if opts.Align != 0 {
		if err := w.SetAlignment(opts.Align); err != nil {
			cleanup()
			return err
		}
	}
	w.SetCompression(opts.Compression)

	shouldCompress := func(name string, ct uint16) bool {
		if opts.Compression == CompressNone {
			return false
		}
		if ct == ContentTypeVideo || strings.HasPrefix(name, "index/") {
			return false
		}
		return true
	}

	// Every entry's uncompressed sha256, committed by meta/identity (written last).
	leaves := map[string]string{}
	put := func(name string, data []byte, contentType uint16) error {
		leaves[name] = leafHex(data)
		return w.writeEntryFull(name, data, shouldCompress(name, contentType), opts.Compression, contentType)
	}

	// meta/wshard (strict §0.1 version rule: "0.1" when no v0.2 feature is present, "0.2" otherwise)
	metaVersion := WShardMetaVersion
	if episodeUsesV02(ep) {
		metaVersion = WShardMetaVersionV02
	}
	metaJSON, err := canonicalJSON(map[string]any{
		"endianness":     "little",
		"format":         "W-SHARD",
		"residual_edges": "pad",
		"version":        metaVersion,
	})
	if err != nil {
		cleanup()
		return fmt.Errorf("wshard: marshal meta/wshard: %w", err)
	}
	if err := put("meta/wshard", metaJSON, ContentTypeJSON); err != nil {
		cleanup()
		return fmt.Errorf("wshard: write meta/wshard: %w", err)
	}

	// meta/episode
	var tsRange *[2]int
	if ep.hasTimestepRange || ep.ChunkIndex != nil || ep.TimestepRange != [2]int{0, 0} {
		tsRange = &ep.TimestepRange
	}
	epJSON, err := canonicalJSON(wshardEpisodeMetaWrite{
		EpisodeID:     ep.ID,
		EnvID:         ep.EnvID,
		LengthT:       ep.LengthT,
		Timebase:      episodeTimebaseMeta(ep.Timebase),
		ChunkIndex:    ep.ChunkIndex,
		TotalChunks:   ep.TotalChunks,
		TimestepRange: tsRange,
		Metadata:      ep.Metadata,
	})
	if err != nil {
		cleanup()
		return fmt.Errorf("wshard: marshal meta/episode: %w", err)
	}
	if err := put("meta/episode", epJSON, ContentTypeJSON); err != nil {
		cleanup()
		return fmt.Errorf("wshard: write meta/episode: %w", err)
	}

	// meta/channels
	channelsMeta := wshardChannelsMeta{
		Channels: make([]wshardChannelDef, 0, len(prepObs)+len(prepAct)+len(prepOmen)+len(prepUncert)),
	}
	for _, pw := range prepObs {
		channelsMeta.Channels = append(channelsMeta.Channels, pw.def)
	}
	for _, pw := range prepAct {
		channelsMeta.Channels = append(channelsMeta.Channels, pw.def)
	}
	for _, pw := range prepOmen {
		channelsMeta.Channels = append(channelsMeta.Channels, pw.def)
	}
	for _, pw := range prepUncert {
		channelsMeta.Channels = append(channelsMeta.Channels, pw.def)
	}

	chanJSON, err := canonicalJSON(channelsMeta)
	if err != nil {
		cleanup()
		return fmt.Errorf("wshard: marshal meta/channels: %w", err)
	}
	if err := put("meta/channels", chanJSON, ContentTypeJSON); err != nil {
		cleanup()
		return fmt.Errorf("wshard: write meta/channels: %w", err)
	}

	// signal/* (+ index/* for video channels)
	for _, pw := range prepObs {
		if err := put(pw.signalBlock, pw.ch.Data, pw.contentType); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write %s: %w", pw.signalBlock, err)
		}
		if pw.indexBlock != "" {
			if err := put(pw.indexBlock, pw.videoIndex, ContentTypeBlob); err != nil {
				cleanup()
				return fmt.Errorf("wshard: write %s: %w", pw.indexBlock, err)
			}
		}
	}

	// action/*
	for _, pw := range prepAct {
		if err := put(pw.signalBlock, pw.ch.Data, pw.contentType); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write %s: %w", pw.signalBlock, err)
		}
	}

	// reward (omitted when nil/empty, matching Python save_wshard)
	if len(ep.Rewards) > 0 {
		rewardBuf := make([]byte, len(ep.Rewards)*4)
		for i, r := range ep.Rewards {
			binary.LittleEndian.PutUint32(rewardBuf[i*4:], math.Float32bits(r))
		}
		if err := put("reward", rewardBuf, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write reward: %w", err)
		}
	}

	// done (omitted when nil/empty, matching Python save_wshard)
	if len(ep.Terminations) > 0 {
		doneBuf := make([]byte, len(ep.Terminations))
		for i, t := range ep.Terminations {
			if t {
				doneBuf[i] = 1
			}
		}
		if err := put("done", doneBuf, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write done: %w", err)
		}
	}

	// truncation (optional)
	if len(ep.Truncations) > 0 {
		truncBuf := make([]byte, len(ep.Truncations))
		for i, t := range ep.Truncations {
			if t {
				truncBuf[i] = 1
			}
		}
		if err := put("truncation", truncBuf, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write truncation: %w", err)
		}
	}

	// time/ticks:
	// - Explicit ep.Ticks always written.
	// - Auto-generated 0..LengthT-1 ONLY when ep.LengthT > 0 AND ep.Overlay == nil.
	// - Pure multi-rate episodes (ep.LengthT == 0, hasAsync) and overlays without Ticks omit time/ticks.
	if len(ep.Ticks) > 0 {
		ticksBuf := make([]byte, len(ep.Ticks)*4)
		for i, tick := range ep.Ticks {
			binary.LittleEndian.PutUint32(ticksBuf[i*4:], uint32(tick))
		}
		if err := put("time/ticks", ticksBuf, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write time/ticks: %w", err)
		}
	} else if ep.LengthT > 0 && ep.Overlay == nil {
		ticksBuf := make([]byte, ep.LengthT*4)
		for i := 0; i < ep.LengthT; i++ {
			binary.LittleEndian.PutUint32(ticksBuf[i*4:], uint32(int32(i)))
		}
		if err := put("time/ticks", ticksBuf, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write time/ticks: %w", err)
		}
	}

	// time/timestamps_ns (optional)
	if len(ep.TimestampsNS) > 0 {
		tsBuf, err := encodeTimestampsNS(ep.TimestampsNS)
		if err != nil {
			cleanup()
			return err
		}
		if err := put("time/timestamps_ns", tsBuf, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write time/timestamps_ns: %w", err)
		}
	}

	// Per-channel time/<lane>/<ch> blocks (sorted deterministically by block name)
	perChanTimes := map[string][]byte{}
	for _, list := range [][]*preparedChannelWrite{prepObs, prepAct, prepOmen, prepUncert} {
		for _, pw := range list {
			if pw.timeBlock != "" {
				perChanTimes[pw.timeBlock] = pw.timeBytes
			}
		}
	}
	timeBlockNames := make([]string, 0, len(perChanTimes))
	for tb := range perChanTimes {
		timeBlockNames = append(timeBlockNames, tb)
	}
	sort.Strings(timeBlockNames)
	for _, tb := range timeBlockNames {
		if err := put(tb, perChanTimes[tb], ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write %s: %w", tb, err)
		}
	}

	// omen blocks (sorted for deterministic layout)
	for _, pw := range prepOmen {
		if err := put(pw.signalBlock, pw.ch.Data, pw.contentType); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write %s: %w", pw.signalBlock, err)
		}
	}

	// uncert blocks (sorted for deterministic layout)
	for _, pw := range prepUncert {
		if err := put(pw.signalBlock, pw.ch.Data, pw.contentType); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write %s: %w", pw.signalBlock, err)
		}
	}

	// residual blocks (sorted for deterministic layout)
	resKeys := make([]string, 0, len(ep.Residuals))
	for chID := range ep.Residuals {
		resKeys = append(resKeys, chID)
	}
	sort.Strings(resKeys)
	for _, chID := range resKeys {
		res := ep.Residuals[chID]
		blockName := ResidualSign2ndDiffBlockName(chID)
		if err := put(blockName, res.Data, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write %s: %w", blockName, err)
		}
	}

	// event/* blocks (sorted for deterministic layout)
	for _, name := range eventNames {
		blockName := JoinPath("event", name)
		if err := put(blockName, eventPayloads[name], ContentTypeJSON); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write %s: %w", blockName, err)
		}
	}

	// meta/overlay (written BEFORE meta/identity so the overlay's identity commits to its parent link)
	if validatedOverlay != nil {
		ovJSON, err := canonicalJSON(validatedOverlay)
		if err != nil {
			cleanup()
			return fmt.Errorf("wshard: marshal %s: %w", OverlayBlock, err)
		}
		if err := put(OverlayBlock, ovJSON, ContentTypeJSON); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write %s: %w", OverlayBlock, err)
		}
	}

	if ep.Provenance != nil {
		provJSON, err := provenanceBlockBytes(ep.Provenance)
		if err != nil {
			cleanup()
			return fmt.Errorf("wshard: marshal %s: %w", ProvenanceBlock, err)
		}
		if err := put(ProvenanceBlock, provJSON, ContentTypeJSON); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write %s: %w", ProvenanceBlock, err)
		}
	}

	identity, err := identityBlockBytes(leaves)
	if err != nil {
		cleanup()
		return fmt.Errorf("wshard: marshal %s: %w", IdentityBlock, err)
	}
	if err := w.writeEntryFull(IdentityBlock, identity, shouldCompress(IdentityBlock, ContentTypeJSON), opts.Compression, ContentTypeJSON); err != nil {
		cleanup()
		return fmt.Errorf("wshard: write %s: %w", IdentityBlock, err)
	}

	return w.Close()
}

// ============================================================
// Reader
// ============================================================

// OpenWShard reads a WShard file and returns the decoded episode.
func OpenWShard(path string) (*WShardEpisode, error) {
	return OpenWShardWithOptions(path, OpenWShardOptions{})
}

func buildFilterSets(opts OpenWShardOptions) (laneSet, chanSet map[string]bool, err error) {
	if opts.Lanes != nil {
		laneSet = make(map[string]bool, len(opts.Lanes))
		for _, lane := range opts.Lanes {
			if !CanonicalLanes[lane] {
				return nil, nil, fmt.Errorf(
					"wshard: unknown lane %q (valid lanes: signal, action, reward, done, omen, uncert, residual, event, time)",
					lane,
				)
			}
			laneSet[lane] = true
		}
	}
	if opts.Channels != nil {
		chanSet = make(map[string]bool, len(opts.Channels))
		for _, ch := range opts.Channels {
			chanSet[ch] = true
		}
	}
	return laneSet, chanSet, nil
}

// selectEntriesForFilter returns the indices of all entries in r that
// openWShardFromReader will access under (laneSet, chanSet), omitting
// meta/identity so range-coalesced remote reads never fetch unused blocks.
func selectEntriesForFilter(r *ShardReader, laneSet, chanSet map[string]bool) []int {
	indices := make([]int, 0, r.EntryCount())
	for i := 0; i < r.EntryCount(); i++ {
		name := r.EntryName(i)
		if name == IdentityBlock {
			continue
		}
		if shouldLoadBlock(name, laneSet, chanSet) {
			indices = append(indices, i)
		}
	}
	return indices
}

// OpenWShardWithOptions reads a WShard file, evaluating lane and channel
// filters against the index before reading or decompressing payload blocks.
// When opts.Overlays is non-empty, verifies parent links (fail-closed by
// default unless opts.VerifyLinks is explicitly false) and deterministically
// merges overlay lanes into the base episode.
func OpenWShardWithOptions(path string, opts OpenWShardOptions) (*WShardEpisode, error) {
	laneSet, chanSet, err := buildFilterSets(opts)
	if err != nil {
		return nil, err
	}

	var overlayIdentities []string
	if len(opts.Overlays) > 0 {
		verifyLinks := true
		if opts.VerifyLinks != nil {
			verifyLinks = *opts.VerifyLinks
		}
		overlayIdentities, err = verifyOverlayLinksFile(path, opts.Overlays, verifyLinks)
		if err != nil {
			return nil, err
		}
	}

	r, err := OpenShard(path)
	if err != nil {
		return nil, fmt.Errorf("wshard: open: %w", err)
	}
	base, err := openWShardFromReader(r, laneSet, chanSet)
	_ = r.Close()
	if err != nil {
		return nil, err
	}

	if len(opts.Overlays) == 0 {
		return base, nil
	}

	if err := loadAndMergeOverlays(base, opts.Overlays, laneSet, chanSet, opts.AllowOverride, overlayIdentities); err != nil {
		return nil, err
	}
	return base, nil
}

func readOverlayMetaFromPath(ovPath string) (*WShardOverlayMeta, error) {
	r, err := OpenShard(ovPath)
	if err != nil {
		return nil, fmt.Errorf("%w: open overlay %s: %v", ErrOverlayLink, ovPath, err)
	}
	defer r.Close()
	if r.Header().Role != ShardRoleWShard {
		return nil, fmt.Errorf("%w: overlay %s has role %s (expected WShard)", ErrOverlayLink, ovPath, r.Header().Role)
	}
	raw, err := r.ReadEntryByName(OverlayBlock)
	if err != nil {
		return nil, fmt.Errorf("%w: overlay %s missing %s: %v", ErrOverlayLink, ovPath, OverlayBlock, err)
	}
	return parseOverlayMeta(raw)
}

func verifyOverlayLinksFile(srcPath string, overlayPaths []string, verifyLinks bool) ([]string, error) {
	var srcID string
	if verifyLinks {
		var err error
		srcID, err = VerifyIdentity(srcPath)
		if err != nil {
			return nil, fmt.Errorf("%w: verify source %s: %v", ErrOverlayLink, srcPath, err)
		}
	}
	return verifyOverlayLinksAgainstID(srcID, overlayPaths, verifyLinks)
}

func verifyOverlayLinksAgainstID(srcID string, overlayPaths []string, verifyLinks bool) ([]string, error) {
	ids := make([]string, 0, len(overlayPaths))
	for _, ovPath := range overlayPaths {
		var ovID string
		if verifyLinks {
			var err error
			ovID, err = VerifyIdentity(ovPath)
			if err != nil {
				return nil, fmt.Errorf("%w: verify overlay %s: %v", ErrOverlayLink, ovPath, err)
			}
		} else {
			if id, err := EpisodeIdentity(ovPath); err == nil {
				ovID = id
			}
		}
		ovMeta, err := readOverlayMetaFromPath(ovPath)
		if err != nil {
			return nil, err
		}
		if verifyLinks && ovMeta.ParentIdentity != srcID {
			return nil, fmt.Errorf("%w: overlay %s parent_identity %s != source identity %s",
				ErrOverlayLink, ovPath, ovMeta.ParentIdentity, srcID)
		}
		ids = append(ids, ovID)
	}
	return ids, nil
}

func loadAndMergeOverlays(
	base *WShardEpisode,
	overlayPaths []string,
	laneSet, chanSet map[string]bool,
	allowOverride bool,
	overlayIdentities []string,
) error {
	for _, ovPath := range overlayPaths {
		r, err := OpenShard(ovPath)
		if err != nil {
			return fmt.Errorf("%w: open overlay %s: %v", ErrOverlayLink, ovPath, err)
		}
		ov, err := openWShardFromReader(r, laneSet, chanSet)
		_ = r.Close()
		if err != nil {
			return err
		}
		if ov.Overlay == nil {
			return fmt.Errorf("%w: overlay %s missing %s", ErrOverlayLink, ovPath, OverlayBlock)
		}
		if err := mergeOverlayEpisode(base, ov, allowOverride); err != nil {
			return err
		}
	}
	base.Overlay = nil
	base.OverlayIdentities = overlayIdentities
	return nil
}

func mergeOverlayEpisode(base, ov *WShardEpisode, allowOverride bool) error {
	if base.LengthT > 0 && ov.LengthT > 0 && ov.LengthT != base.LengthT {
		return fmt.Errorf("%w: overlay length_T %d != base length_T %d", ErrOverlayLink, ov.LengthT, base.LengthT)
	}

	if base.Observations == nil {
		base.Observations = make(map[string]*WShardChannel)
	}
	for _, k := range sortedChannelNames(ov.Observations) {
		if _, exists := base.Observations[k]; exists && !allowOverride {
			return fmt.Errorf("%w: signal/%s already exists", ErrOverlayConflict, k)
		}
		base.Observations[k] = ov.Observations[k]
	}

	if base.Actions == nil {
		base.Actions = make(map[string]*WShardChannel)
	}
	for _, k := range sortedChannelNames(ov.Actions) {
		if _, exists := base.Actions[k]; exists && !allowOverride {
			return fmt.Errorf("%w: action/%s already exists", ErrOverlayConflict, k)
		}
		base.Actions[k] = ov.Actions[k]
	}

	if base.Omens == nil {
		base.Omens = make(map[string]map[string]*WShardChannel)
	}
	omenChIDs := make([]string, 0, len(ov.Omens))
	for chID := range ov.Omens {
		omenChIDs = append(omenChIDs, chID)
	}
	sort.Strings(omenChIDs)
	for _, chID := range omenChIDs {
		models := ov.Omens[chID]
		modelIDs := sortedChannelNames(models)
		if base.Omens[chID] == nil {
			base.Omens[chID] = make(map[string]*WShardChannel)
		}
		for _, modelID := range modelIDs {
			if _, exists := base.Omens[chID][modelID]; exists && !allowOverride {
				return fmt.Errorf("%w: %s already exists", ErrOverlayConflict, OmenBlockName(chID, modelID))
			}
			base.Omens[chID][modelID] = models[modelID]
		}
	}

	if base.Uncerts == nil {
		base.Uncerts = make(map[string]*WShardChannel)
	}
	for _, block := range sortedChannelNames(ov.Uncerts) {
		if _, exists := base.Uncerts[block]; exists && !allowOverride {
			return fmt.Errorf("%w: %s already exists", ErrOverlayConflict, block)
		}
		base.Uncerts[block] = ov.Uncerts[block]
	}

	if base.Residuals == nil {
		base.Residuals = make(map[string]*WShardResidual)
	}
	resKeys := make([]string, 0, len(ov.Residuals))
	for chID := range ov.Residuals {
		resKeys = append(resKeys, chID)
	}
	sort.Strings(resKeys)
	for _, chID := range resKeys {
		if _, exists := base.Residuals[chID]; exists && !allowOverride {
			return fmt.Errorf("%w: %s already exists", ErrOverlayConflict, ResidualSign2ndDiffBlockName(chID))
		}
		base.Residuals[chID] = ov.Residuals[chID]
	}

	if len(ov.Events) > 0 {
		if base.Events == nil {
			base.Events = make(map[string]*WShardEventTrack)
		}
		evKeys := make([]string, 0, len(ov.Events))
		for k := range ov.Events {
			evKeys = append(evKeys, k)
		}
		sort.Strings(evKeys)
		for _, k := range evKeys {
			if _, exists := base.Events[k]; exists && !allowOverride {
				return fmt.Errorf("%w: event/%s already exists", ErrOverlayConflict, k)
			}
			base.Events[k] = ov.Events[k]
		}
	}

	if len(ov.Rewards) > 0 {
		if len(base.Rewards) > 0 && !allowOverride {
			return fmt.Errorf("%w: reward already exists", ErrOverlayConflict)
		}
		base.Rewards = ov.Rewards
	}
	if len(ov.Terminations) > 0 {
		if len(base.Terminations) > 0 && !allowOverride {
			return fmt.Errorf("%w: done already exists", ErrOverlayConflict)
		}
		base.Terminations = ov.Terminations
	}
	if len(ov.Truncations) > 0 {
		if len(base.Truncations) > 0 && !allowOverride {
			return fmt.Errorf("%w: truncation already exists", ErrOverlayConflict)
		}
		base.Truncations = ov.Truncations
	}

	return nil
}

func openWShardFromReader(r *ShardReader, laneSet, chanSet map[string]bool) (*WShardEpisode, error) {
	if r.Header().Role != ShardRoleWShard {
		return nil, fmt.Errorf("wshard: expected role WShard (0x%02x), got %s (0x%02x)",
			uint8(ShardRoleWShard), r.Header().Role, uint8(r.Header().Role))
	}
	// Enforce ROBOTICS_V02_SPEC.md §1.1 across all index entries (even under selective lane/channel filters).
	for i := 0; i < r.EntryCount(); i++ {
		if info := r.GetEntryInfo(i); info != nil && info.ContentType() == ContentTypeVideo && info.IsCompressed() {
			return nil, fmt.Errorf("wshard: video block %s must be uncompressed", r.EntryName(i))
		}
	}

	metaRaw, err := r.ReadEntryByName("meta/wshard")
	if err != nil {
		return nil, fmt.Errorf("wshard: read meta/wshard: %w", err)
	}
	var metaBlock wshardMetaBlock
	if err := json.Unmarshal(metaRaw, &metaBlock); err != nil {
		return nil, fmt.Errorf("wshard: parse meta/wshard: %w", err)
	}
	ver := metaBlock.Version
	if ver == "" {
		ver = metaBlock.WShardVersion
	}
	if ver != "" && ver != "0.1" && ver != "0.2" {
		return nil, fmt.Errorf("wshard: unsupported meta/wshard version %q", ver)
	}

	epRaw, err := r.ReadEntryByName("meta/episode")
	if err != nil {
		return nil, fmt.Errorf("wshard: read meta/episode: %w", err)
	}
	var epMeta wshardEpisodeMeta
	if err := json.Unmarshal(epRaw, &epMeta); err != nil {
		return nil, fmt.Errorf("wshard: parse meta/episode: %w", err)
	}

	chanRaw, err := r.ReadEntryByName("meta/channels")
	if err != nil {
		return nil, fmt.Errorf("wshard: read meta/channels: %w", err)
	}

	var provenance *WShardProvenance
	if provRaw, err := r.ReadEntryByName(ProvenanceBlock); err == nil {
		provenance, err = parseProvenance(provRaw)
		if err != nil {
			return nil, err
		}
	} else if !errors.Is(err, ErrEntryNotFound) {
		return nil, fmt.Errorf("wshard: read %s: %w", ProvenanceBlock, err)
	}

	var overlayMeta *WShardOverlayMeta
	if ovRaw, err := r.ReadEntryByName(OverlayBlock); err == nil {
		overlayMeta, err = parseOverlayMeta(ovRaw)
		if err != nil {
			return nil, err
		}
	} else if !errors.Is(err, ErrEntryNotFound) {
		return nil, fmt.Errorf("wshard: read %s: %w", OverlayBlock, err)
	}

	observations := make(map[string]*WShardChannel)
	actions := make(map[string]*WShardChannel)
	parsedEntries := make(map[string]struct{})

	// Populate fallback definitions from legacy meta/wshard omen_channels /
	// uncert_channels if present (e.g. Phase-3 pusht-derived files).
	chanDefs := make(map[string]wshardChannelDef)
	for _, oc := range metaBlock.OmenChannels {
		if oc.Block != "" {
			chanDefs[oc.Block] = wshardChannelDef{
				ID:          oc.Block,
				DType:       oc.DType,
				Shape:       nonNilShape(oc.Shape),
				SignalBlock: oc.Block,
			}
		}
	}
	for _, uc := range metaBlock.UncertChannels {
		if uc.Block != "" {
			chanDefs[uc.Block] = wshardChannelDef{
				ID:          uc.Block,
				DType:       uc.DType,
				Shape:       nonNilShape(uc.Shape),
				SignalBlock: uc.Block,
			}
		}
	}

	var channelsMeta wshardChannelsMeta
	if err := json.Unmarshal(chanRaw, &channelsMeta); err == nil && channelsMeta.Channels != nil {
		for _, def := range channelsMeta.Channels {
			fullName := def.SignalBlock
			if fullName == "" {
				fullName = JoinPath("signal", def.ID)
			}
			chanDefs[fullName] = def
			if strings.HasPrefix(fullName, "omen/") || strings.HasPrefix(fullName, "uncert/") {
				continue
			}
			parsedEntries[fullName] = struct{}{}
			if !shouldLoadBlock(fullName, laneSet, chanSet) {
				continue
			}
			if r.Lookup(fullName) < 0 {
				continue
			}
			if err := readWShardChannel(r, fullName, def, laneSet, chanSet, observations, actions); err != nil {
				return nil, err
			}
		}
	} else {
		var legacy map[string]wshardChannelDef
		if err := json.Unmarshal(chanRaw, &legacy); err != nil {
			return nil, fmt.Errorf("wshard: parse meta/channels: %w", err)
		}
		for fullName, def := range legacy {
			if def.ID == "" {
				def.ID = pathRemainder(fullName)
			}
			parsedEntries[fullName] = struct{}{}
			if !shouldLoadBlock(fullName, laneSet, chanSet) {
				continue
			}
			if err := readWShardChannel(r, fullName, def, laneSet, chanSet, observations, actions); err != nil {
				return nil, err
			}
		}
	}

	// Canonical Python/TS files may only describe observation channels in metadata.
	for _, fullName := range r.ListPrefix("signal/") {
		if _, ok := parsedEntries[fullName]; ok {
			continue
		}
		if !shouldLoadBlock(fullName, laneSet, chanSet) {
			continue
		}
		if err := readWShardChannel(r, fullName, wshardChannelDef{
			ID:    pathRemainder(fullName),
			DType: "",
		}, laneSet, chanSet, observations, actions); err != nil {
			return nil, err
		}
	}
	for _, fullName := range r.ListPrefix("action/") {
		if _, ok := parsedEntries[fullName]; ok {
			continue
		}
		if !shouldLoadBlock(fullName, laneSet, chanSet) {
			continue
		}
		if err := readWShardChannel(r, fullName, wshardChannelDef{
			ID:    pathRemainder(fullName),
			DType: "",
		}, laneSet, chanSet, observations, actions); err != nil {
			return nil, err
		}
	}

	// Parse omen blocks: "omen/{channelID}/{modelID}"
	omens := make(map[string]map[string]*WShardChannel)
	for _, fullName := range r.ListPrefix("omen/") {
		if !shouldLoadBlock(fullName, laneSet, chanSet) {
			continue
		}
		rest := strings.TrimPrefix(fullName, "omen/")
		parts := strings.SplitN(rest, PathSeparator, 2)
		if len(parts) != 2 {
			continue // skip malformed
		}
		data, err := r.ReadEntryByName(fullName)
		if err != nil {
			return nil, fmt.Errorf("wshard: read %s: %w", fullName, err)
		}
		chID, modelID := parts[0], parts[1]
		if omens[chID] == nil {
			omens[chID] = make(map[string]*WShardChannel)
		}
		def := chanDefs[fullName]
		ch := &WShardChannel{
			Name:           fullName,
			DType:          declaredDType(chanDefs, fullName),
			Shape:          nonNilShape(def.Shape),
			Data:           data,
			Modality:       def.Modality,
			SamplingRateHz: def.SamplingRateHz,
			ContentType:    def.ContentType,
			TimeBlock:      def.TimeBlock,
		}
		if def.Length != nil {
			ch.Length = *def.Length
		}
		if err := attachChannelTimestamps(r, fullName, def, ch, laneSet, chanSet); err != nil {
			return nil, err
		}
		omens[chID][modelID] = ch
	}

	// Parse uncert blocks: "uncert/{channelID}/{modelID}/{type}"
	uncerts := make(map[string]*WShardChannel)
	for _, fullName := range r.ListPrefix("uncert/") {
		if !shouldLoadBlock(fullName, laneSet, chanSet) {
			continue
		}
		data, err := r.ReadEntryByName(fullName)
		if err != nil {
			return nil, fmt.Errorf("wshard: read %s: %w", fullName, err)
		}
		def := chanDefs[fullName]
		ch := &WShardChannel{
			Name:           fullName,
			DType:          declaredDType(chanDefs, fullName),
			Shape:          nonNilShape(def.Shape),
			Data:           data,
			Modality:       def.Modality,
			SamplingRateHz: def.SamplingRateHz,
			ContentType:    def.ContentType,
			TimeBlock:      def.TimeBlock,
		}
		if def.Length != nil {
			ch.Length = *def.Length
		}
		if err := attachChannelTimestamps(r, fullName, def, ch, laneSet, chanSet); err != nil {
			return nil, err
		}
		uncerts[fullName] = ch
	}

	// Parse residual blocks: "residual/{channelID}/sign2nddiff"
	residuals := make(map[string]*WShardResidual)
	for _, fullName := range r.ListPrefix("residual/") {
		if !strings.HasSuffix(fullName, "/sign2nddiff") {
			continue
		}
		if !shouldLoadBlock(fullName, laneSet, chanSet) {
			continue
		}
		data, err := r.ReadEntryByName(fullName)
		if err != nil {
			return nil, fmt.Errorf("wshard: read %s: %w", fullName, err)
		}
		chID := fullName[len("residual/") : len(fullName)-len("/sign2nddiff")]
		residuals[chID] = &WShardResidual{
			ChannelID: chID,
			Type:      "sign2nddiff",
			Data:      data,
		}
	}

	// Parse event blocks: "event/{name}"
	var events map[string]*WShardEventTrack
	for _, fullName := range r.ListPrefix("event/") {
		if !shouldLoadBlock(fullName, laneSet, chanSet) {
			continue
		}
		trackName := strings.TrimPrefix(fullName, "event/")
		raw, err := r.ReadEntryByName(fullName)
		if err != nil {
			return nil, fmt.Errorf("wshard: read %s: %w", fullName, err)
		}
		track, err := decodeEventTrack(trackName, raw)
		if err != nil {
			return nil, err
		}
		if events == nil {
			events = make(map[string]*WShardEventTrack)
		}
		events[trackName] = track
	}

	// Optional reward block
	var rewards []float32
	if shouldLoadBlock("reward", laneSet, chanSet) {
		if rewardRaw, err := r.ReadEntryByName("reward"); err == nil {
			if len(rewardRaw)%4 != 0 {
				return nil, fmt.Errorf("wshard: reward data length %d not multiple of 4", len(rewardRaw))
			}
			rewards = make([]float32, len(rewardRaw)/4)
			for i := range rewards {
				rewards[i] = math.Float32frombits(binary.LittleEndian.Uint32(rewardRaw[i*4:]))
			}
		} else if !errors.Is(err, ErrEntryNotFound) {
			return nil, fmt.Errorf("wshard: read reward: %w", err)
		}
	}

	// Optional done block
	var terminations []bool
	if shouldLoadBlock("done", laneSet, chanSet) {
		if doneRaw, err := r.ReadEntryByName("done"); err == nil {
			terminations = make([]bool, len(doneRaw))
			for i, b := range doneRaw {
				terminations[i] = b != 0
			}
		} else if !errors.Is(err, ErrEntryNotFound) {
			return nil, fmt.Errorf("wshard: read done: %w", err)
		}
	}

	// Optional truncation block
	var truncations []bool
	if shouldLoadBlock("truncation", laneSet, chanSet) {
		if truncRaw, err := r.ReadEntryByName("truncation"); err == nil {
			truncations = make([]bool, len(truncRaw))
			for i, b := range truncRaw {
				truncations[i] = b != 0
			}
		} else if !errors.Is(err, ErrEntryNotFound) {
			return nil, fmt.Errorf("wshard: read truncation: %w", err)
		}
	}

	lengthT := epMeta.resolvedLengthT()

	// Optional non-default time/ticks and time/timestamps_ns
	var ticks []int32
	var timestampsNS []int64
	if shouldLoadBlock("time/ticks", laneSet, chanSet) {
		if ticksRaw, err := r.ReadEntryByName("time/ticks"); err == nil {
			if len(ticksRaw)%4 != 0 {
				return nil, fmt.Errorf("wshard: time/ticks length %d not multiple of 4", len(ticksRaw))
			}
			parsed := make([]int32, len(ticksRaw)/4)
			nonDefault := len(parsed) != lengthT
			for i := range parsed {
				parsed[i] = int32(binary.LittleEndian.Uint32(ticksRaw[i*4:]))
				if parsed[i] != int32(i) {
					nonDefault = true
				}
			}
			if nonDefault {
				ticks = parsed
			}
		} else if !errors.Is(err, ErrEntryNotFound) {
			return nil, fmt.Errorf("wshard: read time/ticks: %w", err)
		}
	}
	if shouldLoadBlock("time/timestamps_ns", laneSet, chanSet) {
		if tsRaw, err := r.ReadEntryByName("time/timestamps_ns"); err == nil {
			timestampsNS, err = decodeTimestampsNS(tsRaw, "time/timestamps_ns")
			if err != nil {
				return nil, err
			}
		} else if !errors.Is(err, ErrEntryNotFound) {
			return nil, fmt.Errorf("wshard: read time/timestamps_ns: %w", err)
		}
	}

	var readTsRange [2]int
	if epMeta.TimestepRange != nil {
		readTsRange = *epMeta.TimestepRange
	}

	return &WShardEpisode{
		ID:               epMeta.resolvedID(),
		EnvID:            epMeta.EnvID,
		LengthT:          lengthT,
		Timebase:         resolvedEpisodeTimebase(&metaBlock, &epMeta),
		Observations:     observations,
		Actions:          actions,
		Rewards:          rewards,
		Terminations:     terminations,
		Truncations:      truncations,
		Omens:            omens,
		Uncerts:          uncerts,
		Residuals:        residuals,
		Events:           events,
		Ticks:            ticks,
		TimestampsNS:     timestampsNS,
		ChunkIndex:       epMeta.ChunkIndex,
		TotalChunks:      epMeta.TotalChunks,
		TimestepRange:    readTsRange,
		hasTimestepRange: epMeta.TimestepRange != nil,
		Metadata:         epMeta.Metadata,
		Provenance:       provenance,
		Overlay:          overlayMeta,
	}, nil
}

// ActiveEvents returns the active event segments for each timestamp in
// timestampsNS on trackName, honoring half-open [StartNS, EndNS) semantics
// (with point events StartNS == EndNS matching t == StartNS) and automatic
// Timebase.EpochNSStr normalization for absolute query timestamps.
func (ep *WShardEpisode) ActiveEvents(trackName string, timestampsNS []int64) ([][]WShardEventSegment, error) {
	if ep == nil {
		return nil, fmt.Errorf("wshard: episode is nil")
	}
	track, ok := ep.Events[trackName]
	if !ok || track == nil {
		return nil, fmt.Errorf("wshard: event track %q not found", trackName)
	}

	queryTS := timestampsNS
	if queryTS == nil {
		if len(ep.TimestampsNS) > 0 {
			queryTS = ep.TimestampsNS
		} else if ep.LengthT == 0 {
			return [][]WShardEventSegment{}, nil
		} else if ep.Timebase.TickHz > 0 {
			queryTS = make([]int64, ep.LengthT)
			step := 1e9 / ep.Timebase.TickHz
			for i := 0; i < ep.LengthT; i++ {
				queryTS[i] = int64(math.RoundToEven(float64(i) * step))
			}
		} else {
			return nil, fmt.Errorf("wshard: no timestamps available to evaluate ActiveEvents(%q)", trackName)
		}
	}

	var epochShift int64
	if ep.Timebase.EpochNSStr != "" && len(queryTS) > 0 {
		epochNS, err := strconv.ParseInt(ep.Timebase.EpochNSStr, 10, 64)
		if err != nil {
			return nil, fmt.Errorf("wshard: invalid epoch_ns_str %q: %w", ep.Timebase.EpochNSStr, err)
		}
		if epochNS > 0 {
			minTS := queryTS[0]
			for _, t := range queryTS[1:] {
				if t < minTS {
					minTS = t
				}
			}
			if minTS >= epochNS/2 {
				epochShift = epochNS
			}
		}
	}

	out := make([][]WShardEventSegment, len(queryTS))
	for i, rawT := range queryTS {
		t := rawT - epochShift
		active := make([]WShardEventSegment, 0)
		for _, seg := range track.Segments {
			if (seg.StartNS == seg.EndNS && t == seg.StartNS) || (seg.StartNS <= t && t < seg.EndNS) {
				active = append(active, seg)
			}
		}
		out[i] = active
	}
	return out, nil
}

// ============================================================
// Selective filter & helpers
// ============================================================

func firstPathSegment(s string) string {
	seg, _, ok := strings.Cut(s, PathSeparator)
	if !ok {
		return s
	}
	return seg
}

// shouldLoadBlock evaluates intersection semantics for laneSet and chanSet
// per ROBOTICS_V02_SPEC.md §3.2 before seeking or decompressing payload blocks.
func shouldLoadBlock(fullName string, laneSet, chanSet map[string]bool) bool {
	if strings.HasPrefix(fullName, "meta/") {
		return true
	}

	// 1. Determine canonical lane
	var lane string
	switch {
	case strings.HasPrefix(fullName, "signal/"), strings.HasPrefix(fullName, "index/"):
		lane = "signal"
	case strings.HasPrefix(fullName, "action/"):
		lane = "action"
	case fullName == "reward":
		lane = "reward"
	case fullName == "done" || fullName == "truncation":
		lane = "done"
	case strings.HasPrefix(fullName, "omen/"):
		lane = "omen"
	case strings.HasPrefix(fullName, "uncert/"):
		lane = "uncert"
	case strings.HasPrefix(fullName, "residual/"):
		lane = "residual"
	case strings.HasPrefix(fullName, "event/"):
		lane = "event"
	case strings.HasPrefix(fullName, "time/"):
		lane = "time"
	default:
		// Custom user namespace: excluded if explicit lane filter was passed
		if laneSet != nil {
			return false
		}
		return true
	}

	if laneSet != nil && !laneSet[lane] {
		return false
	}

	// 2. Apply channel filter if present
	if chanSet == nil {
		return true
	}

	switch lane {
	case "reward", "done":
		// Controlled solely by lanes per ROBOTICS_V02_SPEC.md §3.2 rule 3.
		return true
	case "signal":
		var rem string
		if strings.HasPrefix(fullName, "signal/") {
			rem = strings.TrimPrefix(fullName, "signal/")
		} else {
			rem = strings.TrimPrefix(fullName, "index/")
		}
		return chanSet[rem] || chanSet[firstPathSegment(rem)]
	case "action":
		rem := strings.TrimPrefix(fullName, "action/")
		return chanSet[rem] || chanSet[firstPathSegment(rem)]
	case "omen":
		rem := strings.TrimPrefix(fullName, "omen/")
		return chanSet[rem] || chanSet[firstPathSegment(rem)]
	case "uncert":
		rem := strings.TrimPrefix(fullName, "uncert/")
		return chanSet[rem] || chanSet[firstPathSegment(rem)]
	case "residual":
		rem := strings.TrimPrefix(fullName, "residual/")
		if strings.HasSuffix(rem, "/sign2nddiff") {
			chID := strings.TrimSuffix(rem, "/sign2nddiff")
			if chanSet[chID] {
				return true
			}
		}
		return chanSet[rem] || chanSet[firstPathSegment(rem)]
	case "event":
		rem := strings.TrimPrefix(fullName, "event/")
		return chanSet[rem]
	case "time":
		if fullName == "time/ticks" || fullName == "time/timestamps_ns" {
			return true
		}
		// time/<lane>/<rem>
		afterTime := strings.TrimPrefix(fullName, "time/")
		_, rem, ok := strings.Cut(afterTime, PathSeparator)
		if !ok {
			return true
		}
		return chanSet[rem] || chanSet[firstPathSegment(rem)]
	default:
		return true
	}
}

func episodeTimebaseMeta(tb WShardTimebase) *wshardTimebaseJ {
	tbType := tb.Type
	if tbType == "" {
		tbType = "ticks"
	}
	meta := &wshardTimebaseJ{
		Type:       tbType,
		EpochNSStr: tb.EpochNSStr,
	}
	if tbType == "ticks" && tb.TickHz > 0 {
		meta.TickHz = tb.TickHz
		meta.DtNS = int64(math.RoundToEven(1e9 / tb.TickHz))
	}
	return meta
}

func resolvedEpisodeTimebase(meta *wshardMetaBlock, episode *wshardEpisodeMeta) WShardTimebase {
	if episode != nil && episode.Timebase != nil {
		return episode.Timebase.toPublic()
	}
	if meta != nil && meta.Timebase != nil {
		return meta.Timebase.toPublic()
	}
	return WShardTimebase{}
}

func attachChannelTimestamps(
	r *ShardReader,
	fullName string,
	def wshardChannelDef,
	ch *WShardChannel,
	laneSet, chanSet map[string]bool,
) error {
	tb := def.TimeBlock
	if tb == "" {
		candidate := JoinPath("time", fullName)
		if r.Lookup(candidate) >= 0 {
			tb = candidate
		}
	}
	if tb == "" {
		return nil
	}
	ch.TimeBlock = tb
	if !shouldLoadBlock(tb, laneSet, chanSet) {
		return nil
	}
	tsRaw, err := r.ReadEntryByName(tb)
	if err != nil {
		return fmt.Errorf("wshard: read %s: %w", tb, err)
	}
	ts, err := decodeTimestampsNS(tsRaw, tb)
	if err != nil {
		return err
	}
	if ch.VideoIndex != nil {
		if len(ts) != len(ch.VideoIndex.Entries) {
			return fmt.Errorf("wshard: %s len %d != video index frame count %d", tb, len(ts), len(ch.VideoIndex.Entries))
		}
		for i, entry := range ch.VideoIndex.Entries {
			if ts[i] != entry.PTSNS {
				return fmt.Errorf("wshard: %s[%d]=%d != video index pts_ns %d", tb, i, ts[i], entry.PTSNS)
			}
		}
	}
	ch.TimestampsNS = ts
	return nil
}

func readWShardChannel(
	r *ShardReader,
	fullName string,
	def wshardChannelDef,
	laneSet, chanSet map[string]bool,
	observations map[string]*WShardChannel,
	actions map[string]*WShardChannel,
) error {
	entryIdx := r.Lookup(fullName)
	if entryIdx < 0 {
		return fmt.Errorf("wshard: read %s: %w", fullName, ErrEntryNotFound)
	}
	entryInfo := r.GetEntryInfo(entryIdx)
	isVideo := def.Video != nil || def.IndexBlock != "" || strings.HasPrefix(def.ContentType, "video/") || (entryInfo != nil && entryInfo.ContentType() == ContentTypeVideo)
	if isVideo && entryInfo != nil && entryInfo.IsCompressed() {
		return fmt.Errorf("wshard: video block %s must be uncompressed", fullName)
	}

	data, err := r.ReadEntry(entryIdx)
	if err != nil {
		return fmt.Errorf("wshard: read %s: %w", fullName, err)
	}
	prefix, name, ok := splitNamespace(fullName)
	if !ok {
		return fmt.Errorf("wshard: unexpected channel path %q", fullName)
	}
	if def.ID != "" {
		name = def.ID
	}

	shape := def.Shape
	if def.DType != "" && shape == nil {
		shape = []int{}
	}

	ch := &WShardChannel{
		Name:           name,
		DType:          canonicalDType(def.DType),
		Shape:          shape,
		Data:           data,
		Modality:       def.Modality,
		SamplingRateHz: def.SamplingRateHz,
		ContentType:    def.ContentType,
		TimeBlock:      def.TimeBlock,
		Video:          def.Video,
	}
	if def.Length != nil {
		ch.Length = *def.Length
	}

	if isVideo {
		if def.Video != nil {
			if _, err := validateVideoMeta(def.Video); err != nil {
				return fmt.Errorf("wshard: invalid video metadata for %s: %w", fullName, err)
			}
		}
		idxBlock := def.IndexBlock
		if idxBlock == "" {
			idxBlock = JoinPath("index", strings.TrimPrefix(fullName, "signal/"))
		}
		idxRaw, err := r.ReadEntryByName(idxBlock)
		if err != nil {
			return fmt.Errorf("wshard: read video index %s: %w", idxBlock, err)
		}
		vidx, err := DecodeVideoIndex(idxRaw, uint64(len(data)))
		if err != nil {
			return fmt.Errorf("wshard: decode %s: %w", idxBlock, err)
		}
		ch.VideoIndex = vidx
		if ch.Length == 0 {
			ch.Length = len(vidx.Entries)
		} else if ch.Length != len(vidx.Entries) {
			return fmt.Errorf("wshard: channel %s metadata length %d != WVID frame_count %d", fullName, ch.Length, len(vidx.Entries))
		}
	}

	if err := attachChannelTimestamps(r, fullName, def, ch, laneSet, chanSet); err != nil {
		return err
	}

	switch prefix {
	case "signal":
		observations[name] = ch
	case "action":
		actions[name] = ch
	default:
		return fmt.Errorf("wshard: unknown channel prefix %q", prefix)
	}
	return nil
}

func splitNamespace(name string) (prefix string, remainder string, ok bool) {
	prefix, remainder, ok = strings.Cut(name, PathSeparator)
	if !ok || prefix == "" || remainder == "" {
		return "", "", false
	}
	return prefix, remainder, true
}

func pathRemainder(name string) string {
	_, remainder, ok := splitNamespace(name)
	if !ok {
		return name
	}
	return remainder
}

// declaredDType is the dtype meta/channels gives a block, defaulting to u8 --
// raw bytes, which is what a block with no declaration is. The Python reader
// falls back the same way, and the fallback is written back into the seal.
func declaredDType(defs map[string]wshardChannelDef, block string) string {
	if dt := defs[block].DType; dt != "" {
		return canonicalDType(dt)
	}
	return "u8"
}

func sortedChannelNames(channels map[string]*WShardChannel) []string {
	names := make([]string, 0, len(channels))
	for name := range channels {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func canonicalDType(dtype string) string {
	switch strings.ToLower(dtype) {
	case "bool":
		return "bool"
	case "u8", "uint8":
		return "u8"
	case "i8", "int8":
		return "i8"
	case "u16", "uint16":
		return "u16"
	case "i16", "int16":
		return "i16"
	case "f16", "float16":
		return "f16"
	case "bf16", "bfloat16":
		return "bf16"
	case "u32", "uint32":
		return "u32"
	case "i32", "int32":
		return "i32"
	case "f32", "float32":
		return "f32"
	case "u64", "uint64":
		return "u64"
	case "i64", "int64":
		return "i64"
	case "f64", "float64":
		return "f64"
	default:
		return dtype
	}
}

// dtypeSizeBytes returns the byte size for a dtype string.
// Returns 0 for unknown dtypes.
func dtypeSizeBytes(dtype string) int {
	switch canonicalDType(dtype) {
	case "bool":
		return 1
	case "u8", "i8":
		return 1
	case "u16", "i16", "f16", "bf16":
		return 2
	case "u32", "i32", "f32":
		return 4
	case "u64", "i64", "f64":
		return 8
	default:
		return 0
	}
}

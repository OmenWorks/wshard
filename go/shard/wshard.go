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
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
)

// ============================================================
// Public types
// ============================================================

// WShardEpisode is the top-level structure for a single episode.
type WShardEpisode struct {
	ID               string
	EnvID            string
	LengthT          int
	Timebase         WShardTimebase
	Observations     map[string]*WShardChannel
	Actions          map[string]*WShardChannel
	Rewards          []float32
	Terminations     []bool
	Truncations      []bool                               // optional "truncation" block
	Omens            map[string]map[string]*WShardChannel // [channelID][modelID] → data
	Uncerts          map[string]*WShardChannel            // full block name → data
	Residuals        map[string]*WShardResidual           // channelID → packed bits
	Ticks            []int32                              // optional explicit tick indices (defaults to 0..LengthT-1)
	TimestampsNS     []int64                              // optional time/timestamps_ns
	ChunkIndex       *int                                 // nil if not chunked
	TotalChunks      *int
	TimestepRange    [2]int
	hasTimestepRange bool
	Metadata         map[string]any
	Provenance       *WShardProvenance // nil means the block is not written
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
	Modality       string   // empty if N/A
	SamplingRateHz *float64 // nil if unset
	ContentType    string   // empty if unset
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

// OpenWShardOptions configures selective pre-seek / pre-decompression reading.
type OpenWShardOptions struct {
	Channels []string // nil = load all channels
	Lanes    []string // nil = load all lanes; validated against CanonicalLanes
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

// WShardMetaVersion is meta/wshard's "version". It names the metadata schema,
// not the binary container revision in the header, and must match the Python
// writer's WSHARD_VERSION: the block is inside the seal.
const WShardMetaVersion = "0.1"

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
	ID             string   `json:"id,omitempty"`
	DType          string   `json:"dtype"`
	Shape          []int    `json:"shape"`
	Modality       string   `json:"modality,omitempty"`
	SignalBlock    string   `json:"signal_block,omitempty"`
	SamplingRateHz *float64 `json:"sampling_rate_hz,omitempty"`
	ContentType    string   `json:"content_type,omitempty"`
}

type wshardChannelsMeta struct {
	Channels []wshardChannelDef `json:"channels"`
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

// ============================================================
// Writer
// ============================================================

// CreateWShard writes a WShardEpisode to a new uncompressed shard file at path.
func CreateWShard(path string, ep *WShardEpisode) error {
	return CreateWShardWithOptions(path, ep, CreateWShardOptions{})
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

	// meta/wshard
	metaJSON, err := canonicalJSON(map[string]any{
		"endianness":     "little",
		"format":         "W-SHARD",
		"residual_edges": "pad",
		"version":        WShardMetaVersion,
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
		Channels: make([]wshardChannelDef, 0, len(ep.Observations)+len(ep.Actions)),
	}
	for _, name := range sortedChannelNames(ep.Observations) {
		ch := ep.Observations[name]
		channelsMeta.Channels = append(channelsMeta.Channels, wshardChannelDef{
			ID:             name,
			DType:          canonicalDType(ch.DType),
			Shape:          nonNilShape(ch.Shape),
			Modality:       ch.Modality,
			SignalBlock:    JoinPath("signal", name),
			SamplingRateHz: ch.SamplingRateHz,
			ContentType:    ch.ContentType,
		})
	}
	for _, name := range sortedChannelNames(ep.Actions) {
		ch := ep.Actions[name]
		channelsMeta.Channels = append(channelsMeta.Channels, wshardChannelDef{
			ID:             name,
			DType:          canonicalDType(ch.DType),
			Shape:          nonNilShape(ch.Shape),
			Modality:       ch.Modality,
			SignalBlock:    JoinPath("action", name),
			SamplingRateHz: ch.SamplingRateHz,
			ContentType:    ch.ContentType,
		})
	}
	// omen/ and uncert/ blocks are bare tensor bytes; meta/channels is where
	// their dtype and shape are declared, same as every other channel. Sorted by
	// block name so a Go map's iteration order never reaches the seal.
	omenBlocks := map[string]*WShardChannel{}
	for chID, models := range ep.Omens {
		for modelID, ch := range models {
			omenBlocks[OmenBlockName(chID, modelID)] = ch
		}
	}
	sortedOmenNames := sortedChannelNames(omenBlocks)
	for _, block := range sortedOmenNames {
		ch := omenBlocks[block]
		channelsMeta.Channels = append(channelsMeta.Channels, wshardChannelDef{
			ID:             block,
			DType:          canonicalDType(ch.DType),
			Shape:          nonNilShape(ch.Shape),
			Modality:       ch.Modality,
			SignalBlock:    block,
			SamplingRateHz: ch.SamplingRateHz,
			ContentType:    ch.ContentType,
		})
	}
	sortedUncertNames := sortedChannelNames(ep.Uncerts)
	for _, block := range sortedUncertNames {
		ch := ep.Uncerts[block]
		channelsMeta.Channels = append(channelsMeta.Channels, wshardChannelDef{
			ID:             block,
			DType:          canonicalDType(ch.DType),
			Shape:          nonNilShape(ch.Shape),
			Modality:       ch.Modality,
			SignalBlock:    block,
			SamplingRateHz: ch.SamplingRateHz,
			ContentType:    ch.ContentType,
		})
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

	// signal/*
	for _, name := range sortedChannelNames(ep.Observations) {
		ch := ep.Observations[name]
		if err := put(JoinPath("signal", name), ch.Data, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write signal/%s: %w", name, err)
		}
	}

	// action/*
	for _, name := range sortedChannelNames(ep.Actions) {
		ch := ep.Actions[name]
		if err := put(JoinPath("action", name), ch.Data, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write action/%s: %w", name, err)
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

	// time/ticks
	if len(ep.Ticks) > 0 {
		ticksBuf := make([]byte, len(ep.Ticks)*4)
		for i, tick := range ep.Ticks {
			binary.LittleEndian.PutUint32(ticksBuf[i*4:], uint32(tick))
		}
		if err := put("time/ticks", ticksBuf, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write time/ticks: %w", err)
		}
	} else if ep.LengthT > 0 {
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
		tsBuf := make([]byte, len(ep.TimestampsNS)*8)
		for i, ts := range ep.TimestampsNS {
			binary.LittleEndian.PutUint64(tsBuf[i*8:], uint64(ts))
		}
		if err := put("time/timestamps_ns", tsBuf, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write time/timestamps_ns: %w", err)
		}
	}

	// omen blocks (sorted for deterministic layout)
	for _, blockName := range sortedOmenNames {
		ch := omenBlocks[blockName]
		if err := put(blockName, ch.Data, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write %s: %w", blockName, err)
		}
	}

	// uncert blocks (sorted for deterministic layout)
	for _, blockName := range sortedUncertNames {
		ch := ep.Uncerts[blockName]
		if err := put(blockName, ch.Data, ContentTypeUnknown); err != nil {
			cleanup()
			return fmt.Errorf("wshard: write %s: %w", blockName, err)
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

// OpenWShardWithOptions reads a WShard file, evaluating lane and channel
// filters against the index before reading or decompressing payload blocks.
func OpenWShardWithOptions(path string, opts OpenWShardOptions) (*WShardEpisode, error) {
	var laneSet map[string]bool
	if opts.Lanes != nil {
		laneSet = make(map[string]bool, len(opts.Lanes))
		for _, lane := range opts.Lanes {
			if !CanonicalLanes[lane] {
				return nil, fmt.Errorf(
					"wshard: unknown lane %q (valid lanes: signal, action, reward, done, omen, uncert, residual, event, time)",
					lane,
				)
			}
			laneSet[lane] = true
		}
	}
	var chanSet map[string]bool
	if opts.Channels != nil {
		chanSet = make(map[string]bool, len(opts.Channels))
		for _, ch := range opts.Channels {
			chanSet[ch] = true
		}
	}

	r, err := OpenShard(path)
	if err != nil {
		return nil, fmt.Errorf("wshard: open: %w", err)
	}
	defer r.Close()

	if r.Header().Role != ShardRoleWShard {
		return nil, fmt.Errorf("wshard: expected role WShard (0x%02x), got %s (0x%02x)",
			uint8(ShardRoleWShard), r.Header().Role, uint8(r.Header().Role))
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
			if err := readWShardChannel(r, fullName, def, observations, actions); err != nil {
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
			if err := readWShardChannel(r, fullName, def, observations, actions); err != nil {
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
		}, observations, actions); err != nil {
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
		}, observations, actions); err != nil {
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
		omens[chID][modelID] = &WShardChannel{
			Name:           fullName,
			DType:          declaredDType(chanDefs, fullName),
			Shape:          nonNilShape(def.Shape),
			Data:           data,
			Modality:       def.Modality,
			SamplingRateHz: def.SamplingRateHz,
			ContentType:    def.ContentType,
		}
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
		uncerts[fullName] = &WShardChannel{
			Name:           fullName,
			DType:          declaredDType(chanDefs, fullName),
			Shape:          nonNilShape(def.Shape),
			Data:           data,
			Modality:       def.Modality,
			SamplingRateHz: def.SamplingRateHz,
			ContentType:    def.ContentType,
		}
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
			if len(tsRaw)%8 != 0 {
				return nil, fmt.Errorf("wshard: time/timestamps_ns length %d not multiple of 8", len(tsRaw))
			}
			timestampsNS = make([]int64, len(tsRaw)/8)
			for i := range timestampsNS {
				timestampsNS[i] = int64(binary.LittleEndian.Uint64(tsRaw[i*8:]))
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
		Ticks:            ticks,
		TimestampsNS:     timestampsNS,
		ChunkIndex:       epMeta.ChunkIndex,
		TotalChunks:      epMeta.TotalChunks,
		TimestepRange:    readTsRange,
		hasTimestepRange: epMeta.TimestepRange != nil,
		Metadata:         epMeta.Metadata,
		Provenance:       provenance,
	}, nil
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

func readWShardChannel(
	r *ShardReader,
	fullName string,
	def wshardChannelDef,
	observations map[string]*WShardChannel,
	actions map[string]*WShardChannel,
) error {
	data, err := r.ReadEntryByName(fullName)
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

// wshard_chunked.go — Chunked episode support for W-SHARD.
//
// Enables episodes spanning multiple shard files. Each chunk is a normal
// sealed wshard file. A manifest shard (role=0x04) indexes all chunks with
// URIs, SHA-256 hashes, episode identities (64-hex), and timestep ranges.
// Chunks form a cryptographic chain via prev_identity in meta/provenance.
package shard

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// ChunkEntry describes one chunk in a manifest.
type ChunkEntry struct {
	ChunkIndex    int    `json:"chunk_index"`
	URI           string `json:"uri"`
	SHA256        string `json:"sha256"`
	Identity      string `json:"identity"`
	TimestepRange [2]int `json:"timestep_range"`
	LengthT       int    `json:"length_T"`
	TotalChunks   int    `json:"total_chunks,omitempty"`
}

// ChunkManifest describes all chunks of a chunked episode.
type ChunkManifest struct {
	EpisodeID      string       `json:"episode_id"`
	EnvID          string       `json:"env_id"`
	TotalChunks    int          `json:"total_chunks"`
	Chunks         []ChunkEntry `json:"chunks"`
	TotalTimesteps int          `json:"total_timesteps"`
}

// AddChunk appends a chunk entry and updates total timesteps and chunk count.
func (m *ChunkManifest) AddChunk(e ChunkEntry) {
	m.Chunks = append(m.Chunks, e)
	m.TotalTimesteps += e.LengthT
	m.TotalChunks = len(m.Chunks)
}

// ToJSON serializes the manifest to canonical JSON bytes matching Python's
// ChunkManifest.to_json() byte-for-byte.
func (m *ChunkManifest) ToJSON() ([]byte, error) {
	chunks := m.Chunks
	if chunks == nil {
		chunks = []ChunkEntry{}
	}
	totalChunks := m.TotalChunks
	if totalChunks == 0 {
		totalChunks = len(chunks)
	}
	doc := ChunkManifest{
		EpisodeID:      m.EpisodeID,
		EnvID:          m.EnvID,
		TotalChunks:    totalChunks,
		Chunks:         chunks,
		TotalTimesteps: m.TotalTimesteps,
	}
	return MarshalCanonJSON(doc)
}

// ChunkManifestFromJSON deserializes a manifest from JSON bytes.
func ChunkManifestFromJSON(data []byte) (*ChunkManifest, error) {
	var m ChunkManifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("wshard chunked: parse manifest: %w", err)
	}
	if m.Chunks == nil {
		m.Chunks = []ChunkEntry{}
	}
	if m.TotalChunks == 0 {
		m.TotalChunks = len(m.Chunks)
	}
	return &m, nil
}

// ChunkedEpisodeWriter splits long episodes into multiple chained chunk files.
type ChunkedEpisodeWriter struct {
	basePath     string
	episodeID    string
	chunkSizeT   int
	compression  CompressType
	manifest     *ChunkManifest
	chunkCount   int
	prevIdentity string
}

// NewChunkedEpisodeWriter creates a new chunked episode writer.
func NewChunkedEpisodeWriter(basePath, episodeID string, chunkSizeT int) *ChunkedEpisodeWriter {
	return &ChunkedEpisodeWriter{
		basePath:   basePath,
		episodeID:  episodeID,
		chunkSizeT: chunkSizeT,
		manifest: &ChunkManifest{
			EpisodeID: episodeID,
			Chunks:    []ChunkEntry{},
		},
	}
}

// SetCompression configures per-chunk compression (NONE, ZSTD, or LZ4).
func (w *ChunkedEpisodeWriter) SetCompression(comp CompressType) {
	w.compression = comp
}

// Manifest returns the in-memory ChunkManifest accumulated so far.
func (w *ChunkedEpisodeWriter) Manifest() *ChunkManifest {
	return w.manifest
}

func (w *ChunkedEpisodeWriter) chunkFilename(index int) string {
	return fmt.Sprintf("%s_chunk_%04d.wshard", w.episodeID, index)
}

// WriteChunk writes a single chunk episode to disk, chaining prev_identity in
// meta/provenance and recording both SHA-256 and 64-hex Identity in the manifest.
// Returns the path to the written chunk file.
func (w *ChunkedEpisodeWriter) WriteChunk(ep *WShardEpisode) (string, error) {
	if ep == nil {
		return "", fmt.Errorf("wshard chunked: chunk episode is nil")
	}
	chunkIndex := w.chunkCount
	if ep.ChunkIndex != nil {
		chunkIndex = *ep.ChunkIndex
	} else {
		ep.ChunkIndex = &chunkIndex
	}

	if w.manifest.EnvID == "" && ep.EnvID != "" {
		w.manifest.EnvID = ep.EnvID
	}

	// Compute timestep range before writing so provenance sequence bounds match.
	tsRange := ep.TimestepRange
	if tsRange == [2]int{0, 0} && ep.LengthT > 0 {
		globalStart := chunkIndex * w.chunkSizeT
		tsRange = [2]int{globalStart, globalStart + ep.LengthT - 1}
	}

	// Copy episode struct and wire prev_identity into meta/provenance before sealing.
	chunkEp := *ep
	chunkEp.ChunkIndex = &chunkIndex
	chunkEp.TimestepRange = tsRange
	if ep.Provenance != nil {
		provCopy := *ep.Provenance
		if ep.Provenance.Source != nil {
			src := make(map[string]string, len(ep.Provenance.Source))
			for k, v := range ep.Provenance.Source {
				src[k] = v
			}
			provCopy.Source = src
		}
		if provCopy.PrevIdentity == "" && w.prevIdentity != "" {
			provCopy.PrevIdentity = w.prevIdentity
		}
		chunkEp.Provenance = &provCopy
	} else {
		chunkEp.Provenance = &WShardProvenance{
			FirstSeq:     int64(tsRange[0]),
			LastSeq:      int64(tsRange[1]),
			PrevIdentity: w.prevIdentity,
		}
	}

	if err := os.MkdirAll(w.basePath, 0755); err != nil {
		return "", fmt.Errorf("wshard chunked: mkdir: %w", err)
	}

	filename := w.chunkFilename(chunkIndex)
	chunkPath := filepath.Join(w.basePath, filename)

	if err := CreateWShardWithOptions(chunkPath, &chunkEp, CreateWShardOptions{
		Compression: w.compression,
	}); err != nil {
		return "", fmt.Errorf("wshard chunked: write chunk %d: %w", chunkIndex, err)
	}

	// Compute file SHA-256 and sealed content identity (64-hex).
	data, err := os.ReadFile(chunkPath)
	if err != nil {
		return "", fmt.Errorf("wshard chunked: read chunk for hash: %w", err)
	}
	hash := sha256.Sum256(data)
	hashStr := hex.EncodeToString(hash[:])

	identity, err := EpisodeIdentity(chunkPath)
	if err != nil {
		return "", fmt.Errorf("wshard chunked: read chunk identity: %w", err)
	}
	w.prevIdentity = identity

	w.manifest.AddChunk(ChunkEntry{
		ChunkIndex:    chunkIndex,
		URI:           filename,
		SHA256:        hashStr,
		Identity:      identity,
		TimestepRange: tsRange,
		LengthT:       ep.LengthT,
	})
	if chunkIndex+1 > w.chunkCount {
		w.chunkCount = chunkIndex + 1
	}

	return chunkPath, nil
}

// WriteEpisodeChunked splits a full episode into chunks across all lanes
// (Observations, Actions, Rewards, Terminations, Truncations, Omens, Uncerts,
// Residuals, TimestampsNS) and writes all of them with prev_identity chaining.
func (w *ChunkedEpisodeWriter) WriteEpisodeChunked(ep *WShardEpisode) ([]string, error) {
	if ep == nil {
		return nil, fmt.Errorf("wshard chunked: episode is nil")
	}
	if w.chunkSizeT <= 0 {
		return nil, fmt.Errorf("wshard chunked: chunkSizeT must be > 0, got %d", w.chunkSizeT)
	}
	T := ep.LengthT
	if T <= 0 {
		return nil, nil
	}
	if w.manifest.EnvID == "" && ep.EnvID != "" {
		w.manifest.EnvID = ep.EnvID
	}

	totalChunks := (T + w.chunkSizeT - 1) / w.chunkSizeT
	paths := make([]string, 0, totalChunks)

	for ci := 0; ci < totalChunks; ci++ {
		startT := ci * w.chunkSizeT
		endT := startT + w.chunkSizeT
		if endT > T {
			endT = T
		}
		chunkLen := endT - startT

		var metaCopy map[string]any
		if len(ep.Metadata) > 0 {
			metaCopy = make(map[string]any, len(ep.Metadata))
			for k, v := range ep.Metadata {
				metaCopy[k] = v
			}
		}

		var chunkProv *WShardProvenance
		if ep.Provenance != nil {
			base := ep.Provenance
			srcCopy := make(map[string]string, len(base.Source))
			for k, v := range base.Source {
				srcCopy[k] = v
			}
			startState := ""
			if ci == 0 {
				startState = base.StartState
			}
			endState := ""
			if ci == totalChunks-1 {
				endState = base.EndState
			}
			prevID := ""
			if ci == 0 {
				prevID = base.PrevIdentity
			}
			chunkProv = &WShardProvenance{
				RunID:        base.RunID,
				Epoch:        base.Epoch,
				FirstSeq:     base.FirstSeq + int64(startT),
				LastSeq:      base.FirstSeq + int64(endT-1),
				StartState:   startState,
				EndState:     endState,
				PrevIdentity: prevID, // non-first chunks linked in WriteChunk
				Source:       srcCopy,
			}
		}

		idx := ci
		total := totalChunks
		chunk := &WShardEpisode{
			ID:            ep.ID,
			EnvID:         ep.EnvID,
			LengthT:       chunkLen,
			Timebase:      ep.Timebase,
			Observations:  sliceChannels(ep.Observations, startT, endT),
			Actions:       sliceChannels(ep.Actions, startT, endT),
			Rewards:       sliceFloat32(ep.Rewards, startT, endT),
			Terminations:  sliceBools(ep.Terminations, startT, endT),
			Truncations:   sliceBools(ep.Truncations, startT, endT),
			Omens:         sliceOmens(ep.Omens, startT, endT),
			Uncerts:       sliceChannels(ep.Uncerts, startT, endT),
			Residuals:     sliceResiduals(ep.Residuals, T, startT, endT),
			TimestampsNS:  sliceInt64(ep.TimestampsNS, startT, endT),
			ChunkIndex:    &idx,
			TotalChunks:   &total,
			TimestepRange: [2]int{startT, endT - 1},
			Metadata:      metaCopy,
			Provenance:    chunkProv,
		}

		path, err := w.WriteChunk(chunk)
		if err != nil {
			return paths, err
		}
		paths = append(paths, path)
	}
	return paths, nil
}

// FinalizeManifest writes the manifest shard file (role=0x04) with canonical JSON.
// Returns the path to the manifest file.
func (w *ChunkedEpisodeWriter) FinalizeManifest() (string, error) {
	total := len(w.manifest.Chunks)
	w.manifest.TotalChunks = total
	for i := range w.manifest.Chunks {
		w.manifest.Chunks[i].TotalChunks = total
	}

	if err := os.MkdirAll(w.basePath, 0755); err != nil {
		return "", fmt.Errorf("wshard chunked: mkdir: %w", err)
	}

	manifestPath := filepath.Join(w.basePath, w.episodeID+"_manifest.wshard")
	manifestJSON, err := w.manifest.ToJSON()
	if err != nil {
		return "", fmt.Errorf("wshard chunked: marshal manifest: %w", err)
	}

	mw, err := NewShardWriter(manifestPath, ShardRoleManifest)
	if err != nil {
		return "", fmt.Errorf("wshard chunked: create manifest writer: %w", err)
	}
	if err := mw.WriteEntryTyped("meta/manifest", manifestJSON, ContentTypeJSON); err != nil {
		mw.Close()
		os.Remove(manifestPath)
		return "", fmt.Errorf("wshard chunked: write manifest entry: %w", err)
	}
	if err := mw.Close(); err != nil {
		return "", fmt.Errorf("wshard chunked: close manifest: %w", err)
	}

	return manifestPath, nil
}

// ChunkedEpisodeReader reads a chunked episode from a manifest shard.
type ChunkedEpisodeReader struct {
	manifestPath string
	baseDir      string
	manifest     *ChunkManifest
}

// NewChunkedEpisodeReader creates a new chunked episode reader.
func NewChunkedEpisodeReader(manifestPath string) *ChunkedEpisodeReader {
	return &ChunkedEpisodeReader{
		manifestPath: manifestPath,
		baseDir:      filepath.Dir(manifestPath),
	}
}

// LoadManifest reads and parses the manifest shard.
func (r *ChunkedEpisodeReader) LoadManifest() (*ChunkManifest, error) {
	reader, err := OpenShard(r.manifestPath)
	if err != nil {
		return nil, fmt.Errorf("wshard chunked: open manifest: %w", err)
	}
	defer reader.Close()

	if reader.Header().Role != ShardRoleManifest {
		return nil, fmt.Errorf("wshard chunked: expected role Manifest (0x04), got 0x%02x",
			uint8(reader.Header().Role))
	}

	data, err := reader.ReadEntryByName("meta/manifest")
	if err != nil {
		return nil, fmt.Errorf("wshard chunked: read meta/manifest: %w", err)
	}

	r.manifest, err = ChunkManifestFromJSON(data)
	if err != nil {
		return nil, err
	}
	return r.manifest, nil
}

func resolveChunkPath(baseDir, uri string) (string, error) {
	if uri == "" {
		return "", fmt.Errorf("wshard chunked: empty chunk URI")
	}
	if filepath.IsAbs(uri) {
		return "", fmt.Errorf("wshard chunked: absolute chunk URI %q not allowed", uri)
	}
	cleanBase := filepath.Clean(baseDir)
	joined := filepath.Clean(filepath.Join(cleanBase, uri))
	rel, err := filepath.Rel(cleanBase, joined)
	if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("wshard chunked: chunk URI %q escapes manifest directory", uri)
	}
	realBase, err := filepath.EvalSymlinks(cleanBase)
	if err != nil {
		return "", fmt.Errorf("wshard chunked: resolve manifest directory %q: %w", cleanBase, err)
	}
	realTarget, err := filepath.EvalSymlinks(joined)
	if err != nil {
		return "", fmt.Errorf("wshard chunked: resolve chunk URI %q: %w", uri, err)
	}
	realRel, err := filepath.Rel(realBase, realTarget)
	if err != nil || realRel == "." || realRel == ".." || strings.HasPrefix(realRel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("wshard chunked: chunk URI %q escapes manifest directory", uri)
	}
	return realTarget, nil
}

func verifyChunkEntryOnDisk(chunkPath string, chunk ChunkEntry) (string, error) {
	if chunk.Identity != "" {
		return VerifyIdentityAgainst(chunkPath, chunk.Identity)
	}
	id, err := VerifyIdentity(chunkPath)
	if err != nil {
		return "", err
	}
	if chunk.SHA256 != "" {
		raw, err := os.ReadFile(chunkPath)
		if err != nil {
			return "", err
		}
		sum := sha256.Sum256(raw)
		gotSHA := hex.EncodeToString(sum[:])
		if gotSHA != strings.ToLower(chunk.SHA256) {
			return "", fmt.Errorf("wshard chunked: chunk %d sha256 mismatch: expected %s, got %s",
				chunk.ChunkIndex, chunk.SHA256, gotSHA)
		}
	}
	return id, nil
}

// LoadChunk loads and verifies a specific chunk by index.
func (r *ChunkedEpisodeReader) LoadChunk(index int) (*WShardEpisode, error) {
	if r.manifest == nil {
		if _, err := r.LoadManifest(); err != nil {
			return nil, err
		}
	}

	for _, chunk := range r.manifest.Chunks {
		if chunk.ChunkIndex == index {
			chunkPath, err := resolveChunkPath(r.baseDir, chunk.URI)
			if err != nil {
				return nil, err
			}
			if _, err := verifyChunkEntryOnDisk(chunkPath, chunk); err != nil {
				return nil, fmt.Errorf("wshard chunked: verify chunk %d: %w", index, err)
			}
			return OpenWShard(chunkPath)
		}
	}
	return nil, fmt.Errorf("wshard chunked: chunk %d not found in manifest", index)
}

// IterChunks verifies and calls fn for each chunk in ascending index order.
func (r *ChunkedEpisodeReader) IterChunks(fn func(*WShardEpisode) error) error {
	if r.manifest == nil {
		if _, err := r.LoadManifest(); err != nil {
			return err
		}
	}

	sorted := make([]ChunkEntry, len(r.manifest.Chunks))
	copy(sorted, r.manifest.Chunks)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].ChunkIndex < sorted[j].ChunkIndex
	})

	for _, chunk := range sorted {
		chunkPath, err := resolveChunkPath(r.baseDir, chunk.URI)
		if err != nil {
			return err
		}
		if _, err := verifyChunkEntryOnDisk(chunkPath, chunk); err != nil {
			return fmt.Errorf("wshard chunked: verify chunk %d: %w", chunk.ChunkIndex, err)
		}
		ep, err := OpenWShard(chunkPath)
		if err != nil {
			return fmt.Errorf("wshard chunked: load chunk %d: %w", chunk.ChunkIndex, err)
		}
		if err := fn(ep); err != nil {
			return err
		}
	}
	return nil
}

// ValidateChunkContinuity checks for gaps, duplicates, and range consistency.
func ValidateChunkContinuity(m *ChunkManifest) error {
	if m == nil || len(m.Chunks) == 0 {
		return nil
	}

	sorted := make([]ChunkEntry, len(m.Chunks))
	copy(sorted, m.Chunks)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].ChunkIndex < sorted[j].ChunkIndex
	})

	// Check for gaps/duplicates in chunk_index
	for i, chunk := range sorted {
		if chunk.ChunkIndex != i {
			return fmt.Errorf("wshard chunked: chunk index sequence has gaps or duplicates at position %d (got %d)", i, chunk.ChunkIndex)
		}
	}

	// Check contiguous timestep_range
	for i := 1; i < len(sorted); i++ {
		prev := sorted[i-1]
		curr := sorted[i]
		if curr.TimestepRange[0] != prev.TimestepRange[1]+1 {
			return fmt.Errorf("wshard chunked: timestep gap between chunk %d (ends %d) and chunk %d (starts %d)",
				prev.ChunkIndex, prev.TimestepRange[1], curr.ChunkIndex, curr.TimestepRange[0])
		}
	}

	// Check total length
	var totalLen int
	for _, chunk := range sorted {
		totalLen += chunk.LengthT
	}
	if totalLen != m.TotalTimesteps {
		return fmt.Errorf("wshard chunked: sum of chunk lengths (%d) != total_timesteps (%d)",
			totalLen, m.TotalTimesteps)
	}

	return nil
}

// ValidateChunkChain verifies the full chunked episode chain on disk:
//  1. Loads and CRC-verifies the manifest shard, then checks ValidateChunkContinuity.
//  2. Re-hashes every block of every chunk on disk via VerifyIdentity (never
//     trusting manifest hashes alone) and compares against manifest Identity/SHA256.
//  3. Verifies meta/provenance prev_identity continuity across all chunks,
//     failing closed if any non-first chunk has nil/stripped provenance or a
//     mismatched prev_identity link.
func ValidateChunkChain(manifestPath string) error {
	reader := NewChunkedEpisodeReader(manifestPath)
	manifest, err := reader.LoadManifest()
	if err != nil {
		return err
	}
	if err := ValidateChunkContinuity(manifest); err != nil {
		return err
	}
	if len(manifest.Chunks) == 0 {
		return nil
	}

	sorted := make([]ChunkEntry, len(manifest.Chunks))
	copy(sorted, manifest.Chunks)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].ChunkIndex < sorted[j].ChunkIndex
	})

	var prevDiskIdentity string
	for i, entry := range sorted {
		chunkPath, err := resolveChunkPath(reader.baseDir, entry.URI)
		if err != nil {
			return err
		}

		// Always re-hash on disk via VerifyIdentity (never trust manifest entry alone).
		diskIdentity, err := VerifyIdentity(chunkPath)
		if err != nil {
			return fmt.Errorf("wshard chunked: chunk %d failed VerifyIdentity: %w", entry.ChunkIndex, err)
		}
		if entry.Identity != "" && diskIdentity != entry.Identity {
			return fmt.Errorf("wshard chunked: chunk %d on-disk identity %s != manifest identity %s",
				entry.ChunkIndex, diskIdentity, entry.Identity)
		}
		if entry.Identity == "" && entry.SHA256 != "" {
			raw, err := os.ReadFile(chunkPath)
			if err != nil {
				return fmt.Errorf("wshard chunked: read chunk %d: %w", entry.ChunkIndex, err)
			}
			sum := sha256.Sum256(raw)
			if gotSHA := hex.EncodeToString(sum[:]); gotSHA != strings.ToLower(entry.SHA256) {
				return fmt.Errorf("wshard chunked: chunk %d sha256 %s != manifest sha256 %s",
					entry.ChunkIndex, gotSHA, entry.SHA256)
			}
		}

		prov, err := EpisodeProvenance(chunkPath)
		if err != nil {
			return fmt.Errorf("wshard chunked: chunk %d invalid provenance: %w", entry.ChunkIndex, err)
		}
		if i > 0 {
			if prov == nil {
				return fmt.Errorf("wshard chunked: chunk %d missing meta/provenance (stripped or unchained)",
					entry.ChunkIndex)
			}
			if prov.PrevIdentity != prevDiskIdentity {
				return fmt.Errorf("wshard chunked: chunk %d links to %q, expected preceding chunk identity %q",
					entry.ChunkIndex, prov.PrevIdentity, prevDiskIdentity)
			}
		}
		prevDiskIdentity = diskIdentity
	}

	return nil
}

// ============================================================
// Lane-slicing helpers
// ============================================================

func sliceFloat32(vals []float32, startT, endT int) []float32 {
	if len(vals) == 0 {
		return nil
	}
	if startT > len(vals) {
		startT = len(vals)
	}
	if endT > len(vals) {
		endT = len(vals)
	}
	out := make([]float32, endT-startT)
	copy(out, vals[startT:endT])
	return out
}

func sliceBools(vals []bool, startT, endT int) []bool {
	if len(vals) == 0 {
		return nil
	}
	if startT > len(vals) {
		startT = len(vals)
	}
	if endT > len(vals) {
		endT = len(vals)
	}
	out := make([]bool, endT-startT)
	copy(out, vals[startT:endT])
	return out
}

func sliceInt64(vals []int64, startT, endT int) []int64 {
	if len(vals) == 0 {
		return nil
	}
	if startT > len(vals) {
		startT = len(vals)
	}
	if endT > len(vals) {
		endT = len(vals)
	}
	out := make([]int64, endT-startT)
	copy(out, vals[startT:endT])
	return out
}

func sliceChannels(channels map[string]*WShardChannel, startT, endT int) map[string]*WShardChannel {
	if len(channels) == 0 {
		return nil
	}
	result := make(map[string]*WShardChannel, len(channels))
	for name, ch := range channels {
		if ch == nil {
			continue
		}
		elemSize := dtypeSizeBytes(ch.DType)
		if elemSize == 0 {
			elemSize = 1
		}
		dimProduct := 1
		for _, s := range ch.Shape {
			dimProduct *= s
		}
		bytesPerT := elemSize * dimProduct
		startByte := startT * bytesPerT
		endByte := endT * bytesPerT
		if endByte > len(ch.Data) {
			endByte = len(ch.Data)
		}
		if startByte > len(ch.Data) {
			startByte = len(ch.Data)
		}

		sliced := make([]byte, endByte-startByte)
		copy(sliced, ch.Data[startByte:endByte])

		result[name] = &WShardChannel{
			Name:           ch.Name,
			DType:          ch.DType,
			Shape:          nonNilShape(ch.Shape),
			Data:           sliced,
			Modality:       ch.Modality,
			SamplingRateHz: ch.SamplingRateHz,
			ContentType:    ch.ContentType,
		}
	}
	return result
}

func sliceOmens(omens map[string]map[string]*WShardChannel, startT, endT int) map[string]map[string]*WShardChannel {
	if len(omens) == 0 {
		return nil
	}
	out := make(map[string]map[string]*WShardChannel, len(omens))
	for chID, models := range omens {
		slicedModels := sliceChannels(models, startT, endT)
		if len(slicedModels) > 0 {
			out[chID] = slicedModels
		}
	}
	return out
}

// sliceResiduals slices LSB-first bit-packed residuals ([T] or [T][D], packed as
// D * ceil(T/8) bytes) onto [startT, endT) as D * ceil(chunkLen/8) bytes.
func sliceResiduals(residuals map[string]*WShardResidual, totalT, startT, endT int) map[string]*WShardResidual {
	if len(residuals) == 0 {
		return nil
	}
	chunkLen := endT - startT
	if chunkLen <= 0 || totalT <= 0 {
		return nil
	}
	srcBytesPerDim := (totalT + 7) / 8
	dstBytesPerDim := (chunkLen + 7) / 8

	out := make(map[string]*WShardResidual, len(residuals))
	for chID, res := range residuals {
		if res == nil {
			continue
		}
		var packed []byte
		if srcBytesPerDim > 0 && len(res.Data) >= srcBytesPerDim && len(res.Data)%srcBytesPerDim == 0 {
			dims := len(res.Data) / srcBytesPerDim
			packed = make([]byte, dims*dstBytesPerDim)
			for d := 0; d < dims; d++ {
				srcOff := d * srcBytesPerDim
				dstOff := d * dstBytesPerDim
				for i := 0; i < chunkLen; i++ {
					srcIdx := startT + i
					if srcIdx < totalT {
						if (res.Data[srcOff+srcIdx/8] & (1 << uint(srcIdx%8))) != 0 {
							packed[dstOff+i/8] |= 1 << uint(i%8)
						}
					}
				}
			}
		} else {
			packed = make([]byte, len(res.Data))
			copy(packed, res.Data)
		}
		out[chID] = &WShardResidual{
			ChannelID: res.ChannelID,
			Type:      res.Type,
			Data:      packed,
		}
	}
	return out
}

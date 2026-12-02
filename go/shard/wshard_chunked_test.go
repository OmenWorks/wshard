package shard

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"hash/crc32"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestChunkedEpisodeRoundtrip(t *testing.T) {
	dir := t.TempDir()

	// Create a full episode with 20 timesteps
	T := 20
	ep := &WShardEpisode{
		ID:      "chunked-001",
		EnvID:   "test-env",
		LengthT: T,
		Timebase: WShardTimebase{
			Type:   "ticks",
			TickHz: 30,
		},
		Observations: map[string]*WShardChannel{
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
				Shape: []int{1},
				Data:  make([]byte, T*1*4),
			},
		},
		Rewards:      make([]float32, T),
		Terminations: make([]bool, T),
	}
	// Fill with pattern
	for i := range ep.Observations["state"].Data {
		ep.Observations["state"].Data[i] = byte(i % 256)
	}
	ep.Terminations[T-1] = true

	// Write chunked (5 timesteps per chunk → 4 chunks)
	writer := NewChunkedEpisodeWriter(dir, "chunked-001", 5)
	paths, err := writer.WriteEpisodeChunked(ep)
	if err != nil {
		t.Fatalf("WriteEpisodeChunked: %v", err)
	}
	if len(paths) != 4 {
		t.Fatalf("chunk count = %d, want 4", len(paths))
	}

	// Finalize manifest
	manifestPath, err := writer.FinalizeManifest()
	if err != nil {
		t.Fatalf("FinalizeManifest: %v", err)
	}
	if _, err := os.Stat(manifestPath); err != nil {
		t.Fatalf("manifest file not found: %v", err)
	}

	// Read back
	reader := NewChunkedEpisodeReader(manifestPath)
	manifest, err := reader.LoadManifest()
	if err != nil {
		t.Fatalf("LoadManifest: %v", err)
	}
	if manifest.EpisodeID != "chunked-001" {
		t.Errorf("EpisodeID = %q, want %q", manifest.EpisodeID, "chunked-001")
	}
	if len(manifest.Chunks) != 4 {
		t.Fatalf("manifest chunks = %d, want 4", len(manifest.Chunks))
	}
	if manifest.TotalTimesteps != T {
		t.Errorf("TotalTimesteps = %d, want %d", manifest.TotalTimesteps, T)
	}

	// Validate continuity
	if err := ValidateChunkContinuity(manifest); err != nil {
		t.Fatalf("ValidateChunkContinuity: %v", err)
	}

	// Load specific chunk
	chunk1, err := reader.LoadChunk(1)
	if err != nil {
		t.Fatalf("LoadChunk(1): %v", err)
	}
	if chunk1.LengthT != 5 {
		t.Errorf("chunk1 LengthT = %d, want 5", chunk1.LengthT)
	}

	// Iterate all chunks
	var totalT int
	err = reader.IterChunks(func(ep *WShardEpisode) error {
		totalT += ep.LengthT
		return nil
	})
	if err != nil {
		t.Fatalf("IterChunks: %v", err)
	}
	if totalT != T {
		t.Errorf("total timesteps from iteration = %d, want %d", totalT, T)
	}
}

func TestChunkManifestJSON(t *testing.T) {
	m := &ChunkManifest{
		EpisodeID: "test-ep",
		EnvID:     "test-env",
	}
	m.AddChunk(ChunkEntry{
		ChunkIndex:    0,
		URI:           "chunk_0000.wshard",
		SHA256:        "abc123",
		TimestepRange: [2]int{0, 99},
		LengthT:       100,
	})
	m.AddChunk(ChunkEntry{
		ChunkIndex:    1,
		URI:           "chunk_0001.wshard",
		SHA256:        "def456",
		TimestepRange: [2]int{100, 199},
		LengthT:       100,
	})

	data, err := m.ToJSON()
	if err != nil {
		t.Fatalf("ToJSON: %v", err)
	}

	got, err := ChunkManifestFromJSON(data)
	if err != nil {
		t.Fatalf("FromJSON: %v", err)
	}
	if got.EpisodeID != "test-ep" {
		t.Errorf("EpisodeID = %q, want %q", got.EpisodeID, "test-ep")
	}
	if len(got.Chunks) != 2 {
		t.Fatalf("chunks = %d, want 2", len(got.Chunks))
	}
	if got.TotalTimesteps != 200 {
		t.Errorf("TotalTimesteps = %d, want 200", got.TotalTimesteps)
	}
}

func TestValidateChunkContinuityErrors(t *testing.T) {
	// Gap in indices
	m := &ChunkManifest{
		EpisodeID:      "test",
		TotalTimesteps: 200,
		Chunks: []ChunkEntry{
			{ChunkIndex: 0, TimestepRange: [2]int{0, 99}, LengthT: 100},
			{ChunkIndex: 2, TimestepRange: [2]int{100, 199}, LengthT: 100},
		},
	}
	if err := ValidateChunkContinuity(m); err == nil {
		t.Error("expected error for gap in indices")
	}

	// Timestep gap
	m2 := &ChunkManifest{
		EpisodeID:      "test",
		TotalTimesteps: 200,
		Chunks: []ChunkEntry{
			{ChunkIndex: 0, TimestepRange: [2]int{0, 99}, LengthT: 100},
			{ChunkIndex: 1, TimestepRange: [2]int{105, 199}, LengthT: 100},
		},
	}
	if err := ValidateChunkContinuity(m2); err == nil {
		t.Error("expected error for timestep gap")
	}

	// Total length mismatch
	m3 := &ChunkManifest{
		EpisodeID:      "test",
		TotalTimesteps: 999,
		Chunks: []ChunkEntry{
			{ChunkIndex: 0, TimestepRange: [2]int{0, 99}, LengthT: 100},
			{ChunkIndex: 1, TimestepRange: [2]int{100, 199}, LengthT: 100},
		},
	}
	if err := ValidateChunkContinuity(m3); err == nil {
		t.Error("expected error for total length mismatch")
	}
}

func TestBlockNaming(t *testing.T) {
	cases := []struct {
		fn   func() string
		want string
	}{
		{func() string { return OmenBlockName("joint_pos", "dreamer") }, "omen/joint_pos/dreamer"},
		{func() string { return UncertBlockName("joint_pos", "dreamer", "variance") }, "uncert/joint_pos/dreamer/variance"},
		{func() string { return ResidualSign2ndDiffBlockName("joint_pos") }, "residual/joint_pos/sign2nddiff"},
		{func() string { return LatentActionBlockName("genie3") }, "omen/latent_action/genie3"},
		{func() string { return LatentCodebookBlockName("genie3") }, "omen/latent_action_codebook/genie3"},
		{func() string { return MultiModalSignalBlockName("obs", ModalityRGB) }, "signal/obs/rgb"},
	}

	for _, tc := range cases {
		got := tc.fn()
		if got != tc.want {
			t.Errorf("got %q, want %q", got, tc.want)
		}
	}
}

func TestOmenUncertResidualRoundtrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "omen.wshard")

	T := 10
	ep := &WShardEpisode{
		ID:      "omen-ep",
		EnvID:   "test-env",
		LengthT: T,
		Timebase: WShardTimebase{
			Type:   "ticks",
			TickHz: 30,
		},
		Observations: map[string]*WShardChannel{
			"joint_pos": {Name: "joint_pos", DType: "f32", Shape: []int{3}, Data: make([]byte, T*3*4)},
		},
		Actions: map[string]*WShardChannel{
			"torque": {Name: "torque", DType: "f32", Shape: []int{3}, Data: make([]byte, T*3*4)},
		},
		Rewards:      make([]float32, T),
		Terminations: make([]bool, T),
		Omens: map[string]map[string]*WShardChannel{
			"joint_pos": {
				"dreamer": {Name: "omen_jp_dreamer", DType: "f32", Shape: []int{3}, Data: make([]byte, T*3*4)},
			},
		},
		Uncerts: map[string]*WShardChannel{
			"uncert/joint_pos/dreamer/variance": {
				Name: "uncert_jp_dreamer_var", DType: "f32", Shape: []int{3}, Data: make([]byte, T*3*4),
			},
		},
		Residuals: map[string]*WShardResidual{
			"joint_pos": {
				ChannelID: "joint_pos",
				Type:      "sign2nddiff",
				Data:      PackResidualBits(ComputeSign2ndDiff(make([]float32, T))),
			},
		},
	}
	ep.Terminations[T-1] = true

	// Fill omen data with pattern
	for i := range ep.Omens["joint_pos"]["dreamer"].Data {
		ep.Omens["joint_pos"]["dreamer"].Data[i] = byte((i * 3) % 256)
	}
	for i := range ep.Uncerts["uncert/joint_pos/dreamer/variance"].Data {
		ep.Uncerts["uncert/joint_pos/dreamer/variance"].Data[i] = byte((i * 5) % 256)
	}

	if err := CreateWShard(path, ep); err != nil {
		t.Fatalf("CreateWShard: %v", err)
	}

	got, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard: %v", err)
	}

	// Verify omens
	if len(got.Omens) == 0 {
		t.Fatal("Omens is empty")
	}
	if got.Omens["joint_pos"] == nil {
		t.Fatal("Omens[joint_pos] is nil")
	}
	omenCh := got.Omens["joint_pos"]["dreamer"]
	if omenCh == nil {
		t.Fatal("Omens[joint_pos][dreamer] is nil")
	}
	if len(omenCh.Data) != T*3*4 {
		t.Errorf("omen data length = %d, want %d", len(omenCh.Data), T*3*4)
	}
	for i := range omenCh.Data {
		if omenCh.Data[i] != byte((i*3)%256) {
			t.Errorf("omen data[%d] = %d, want %d", i, omenCh.Data[i], byte((i*3)%256))
			break
		}
	}

	// Verify uncerts
	if len(got.Uncerts) == 0 {
		t.Fatal("Uncerts is empty")
	}
	uncertCh := got.Uncerts["uncert/joint_pos/dreamer/variance"]
	if uncertCh == nil {
		t.Fatal("Uncerts[uncert/joint_pos/dreamer/variance] is nil")
	}
	if len(uncertCh.Data) != T*3*4 {
		t.Errorf("uncert data length = %d, want %d", len(uncertCh.Data), T*3*4)
	}

	// Verify residuals
	if len(got.Residuals) == 0 {
		t.Fatal("Residuals is empty")
	}
	res := got.Residuals["joint_pos"]
	if res == nil {
		t.Fatal("Residuals[joint_pos] is nil")
	}
	if res.Type != "sign2nddiff" {
		t.Errorf("residual type = %q, want %q", res.Type, "sign2nddiff")
	}
}

func TestChunkedCanonicalManifestAndNilRewardsAllLanes(t *testing.T) {
	dir := t.TempDir()
	const T = 13 // non-multiple of 8 AND non-multiple of chunkSizeT=5 (chunks: 5, 5, 3)

	// Build 2-D residual signal so multi-dim bit unpacking/repacking across non-byte-aligned
	// chunk boundaries (startT=0, 5, 10) is exercised thoroughly.
	rawSignals := make([][]float32, T)
	for step := 0; step < T; step++ {
		v0 := float32((step*step)%7) - 2.0
		v1 := float32((step*3)%5) - 1.5
		rawSignals[step] = []float32{v0, v1}
	}
	fullResSigns := ComputeSign2ndDiffMultiDim(rawSignals)
	packedRes := PackMultiDimResidualBits(fullResSigns)

	obsData := make([]byte, T*2*4)
	actData := make([]byte, T*1*4)
	omenData := make([]byte, T*2*4)
	uncertData := make([]byte, T*2*4)
	for i := range obsData {
		obsData[i] = byte((i * 7) % 256)
		omenData[i] = byte((i * 11) % 256)
		uncertData[i] = byte((i * 13) % 256)
	}
	for i := range actData {
		actData[i] = byte((i * 17) % 256)
	}
	truncs := make([]bool, T)
	truncs[T-1] = true

	ep := &WShardEpisode{
		ID:       "chunk-all-lanes",
		EnvID:    "ChunkEnv<v1>&test",
		LengthT:  T,
		Timebase: WShardTimebase{Type: "ticks", TickHz: 30},
		Observations: map[string]*WShardChannel{
			"state": {Name: "state", DType: "f32", Shape: []int{2}, Data: obsData},
		},
		Actions: map[string]*WShardChannel{
			"ctrl": {Name: "ctrl", DType: "f32", Shape: []int{1}, Data: actData},
		},
		// Rewards & Terminations intentionally nil (must NOT panic!)
		Rewards:      nil,
		Terminations: nil,
		Truncations:  truncs,
		Omens: map[string]map[string]*WShardChannel{
			"state": {
				"dyn": {Name: "omen/state/dyn", DType: "f32", Shape: []int{2}, Data: omenData},
			},
		},
		Uncerts: map[string]*WShardChannel{
			"uncert/state/dyn/std": {Name: "uncert/state/dyn/std", DType: "f32", Shape: []int{2}, Data: uncertData},
		},
		Residuals: map[string]*WShardResidual{
			"state": {ChannelID: "state", Type: "sign2nddiff", Data: packedRes},
		},
		Provenance: &WShardProvenance{
			RunID:      "run-chunk-test",
			Epoch:      3,
			FirstSeq:   1000,
			LastSeq:    1000 + T - 1,
			StartState: strings.Repeat("a", 64),
			EndState:   strings.Repeat("b", 64),
			Source:     map[string]string{"tag": "x<y>&z"},
		},
	}

	writer := NewChunkedEpisodeWriter(dir, "chunk-all-lanes", 5)
	paths, err := writer.WriteEpisodeChunked(ep)
	if err != nil {
		t.Fatalf("WriteEpisodeChunked: %v", err)
	}
	if len(paths) != 3 {
		t.Fatalf("len(paths) = %d, want 3", len(paths))
	}

	manifestPath, err := writer.FinalizeManifest()
	if err != nil {
		t.Fatalf("FinalizeManifest: %v", err)
	}

	// Verify manifest shard stores canonical JSON (no newlines/indent, raw < > &, 64-hex identities)
	mr, err := OpenShard(manifestPath)
	if err != nil {
		t.Fatalf("OpenShard(manifest): %v", err)
	}
	manifestRaw, err := mr.ReadEntryByName("meta/manifest")
	mr.Close()
	if err != nil {
		t.Fatalf("read meta/manifest: %v", err)
	}
	if bytes.ContainsAny(manifestRaw, "\n ") {
		t.Fatalf("manifest JSON is not canonical (contains whitespace/newlines): %s", manifestRaw)
	}
	if bytes.Contains(manifestRaw, []byte(`\u003c`)) {
		t.Fatalf("manifest JSON HTML-escaped '<': %s", manifestRaw)
	}

	// Full chain validation on disk
	if err := ValidateChunkChain(manifestPath); err != nil {
		t.Fatalf("ValidateChunkChain: %v", err)
	}

	// Verify all lanes and provenance boundaries across chunks
	reader := NewChunkedEpisodeReader(manifestPath)
	manifest, err := reader.LoadManifest()
	if err != nil {
		t.Fatalf("LoadManifest: %v", err)
	}

	var gotObs, gotAct, gotOmen, gotUncert []byte
	var gotTruncs []bool
	var gotResUnpacked [][]int8
	for ci := 0; ci < 3; ci++ {
		if len(manifest.Chunks[ci].Identity) != 64 {
			t.Fatalf("chunk %d Identity missing or not 64-hex: %q", ci, manifest.Chunks[ci].Identity)
		}
		chEp, err := reader.LoadChunk(ci)
		if err != nil {
			t.Fatalf("LoadChunk(%d): %v", ci, err)
		}
		if chEp.Rewards != nil || chEp.Terminations != nil {
			t.Fatalf("chunk %d expected nil Rewards/Terminations", ci)
		}
		gotObs = append(gotObs, chEp.Observations["state"].Data...)
		gotAct = append(gotAct, chEp.Actions["ctrl"].Data...)
		gotOmen = append(gotOmen, chEp.Omens["state"]["dyn"].Data...)
		gotUncert = append(gotUncert, chEp.Uncerts["uncert/state/dyn/std"].Data...)
		gotTruncs = append(gotTruncs, chEp.Truncations...)
		unpacked := UnpackMultiDimResidualBits(chEp.Residuals["state"].Data, chEp.LengthT, 2)
		gotResUnpacked = append(gotResUnpacked, unpacked...)

		if ci == 0 && (chEp.Provenance.StartState != strings.Repeat("a", 64) || chEp.Provenance.EndState != "") {
			t.Errorf("chunk 0 boundary state wrong: %+v", chEp.Provenance)
		}
		if ci == 1 && (chEp.Provenance.StartState != "" || chEp.Provenance.EndState != "") {
			t.Errorf("chunk 1 interior state should be empty: %+v", chEp.Provenance)
		}
		if ci == 2 && (chEp.Provenance.EndState != strings.Repeat("b", 64) || chEp.Provenance.StartState != "") {
			t.Errorf("chunk 2 boundary state wrong: %+v", chEp.Provenance)
		}
	}

	if !bytes.Equal(gotObs, obsData) {
		t.Error("reassembled Observations mismatch")
	}
	if !bytes.Equal(gotAct, actData) {
		t.Error("reassembled Actions mismatch")
	}
	if !bytes.Equal(gotOmen, omenData) {
		t.Error("reassembled Omens mismatch")
	}
	if !bytes.Equal(gotUncert, uncertData) {
		t.Error("reassembled Uncerts mismatch")
	}
	if !reflect.DeepEqual(gotTruncs, truncs) {
		t.Errorf("reassembled Truncations = %v, want %v", gotTruncs, truncs)
	}
	wantFullUnpacked := UnpackMultiDimResidualBits(packedRes, T, 2)
	if !reflect.DeepEqual(gotResUnpacked, wantFullUnpacked) {
		t.Errorf("reassembled Residuals = %v, want %v", gotResUnpacked, wantFullUnpacked)
	}
}

func rewriteManifestShardHelper(t *testing.T, path string, m *ChunkManifest) {
	t.Helper()
	raw, err := m.ToJSON()
	if err != nil {
		t.Fatalf("ToJSON: %v", err)
	}
	w, err := NewShardWriter(path, ShardRoleManifest)
	if err != nil {
		t.Fatalf("NewShardWriter: %v", err)
	}
	if err := w.WriteEntryTyped("meta/manifest", raw, ContentTypeJSON); err != nil {
		t.Fatalf("WriteEntryTyped: %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestValidateChunkChainFailsClosedOnTamperSwapAndStrippedProvenance(t *testing.T) {
	makeRun := func(dir, runID string) (string, []string, *ChunkManifest) {
		const T = 12
		ep := &WShardEpisode{
			ID:       "chain-sec",
			EnvID:    "SecEnv-v0",
			LengthT:  T,
			Timebase: WShardTimebase{Type: "ticks", TickHz: 20},
			Observations: map[string]*WShardChannel{
				"s": {Name: "s", DType: "f32", Shape: []int{2}, Data: make([]byte, T*2*4)},
			},
			Provenance: &WShardProvenance{RunID: runID, FirstSeq: 0, LastSeq: T - 1},
		}
		w := NewChunkedEpisodeWriter(dir, "chain-sec", 4)
		paths, err := w.WriteEpisodeChunked(ep)
		if err != nil {
			t.Fatalf("WriteEpisodeChunked: %v", err)
		}
		mp, err := w.FinalizeManifest()
		if err != nil {
			t.Fatalf("FinalizeManifest: %v", err)
		}
		if err := ValidateChunkChain(mp); err != nil {
			t.Fatalf("baseline ValidateChunkChain: %v", err)
		}
		return mp, paths, w.Manifest()
	}

	// Case 1: Forged CRC32C bit-flip inside chunk 1 payload -> rejected by on-disk VerifyIdentity
	t.Run("forged_crc_bitflip", func(t *testing.T) {
		mp, paths, _ := makeRun(t.TempDir(), "run-a")
		r, err := OpenShard(paths[1])
		if err != nil {
			t.Fatal(err)
		}
		sigIdx := r.Lookup("signal/s")
		entry := *r.GetEntryInfo(sigIdx)
		r.Close()

		buf, _ := os.ReadFile(paths[1])
		buf[entry.DataOffset] ^= 0xFF
		crc := crc32.Checksum(buf[entry.DataOffset:entry.DataOffset+entry.DiskSize], crc32.MakeTable(crc32.Castagnoli))
		binary.LittleEndian.PutUint32(buf[ShardHeaderSize+sigIdx*ShardIndexEntrySize+40:], crc)
		_ = os.WriteFile(paths[1], buf, 0o644)

		if err := ValidateChunkChain(mp); err == nil {
			t.Fatal("expected ValidateChunkChain to reject forged-CRC payload bit-flip")
		}
	})

	// Case 2: Swapped chunk 1 from another run EVEN WHEN manifest Identity & SHA256 are updated!
	t.Run("swapped_chunk_with_forged_manifest", func(t *testing.T) {
		dirA := t.TempDir()
		dirB := t.TempDir()
		mpA, pathsA, manA := makeRun(dirA, "run-a")
		_, pathsB, manB := makeRun(dirB, "run-b")

		swappedBytes, _ := os.ReadFile(pathsB[1])
		_ = os.WriteFile(pathsA[1], swappedBytes, 0o644)
		manA.Chunks[1].Identity = manB.Chunks[1].Identity
		manA.Chunks[1].SHA256 = manB.Chunks[1].SHA256
		rewriteManifestShardHelper(t, mpA, manA)

		if err := ValidateChunkChain(mpA); err == nil || !strings.Contains(err.Error(), "links to") {
			t.Fatalf("expected prev_identity chain error on swapped chunk, got: %v", err)
		}
	})

	// Case 3: Stripped meta/provenance on chunk 1 + resealed meta/identity + forged manifest!
	t.Run("stripped_provenance_resealed", func(t *testing.T) {
		dir := t.TempDir()
		mp, paths, man := makeRun(dir, "run-strip")

		ch1, err := OpenWShard(paths[1])
		if err != nil {
			t.Fatal(err)
		}
		ch1.Provenance = nil // attacker strips provenance and reseals
		if err := CreateWShard(paths[1], ch1); err != nil {
			t.Fatal(err)
		}
		newID, err := VerifyIdentity(paths[1])
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := os.ReadFile(paths[1])
		sum := sha256.Sum256(raw)
		man.Chunks[1].Identity = newID
		man.Chunks[1].SHA256 = hex.EncodeToString(sum[:])
		rewriteManifestShardHelper(t, mp, man)

		if err := ValidateChunkChain(mp); err == nil || !strings.Contains(err.Error(), "provenance") {
			t.Fatalf("expected fail-closed error on stripped provenance, got: %v", err)
		}
	})

	// Case 4: Path traversal URI in manifest rejected!
	t.Run("path_traversal_uri", func(t *testing.T) {
		dir := t.TempDir()
		mp, _, man := makeRun(dir, "run-uri")
		man.Chunks[0].URI = "../outside.wshard"
		rewriteManifestShardHelper(t, mp, man)

		if err := ValidateChunkChain(mp); err == nil {
			t.Fatal("expected ValidateChunkChain to reject '../' path traversal URI")
		}
	})

	// Case 5: Symlink escape inside manifest directory pointing outside MUST be rejected!
	t.Run("symlink_escape_uri", func(t *testing.T) {
		root := t.TempDir()
		insideDir := filepath.Join(root, "inside")
		outsideDir := filepath.Join(root, "outside")
		if err := os.MkdirAll(insideDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(outsideDir, 0o755); err != nil {
			t.Fatal(err)
		}

		// Write a valid sealed episode outside the manifest directory.
		secretPath := filepath.Join(outsideDir, "secret.wshard")
		secretEp := &WShardEpisode{
			ID:       "secret_ep",
			EnvID:    "outside",
			LengthT:  4,
			Timebase: WShardTimebase{Type: "ticks", TickHz: 20},
			Observations: map[string]*WShardChannel{
				"s": {Name: "s", DType: "f32", Shape: []int{1}, Data: make([]byte, 4*4)},
			},
			Provenance: &WShardProvenance{FirstSeq: 0, LastSeq: 3},
		}
		if err := CreateWShard(secretPath, secretEp); err != nil {
			t.Fatal(err)
		}
		secretID, err := VerifyIdentity(secretPath)
		if err != nil {
			t.Fatal(err)
		}
		secretRaw, err := os.ReadFile(secretPath)
		if err != nil {
			t.Fatal(err)
		}
		secretSHA := sha256.Sum256(secretRaw)

		// Create symlink inside/link.wshard -> ../outside/secret.wshard
		linkPath := filepath.Join(insideDir, "link.wshard")
		if err := os.Symlink(filepath.Join("..", "outside", "secret.wshard"), linkPath); err != nil {
			t.Fatalf("os.Symlink: %v", err)
		}

		mp, _, man := makeRun(insideDir, "run-symlink")
		man.Chunks = man.Chunks[:1]
		man.TotalChunks = 1
		man.TotalTimesteps = 4
		man.Chunks[0] = ChunkEntry{
			ChunkIndex:    0,
			URI:           "link.wshard",
			SHA256:        hex.EncodeToString(secretSHA[:]),
			Identity:      secretID,
			TimestepRange: [2]int{0, 3},
			LengthT:       4,
			TotalChunks:   1,
		}
		rewriteManifestShardHelper(t, mp, man)

		reader := NewChunkedEpisodeReader(mp)
		if _, err := reader.LoadChunk(0); err == nil || !strings.Contains(err.Error(), "escapes manifest directory") {
			t.Fatalf("expected LoadChunk(0) to reject symlink escape, got: %v", err)
		}
		if err := reader.IterChunks(func(*WShardEpisode) error { return nil }); err == nil || !strings.Contains(err.Error(), "escapes manifest directory") {
			t.Fatalf("expected IterChunks to reject symlink escape, got: %v", err)
		}
		if err := ValidateChunkChain(mp); err == nil || !strings.Contains(err.Error(), "escapes manifest directory") {
			t.Fatalf("expected ValidateChunkChain to reject symlink escape, got: %v", err)
		}

		// Dot URI "." must also be rejected cleanly.
		man.Chunks[0].URI = "."
		rewriteManifestShardHelper(t, mp, man)
		if err := ValidateChunkChain(mp); err == nil || !strings.Contains(err.Error(), "escapes manifest directory") {
			t.Fatalf("expected ValidateChunkChain to reject '.' URI, got: %v", err)
		}
	})
}

func TestChunkSizeOneTimestepRangeZeroRoundtrip(t *testing.T) {
	dir := t.TempDir()
	ep := &WShardEpisode{
		ID:       "cs1-ep",
		EnvID:    "cs1-env",
		LengthT:  2,
		Timebase: WShardTimebase{Type: "ticks", TickHz: 30},
		Observations: map[string]*WShardChannel{
			"s": {Name: "s", DType: "f32", Shape: []int{1}, Data: []byte{0, 0, 128, 63, 0, 0, 0, 64}},
		},
		// Provenance nil: WriteEpisodeChunked attaches {first_seq, last_seq} on every chunk including chunk 0.
	}

	w := NewChunkedEpisodeWriter(dir, "cs1-ep", 1)
	paths, err := w.WriteEpisodeChunked(ep)
	if err != nil {
		t.Fatalf("WriteEpisodeChunked(chunkSize=1): %v", err)
	}
	if len(paths) != 2 {
		t.Fatalf("len(paths) = %d, want 2", len(paths))
	}
	mp, err := w.FinalizeManifest()
	if err != nil {
		t.Fatalf("FinalizeManifest: %v", err)
	}
	if err := ValidateChunkChain(mp); err != nil {
		t.Fatalf("ValidateChunkChain: %v", err)
	}

	// Verify chunk 0 explicitly writes "timestep_range":[0,0] in meta/episode
	r0, err := OpenShard(paths[0])
	if err != nil {
		t.Fatalf("OpenShard(chunk0): %v", err)
	}
	epRaw0, err := r0.ReadEntryByName("meta/episode")
	r0.Close()
	if err != nil {
		t.Fatalf("read meta/episode: %v", err)
	}
	if !strings.Contains(string(epRaw0), `"timestep_range":[0,0]`) {
		t.Fatalf("chunk 0 meta/episode missing \"timestep_range\":[0,0]: %s", epRaw0)
	}

	// OpenWShard -> CreateWShard resave of chunk 0 MUST preserve exact 64-hex identity!
	origID, err := VerifyIdentity(paths[0])
	if err != nil {
		t.Fatalf("VerifyIdentity(chunk0): %v", err)
	}
	loaded0, err := OpenWShard(paths[0])
	if err != nil {
		t.Fatalf("OpenWShard(chunk0): %v", err)
	}
	if loaded0.Provenance == nil || loaded0.Provenance.FirstSeq != 0 || loaded0.Provenance.LastSeq != 0 {
		t.Fatalf("chunk 0 provenance = %+v, want FirstSeq=0 LastSeq=0", loaded0.Provenance)
	}
	resavedPath := filepath.Join(t.TempDir(), "chunk0_resaved.wshard")
	if err := CreateWShard(resavedPath, loaded0); err != nil {
		t.Fatalf("CreateWShard(resaved): %v", err)
	}
	resavedID, err := VerifyIdentity(resavedPath)
	if err != nil {
		t.Fatalf("VerifyIdentity(resaved): %v", err)
	}
	if resavedID != origID {
		t.Fatalf("chunk 0 resave identity mismatch: got %s, want %s", resavedID, origID)
	}
}

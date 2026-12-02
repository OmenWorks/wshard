package shard

import (
	"encoding/binary"
	"encoding/json"
	"hash/crc32"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestWShardRoundtrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.wshard")

	chunkIdx := 0
	totalChunks := 3

	original := &WShardEpisode{
		ID:      "ep-001",
		EnvID:   "cartpole-v1",
		LengthT: 4,
		Timebase: WShardTimebase{
			Type:   "ticks",
			TickHz: 60.0,
		},
		Observations: map[string]*WShardChannel{
			"rgb": {
				Name:     "rgb",
				DType:    "uint8",
				Shape:    []int{84, 84, 3},
				Data:     make([]byte, 4*84*84*3), // 4 timesteps
				Modality: "visual",
			},
			"velocity": {
				Name:  "velocity",
				DType: "float32",
				Shape: []int{3},
				Data:  make([]byte, 4*3*4), // 4 timesteps * 3 floats * 4 bytes
			},
		},
		Actions: map[string]*WShardChannel{
			"discrete": {
				Name:  "discrete",
				DType: "int32",
				Shape: []int{1},
				Data:  make([]byte, 4*1*4), // 4 timesteps * 1 int * 4 bytes
			},
		},
		Rewards:       []float32{1.0, 0.5, -0.1, 2.0},
		Terminations:  []bool{false, false, false, true},
		ChunkIndex:    &chunkIdx,
		TotalChunks:   &totalChunks,
		TimestepRange: [2]int{0, 3},
		Metadata: map[string]any{
			"seed": float64(42), // JSON numbers decode as float64
		},
	}

	// Fill observation data with non-zero pattern so we can verify
	for i := range original.Observations["rgb"].Data {
		original.Observations["rgb"].Data[i] = byte(i % 256)
	}
	for i := range original.Observations["velocity"].Data {
		original.Observations["velocity"].Data[i] = byte((i * 7) % 256)
	}
	for i := range original.Actions["discrete"].Data {
		original.Actions["discrete"].Data[i] = byte((i * 13) % 256)
	}

	// Write
	if err := CreateWShard(path, original); err != nil {
		t.Fatalf("CreateWShard: %v", err)
	}

	// Verify file exists
	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat: %v", err)
	}
	if info.Size() == 0 {
		t.Fatal("written file is empty")
	}

	// Read back
	got, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard: %v", err)
	}

	// Verify scalar fields
	if got.ID != original.ID {
		t.Errorf("ID: got %q, want %q", got.ID, original.ID)
	}
	if got.EnvID != original.EnvID {
		t.Errorf("EnvID: got %q, want %q", got.EnvID, original.EnvID)
	}
	if got.LengthT != original.LengthT {
		t.Errorf("LengthT: got %d, want %d", got.LengthT, original.LengthT)
	}
	if got.Timebase.Type != original.Timebase.Type {
		t.Errorf("Timebase.Type: got %q, want %q", got.Timebase.Type, original.Timebase.Type)
	}
	if got.Timebase.TickHz != original.Timebase.TickHz {
		t.Errorf("Timebase.TickHz: got %f, want %f", got.Timebase.TickHz, original.Timebase.TickHz)
	}
	if got.TimestepRange != original.TimestepRange {
		t.Errorf("TimestepRange: got %v, want %v", got.TimestepRange, original.TimestepRange)
	}

	// Chunk fields
	if got.ChunkIndex == nil {
		t.Fatal("ChunkIndex is nil, want non-nil")
	}
	if *got.ChunkIndex != *original.ChunkIndex {
		t.Errorf("ChunkIndex: got %d, want %d", *got.ChunkIndex, *original.ChunkIndex)
	}
	if got.TotalChunks == nil {
		t.Fatal("TotalChunks is nil, want non-nil")
	}
	if *got.TotalChunks != *original.TotalChunks {
		t.Errorf("TotalChunks: got %d, want %d", *got.TotalChunks, *original.TotalChunks)
	}

	// Metadata
	if !reflect.DeepEqual(got.Metadata, original.Metadata) {
		t.Errorf("Metadata: got %v, want %v", got.Metadata, original.Metadata)
	}

	// Rewards
	if !reflect.DeepEqual(got.Rewards, original.Rewards) {
		t.Errorf("Rewards: got %v, want %v", got.Rewards, original.Rewards)
	}

	// Terminations
	if !reflect.DeepEqual(got.Terminations, original.Terminations) {
		t.Errorf("Terminations: got %v, want %v", got.Terminations, original.Terminations)
	}

	// Observations
	if len(got.Observations) != len(original.Observations) {
		t.Fatalf("Observations count: got %d, want %d", len(got.Observations), len(original.Observations))
	}
	for name, origCh := range original.Observations {
		gotCh, ok := got.Observations[name]
		if !ok {
			t.Fatalf("missing observation %q", name)
		}
		if gotCh.Name != origCh.Name {
			t.Errorf("obs %s Name: got %q, want %q", name, gotCh.Name, origCh.Name)
		}
		if gotCh.DType != canonicalDType(origCh.DType) {
			t.Errorf("obs %s DType: got %q, want %q", name, gotCh.DType, canonicalDType(origCh.DType))
		}
		if !reflect.DeepEqual(gotCh.Shape, origCh.Shape) {
			t.Errorf("obs %s Shape: got %v, want %v", name, gotCh.Shape, origCh.Shape)
		}
		if gotCh.Modality != origCh.Modality {
			t.Errorf("obs %s Modality: got %q, want %q", name, gotCh.Modality, origCh.Modality)
		}
		if len(gotCh.Data) != len(origCh.Data) {
			t.Errorf("obs %s Data length: got %d, want %d", name, len(gotCh.Data), len(origCh.Data))
		} else {
			for i := range origCh.Data {
				if gotCh.Data[i] != origCh.Data[i] {
					t.Errorf("obs %s Data[%d]: got %d, want %d", name, i, gotCh.Data[i], origCh.Data[i])
					break
				}
			}
		}
	}

	// Actions
	if len(got.Actions) != len(original.Actions) {
		t.Fatalf("Actions count: got %d, want %d", len(got.Actions), len(original.Actions))
	}
	for name, origCh := range original.Actions {
		gotCh, ok := got.Actions[name]
		if !ok {
			t.Fatalf("missing action %q", name)
		}
		if gotCh.Name != origCh.Name {
			t.Errorf("act %s Name: got %q, want %q", name, gotCh.Name, origCh.Name)
		}
		if gotCh.DType != canonicalDType(origCh.DType) {
			t.Errorf("act %s DType: got %q, want %q", name, gotCh.DType, canonicalDType(origCh.DType))
		}
		if !reflect.DeepEqual(gotCh.Shape, origCh.Shape) {
			t.Errorf("act %s Shape: got %v, want %v", name, gotCh.Shape, origCh.Shape)
		}
		if len(gotCh.Data) != len(origCh.Data) {
			t.Errorf("act %s Data length: got %d, want %d", name, len(gotCh.Data), len(origCh.Data))
		} else {
			for i := range origCh.Data {
				if gotCh.Data[i] != origCh.Data[i] {
					t.Errorf("act %s Data[%d]: got %d, want %d", name, i, gotCh.Data[i], origCh.Data[i])
					break
				}
			}
		}
	}
}

func TestDTypeSizeBytes(t *testing.T) {
	cases := []struct {
		dtype string
		want  int
	}{
		{"bool", 1},
		{"uint8", 1},
		{"int8", 1},
		{"uint16", 2},
		{"int16", 2},
		{"float16", 2},
		{"bfloat16", 2},
		{"uint32", 4},
		{"int32", 4},
		{"float32", 4},
		{"uint64", 8},
		{"int64", 8},
		{"float64", 8},
		{"u8", 1},
		{"i8", 1},
		{"u16", 2},
		{"i16", 2},
		{"f16", 2},
		{"bf16", 2},
		{"u32", 4},
		{"i32", 4},
		{"f32", 4},
		{"u64", 8},
		{"i64", 8},
		{"f64", 8},
	}

	for _, tc := range cases {
		got := dtypeSizeBytes(tc.dtype)
		if got != tc.want {
			t.Errorf("dtypeSizeBytes(%q) = %d, want %d", tc.dtype, got, tc.want)
		}
	}

	// Unknown dtype should return 0
	if got := dtypeSizeBytes("complex128"); got != 0 {
		t.Errorf("dtypeSizeBytes(\"complex128\") = %d, want 0", got)
	}
}

func TestCreateWShardWritesCanonicalMetadata(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "canonical.wshard")

	ep := &WShardEpisode{
		ID:      "canonical-ep",
		EnvID:   "CanonicalEnv-v0",
		LengthT: 2,
		Timebase: WShardTimebase{
			Type:   "ticks",
			TickHz: 50,
		},
		Observations: map[string]*WShardChannel{
			"state/pos": {
				Name:  "state/pos",
				DType: "float32",
				Shape: []int{2},
				Data:  make([]byte, 2*2*4),
			},
		},
		Actions: map[string]*WShardChannel{
			"ctrl": {
				Name:  "ctrl",
				DType: "int32",
				Shape: []int{1},
				Data:  make([]byte, 2*4),
			},
		},
		Rewards:      []float32{0, 1},
		Terminations: []bool{false, true},
	}

	if err := CreateWShard(path, ep); err != nil {
		t.Fatalf("CreateWShard: %v", err)
	}

	r, err := OpenShard(path)
	if err != nil {
		t.Fatalf("OpenShard: %v", err)
	}
	defer r.Close()

	metaEpisodeRaw, err := r.ReadEntryByName("meta/episode")
	if err != nil {
		t.Fatalf("ReadEntryByName(meta/episode): %v", err)
	}
	var metaEpisode map[string]any
	if err := json.Unmarshal(metaEpisodeRaw, &metaEpisode); err != nil {
		t.Fatalf("json.Unmarshal(meta/episode): %v", err)
	}
	if _, ok := metaEpisode["episode_id"]; !ok {
		t.Fatal("meta/episode missing canonical episode_id")
	}
	if _, ok := metaEpisode["length_T"]; !ok {
		t.Fatal("meta/episode missing canonical length_T")
	}
	if _, ok := metaEpisode["id"]; ok {
		t.Fatal("meta/episode unexpectedly contains legacy id key")
	}
	if _, ok := metaEpisode["length_t"]; ok {
		t.Fatal("meta/episode unexpectedly contains legacy length_t key")
	}

	metaChannelsRaw, err := r.ReadEntryByName("meta/channels")
	if err != nil {
		t.Fatalf("ReadEntryByName(meta/channels): %v", err)
	}
	var metaChannels wshardChannelsMeta
	if err := json.Unmarshal(metaChannelsRaw, &metaChannels); err != nil {
		t.Fatalf("json.Unmarshal(meta/channels): %v", err)
	}
	if len(metaChannels.Channels) != 2 {
		t.Fatalf("meta/channels entries = %d, want 2", len(metaChannels.Channels))
	}

	gotBlocks := map[string]string{}
	gotDTypes := map[string]string{}
	for _, ch := range metaChannels.Channels {
		gotBlocks[ch.ID] = ch.SignalBlock
		gotDTypes[ch.ID] = ch.DType
	}
	if gotBlocks["state/pos"] != "signal/state/pos" {
		t.Fatalf("state/pos signal_block = %q, want %q", gotBlocks["state/pos"], "signal/state/pos")
	}
	if gotBlocks["ctrl"] != "action/ctrl" {
		t.Fatalf("ctrl signal_block = %q, want %q", gotBlocks["ctrl"], "action/ctrl")
	}
	if gotDTypes["state/pos"] != "f32" {
		t.Fatalf("state/pos dtype = %q, want %q", gotDTypes["state/pos"], "f32")
	}
	if gotDTypes["ctrl"] != "i32" {
		t.Fatalf("ctrl dtype = %q, want %q", gotDTypes["ctrl"], "i32")
	}
}

func TestOpenWShardReadsCanonicalGoldenFixtures(t *testing.T) {
	cases := []struct {
		name         string
		path         string
		wantID       string
		wantLength   int
		wantObsCount int
		wantAction   bool
	}{
		{
			name:         "simple",
			path:         filepath.Join("..", "..", "golden", "simple_episode.wshard"),
			wantID:       "golden_simple",
			wantLength:   10,
			wantObsCount: 1,
			wantAction:   true,
		},
		{
			name:         "compressed",
			path:         filepath.Join("..", "..", "golden", "per_block_compressed.wshard"),
			wantID:       "golden_compressed",
			wantLength:   100,
			wantObsCount: 1,
			wantAction:   false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := os.Stat(tc.path); err != nil {
				t.Skipf("fixture missing: %v", err)
			}

			ep, err := OpenWShard(tc.path)
			if err != nil {
				t.Fatalf("OpenWShard(%s): %v", tc.path, err)
			}
			if ep.ID != tc.wantID {
				t.Fatalf("ID = %q, want %q", ep.ID, tc.wantID)
			}
			if ep.LengthT != tc.wantLength {
				t.Fatalf("LengthT = %d, want %d", ep.LengthT, tc.wantLength)
			}
			if len(ep.Observations) != tc.wantObsCount {
				t.Fatalf("Observations = %d, want %d", len(ep.Observations), tc.wantObsCount)
			}
			if tc.wantAction && len(ep.Actions) == 0 {
				t.Fatal("expected at least one action channel from canonical fixture")
			}
		})
	}
}

func TestOpenWShardGoldenOmenUncert(t *testing.T) {
	path := filepath.Join("..", "..", "golden", "omen_uncert.wshard")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("fixture missing: %v", err)
	}

	ep, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard: %v", err)
	}
	if ep.ID != "golden_omen_uncert" {
		t.Fatalf("ID = %q, want %q", ep.ID, "golden_omen_uncert")
	}
	if ep.LengthT != 10 {
		t.Fatalf("LengthT = %d, want 10", ep.LengthT)
	}

	// Verify omen block
	if ep.Omens["joint_pos"] == nil {
		t.Fatal("Omens[joint_pos] is nil")
	}
	dreamerOmen := ep.Omens["joint_pos"]["dreamer"]
	if dreamerOmen == nil {
		t.Fatal("Omens[joint_pos][dreamer] is nil")
	}
	if len(dreamerOmen.Data) != 10*3*4 { // 10 timesteps * 3 dims * 4 bytes
		t.Errorf("omen data length = %d, want %d", len(dreamerOmen.Data), 10*3*4)
	}

	// Verify uncert block
	uncertKey := "uncert/joint_pos/dreamer/variance"
	if ep.Uncerts[uncertKey] == nil {
		t.Fatalf("Uncerts[%s] is nil", uncertKey)
	}
	if len(ep.Uncerts[uncertKey].Data) != 10*3*4 {
		t.Errorf("uncert data length = %d, want %d", len(ep.Uncerts[uncertKey].Data), 10*3*4)
	}

	// Verify residual block
	if ep.Residuals["joint_pos"] == nil {
		t.Fatal("Residuals[joint_pos] is nil")
	}
	if ep.Residuals["joint_pos"].Type != "sign2nddiff" {
		t.Errorf("residual type = %q, want %q", ep.Residuals["joint_pos"].Type, "sign2nddiff")
	}
}

func TestOpenWShardGoldenMultiModal(t *testing.T) {
	path := filepath.Join("..", "..", "golden", "multimodal.wshard")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("fixture missing: %v", err)
	}

	ep, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard: %v", err)
	}
	if ep.ID != "golden_multimodal" {
		t.Fatalf("ID = %q, want %q", ep.ID, "golden_multimodal")
	}
	if ep.LengthT != 5 {
		t.Fatalf("LengthT = %d, want 5", ep.LengthT)
	}
	// Should have 3 observation channels: obs/rgb, obs/depth, obs/proprioception
	if len(ep.Observations) != 3 {
		t.Fatalf("Observations = %d, want 3", len(ep.Observations))
	}
	// Verify modalities are preserved
	rgbCh := ep.Observations["obs/rgb"]
	if rgbCh == nil {
		t.Fatal("obs/rgb channel missing")
	}
	if rgbCh.Modality != "rgb" {
		t.Errorf("obs/rgb modality = %q, want %q", rgbCh.Modality, "rgb")
	}
}

func TestOpenWShardGoldenLatentAction(t *testing.T) {
	path := filepath.Join("..", "..", "golden", "latent_action.wshard")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("fixture missing: %v", err)
	}

	ep, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard: %v", err)
	}
	if ep.ID != "golden_latent_action" {
		t.Fatalf("ID = %q, want %q", ep.ID, "golden_latent_action")
	}
	if ep.LengthT != 8 {
		t.Fatalf("LengthT = %d, want 8", ep.LengthT)
	}

	// Verify latent action via GetLatentActions
	latent := ep.GetLatentActions("genie3")
	if latent == nil {
		t.Fatal("GetLatentActions(genie3) returned nil")
	}
	if len(latent.Data) != 8*16*4 { // 8 timesteps * 16 dims * 4 bytes
		t.Errorf("latent data length = %d, want %d", len(latent.Data), 8*16*4)
	}

	// Verify codebook
	codebook := ep.GetLatentActionCodebook("genie3")
	if codebook == nil {
		t.Fatal("GetLatentActionCodebook(genie3) returned nil")
	}
	if len(codebook.Data) != 8*4 { // 8 timesteps * 4 bytes (i32)
		t.Errorf("codebook data length = %d, want %d", len(codebook.Data), 8*4)
	}
}

// ============================================================
// Identity (meta/identity, glyph SPEC-CANON.md §4)
// ============================================================

func identityEpisode() *WShardEpisode {
	const T = 20
	state := make([]byte, T*4*4)
	ctrl := make([]byte, T*2*4)
	for i := range state {
		state[i] = byte(i * 7)
	}
	for i := range ctrl {
		ctrl[i] = byte(i * 13)
	}
	rewards := make([]float32, T)
	dones := make([]bool, T)
	for i := range rewards {
		rewards[i] = float32(i) * 0.25
	}
	dones[T-1] = true
	return &WShardEpisode{
		ID:       "identity-ep",
		EnvID:    "identity-env",
		LengthT:  T,
		Timebase: WShardTimebase{Type: "ticks", TickHz: 30},
		Observations: map[string]*WShardChannel{
			"state": {Name: "state", DType: "float32", Shape: []int{4}, Data: state},
		},
		Actions: map[string]*WShardChannel{
			"ctrl": {Name: "ctrl", DType: "float32", Shape: []int{2}, Data: ctrl},
		},
		Rewards:       rewards,
		Terminations:  dones,
		TimestepRange: [2]int{0, T - 1},
	}
}

func TestIdentityIsContentNotLayout(t *testing.T) {
	// Two writes of one episode: one identity. One content change: another.
	dir := t.TempDir()
	ids := map[string]bool{}
	for _, name := range []string{"a.wshard", "b.wshard"} {
		p := filepath.Join(dir, name)
		if err := CreateWShard(p, identityEpisode()); err != nil {
			t.Fatal(err)
		}
		verified, err := VerifyIdentity(p)
		if err != nil {
			t.Fatal(err)
		}
		trusted, err := EpisodeIdentity(p)
		if err != nil {
			t.Fatal(err)
		}
		if verified != trusted || len(verified) != 64 {
			t.Fatalf("VerifyIdentity %q != EpisodeIdentity %q", verified, trusted)
		}
		ids[verified] = true
	}
	if len(ids) != 1 {
		t.Fatalf("same content, %d identities: %v", len(ids), ids)
	}
	ep := identityEpisode()
	ep.Observations["state"].Data[0] ^= 1
	p := filepath.Join(dir, "c.wshard")
	if err := CreateWShard(p, ep); err != nil {
		t.Fatal(err)
	}
	id, err := VerifyIdentity(p)
	if err != nil {
		t.Fatal(err)
	}
	if ids[id] {
		t.Fatal("one flipped bit, same identity")
	}
}

func TestIdentityBlockIsCanonicalJSON(t *testing.T) {
	// Pinned bytes: what Python's glyph.canon_json emits for the same leaf map.
	got, err := identityBlockBytes(map[string]string{"signal/b": "22", "meta/a": "11"})
	if err != nil {
		t.Fatal(err)
	}
	want := `{"entries":{"meta/a":"11","signal/b":"22"},"leaf":"sha256","v":1}`
	if string(got) != want {
		t.Fatalf("identity block\n got %s\nwant %s", got, want)
	}
}

func TestIdentityCatchesForgedCRC(t *testing.T) {
	// CRC32C is recomputable by whoever edits the file; the identity is not.
	// Flip a signal byte AND fix its CRC: OpenWShard is happy, VerifyIdentity is not.
	p := filepath.Join(t.TempDir(), "ep.wshard")
	if err := CreateWShard(p, identityEpisode()); err != nil {
		t.Fatal(err)
	}
	r, err := OpenShard(p)
	if err != nil {
		t.Fatal(err)
	}
	i := r.Lookup("signal/state")
	if i < 0 {
		t.Fatal("signal/state not found")
	}
	e := *r.GetEntryInfo(i)
	r.Close()

	buf, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	buf[e.DataOffset] ^= 0xFF
	block := buf[e.DataOffset : e.DataOffset+e.DiskSize]
	crc := crc32.Checksum(block, crc32.MakeTable(crc32.Castagnoli))
	binary.LittleEndian.PutUint32(buf[ShardHeaderSize+i*ShardIndexEntrySize+40:], crc)
	if err := os.WriteFile(p, buf, 0644); err != nil {
		t.Fatal(err)
	}

	if _, err := OpenWShard(p); err != nil {
		t.Fatalf("CRC matches, the container should not notice: %v", err)
	}
	_, err = VerifyIdentity(p)
	if err == nil || !strings.Contains(err.Error(), "signal/state") {
		t.Fatalf("VerifyIdentity should name signal/state, got %v", err)
	}
}

func TestGoldenIdentityVerifies(t *testing.T) {
	// The standalone generator in golden/ writes meta/identity independently;
	// shard.VerifyIdentity must re-derive it, including through compressed entries.
	hashesPath := filepath.Join("..", "..", "golden", "golden_hashes.json")
	raw, err := os.ReadFile(hashesPath)
	if err != nil {
		t.Skip("no golden_hashes.json")
	}
	var hashes map[string]any
	if err := json.Unmarshal(raw, &hashes); err != nil {
		t.Fatal(err)
	}
	n := 0
	for k, v := range hashes {
		if !strings.HasPrefix(k, "identity_") {
			continue
		}
		p := filepath.Join("..", "..", "golden", strings.TrimPrefix(k, "identity_")+".wshard")
		got, err := VerifyIdentity(p)
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		if got != v.(string) {
			t.Fatalf("%s: identity %s, golden_hashes says %s", p, got, v)
		}
		n++
	}
	if n == 0 {
		t.Skip("golden_hashes.json has no identity_* keys (regenerate)")
	}
}

// TestVerifyIdentityAgainst pins the difference in kind between the two calls.
// An attacker who rewrites a block also reseals meta/identity, so the file
// re-verifies against itself happily: VerifyIdentity proves internal
// consistency (no bit rot, no truncation) and nothing about origin. Only
// comparing against a 64-hex obtained out of band detects the edit. An API
// whose reachable call is the one that proves nothing is a footgun, so the
// stronger call has its own name.
func TestVerifyIdentityAgainst(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "a.wshard")
	if err := CreateWShard(p, identityEpisode()); err != nil {
		t.Fatal(err)
	}
	sealed, err := VerifyIdentity(p)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := VerifyIdentityAgainst(p, sealed); err != nil || got != sealed {
		t.Fatalf("VerifyIdentityAgainst(matching) = %q, %v; want %q, nil", got, err, sealed)
	}

	// A different episode: internally consistent, but not that identity.
	q := filepath.Join(dir, "b.wshard")
	other := identityEpisode()
	other.Observations["state"].Data[0] ^= 1
	if err := CreateWShard(q, other); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyIdentity(q); err != nil {
		t.Fatalf("edited file must still self-verify, that is the point: %v", err)
	}
	if _, err := VerifyIdentityAgainst(q, sealed); err == nil {
		t.Fatal("VerifyIdentityAgainst(wrong identity) = nil error; want mismatch")
	}

	if _, err := VerifyIdentityAgainst(p, "abc"); err == nil {
		t.Fatal("VerifyIdentityAgainst(short expected) = nil error; want length error")
	}
}

func TestGoldenResavePreservesAllSixIdentities(t *testing.T) {
	hashesPath := filepath.Join("..", "..", "golden", "golden_hashes.json")
	raw, err := os.ReadFile(hashesPath)
	if err != nil {
		t.Fatalf("read golden_hashes.json: %v", err)
	}
	var hashes map[string]any
	if err := json.Unmarshal(raw, &hashes); err != nil {
		t.Fatalf("parse golden_hashes.json: %v", err)
	}

	count := 0
	for k, v := range hashes {
		if !strings.HasPrefix(k, "identity_") {
			continue
		}
		count++
		stem := strings.TrimPrefix(k, "identity_")
		wantID := v.(string)
		srcPath := filepath.Join("..", "..", "golden", stem+".wshard")

		ep, err := OpenWShard(srcPath)
		if err != nil {
			t.Fatalf("OpenWShard(%s): %v", srcPath, err)
		}

		for _, comp := range []CompressType{CompressNone, CompressZstd, CompressLZ4} {
			outPath := filepath.Join(t.TempDir(), stem+".wshard")
			if err := CreateWShardWithOptions(outPath, ep, CreateWShardOptions{
				Compression: comp,
				Align:       Align32,
			}); err != nil {
				t.Fatalf("CreateWShardWithOptions(%s, comp=%d): %v", stem, comp, err)
			}
			gotID, err := VerifyIdentity(outPath)
			if err != nil {
				t.Fatalf("VerifyIdentity(%s, comp=%d): %v", stem, comp, err)
			}
			if gotID != wantID {
				t.Fatalf("%s (comp=%d): resaved identity %s != golden %s", stem, comp, gotID, wantID)
			}
		}
	}
	if count != 6 {
		t.Fatalf("expected 6 golden identity_* entries, checked %d", count)
	}
}

func TestOptionalRewardAndDoneRoundtrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "obs_only.wshard")

	ep := &WShardEpisode{
		ID:       "obs-only-001",
		EnvID:    "",
		LengthT:  5,
		Timebase: WShardTimebase{Type: "ticks", TickHz: 20},
		Observations: map[string]*WShardChannel{
			"proprio": {
				Name:  "proprio",
				DType: "f32",
				Shape: []int{4},
				Data:  make([]byte, 5*4*4),
			},
		},
		Truncations: []bool{false, false, false, false, true},
		// Rewards and Terminations intentionally nil
	}

	if err := CreateWShard(path, ep); err != nil {
		t.Fatalf("CreateWShard: %v", err)
	}
	if _, err := VerifyIdentity(path); err != nil {
		t.Fatalf("VerifyIdentity: %v", err)
	}

	// Ensure neither "reward" nor "done" block was emitted on disk
	r, err := OpenShard(path)
	if err != nil {
		t.Fatalf("OpenShard: %v", err)
	}
	if r.Lookup("reward") >= 0 {
		t.Error("unexpected reward block written when Rewards == nil")
	}
	if r.Lookup("done") >= 0 {
		t.Error("unexpected done block written when Terminations == nil")
	}
	r.Close()

	got, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard on observation-only episode failed: %v", err)
	}
	if got.Rewards != nil {
		t.Errorf("Rewards = %v, want nil", got.Rewards)
	}
	if got.Terminations != nil {
		t.Errorf("Terminations = %v, want nil", got.Terminations)
	}
	if !reflect.DeepEqual(got.Truncations, ep.Truncations) {
		t.Errorf("Truncations = %v, want %v", got.Truncations, ep.Truncations)
	}
}

func TestOpenWShardWithOptionsLaneAndChannelPreSeekFilter(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "lanes.wshard")

	const T = 32
	heavyData := make([]byte, T*64*4)
	for i := range heavyData {
		heavyData[i] = byte(i % 7) // compressible
	}
	fastData := make([]byte, T*2*4)
	for i := range fastData {
		fastData[i] = byte((i * 11) % 256)
	}

	ep := &WShardEpisode{
		ID:       "lane-filter-ep",
		EnvID:    "FilterEnv-v0",
		LengthT:  T,
		Timebase: WShardTimebase{Type: "ticks", TickHz: 30},
		Observations: map[string]*WShardChannel{
			"heavy": {Name: "heavy", DType: "f32", Shape: []int{64}, Data: heavyData},
			"fast":  {Name: "fast", DType: "f32", Shape: []int{2}, Data: fastData},
		},
		Actions: map[string]*WShardChannel{
			"ctrl": {Name: "ctrl", DType: "f32", Shape: []int{2}, Data: make([]byte, T*2*4)},
		},
		Rewards:      make([]float32, T),
		Terminations: make([]bool, T),
		Omens: map[string]map[string]*WShardChannel{
			"fast": {
				"wm": {Name: "omen/fast/wm", DType: "f32", Shape: []int{2}, Data: make([]byte, T*2*4)},
			},
		},
		Uncerts: map[string]*WShardChannel{
			"uncert/fast/wm/std": {Name: "uncert/fast/wm/std", DType: "f32", Shape: []int{2}, Data: make([]byte, T*2*4)},
		},
		Residuals: map[string]*WShardResidual{
			"fast": {ChannelID: "fast", Type: "sign2nddiff", Data: make([]byte, (T+7)/8)},
		},
	}

	if err := CreateWShardWithOptions(path, ep, CreateWShardOptions{Compression: CompressZstd}); err != nil {
		t.Fatalf("CreateWShardWithOptions: %v", err)
	}

	// 1. Unknown lane MUST fail closed immediately.
	for _, bad := range []string{"", "obs", "meta", "signals", "unknown_lane"} {
		if _, err := OpenWShardWithOptions(path, OpenWShardOptions{Lanes: []string{bad}}); err == nil {
			t.Fatalf("expected error for unknown lane %q, got nil", bad)
		}
	}

	// 2. Corrupt signal/heavy compressed bytes on disk to prove skipped blocks
	//    are NEVER read or decompressed when excluded by Lanes or Channels!
	r, err := OpenShard(path)
	if err != nil {
		t.Fatalf("OpenShard: %v", err)
	}
	heavyIdx := r.Lookup("signal/heavy")
	if heavyIdx < 0 {
		t.Fatal("signal/heavy missing")
	}
	heavyEntry := *r.GetEntryInfo(heavyIdx)
	r.Close()

	corruptPath := filepath.Join(dir, "corrupt_heavy.wshard")
	rawBytes, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	for off := heavyEntry.DataOffset; off < heavyEntry.DataOffset+heavyEntry.DiskSize; off++ {
		rawBytes[off] ^= 0xAA
	}
	if err := os.WriteFile(corruptPath, rawBytes, 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	// Unfiltered OpenWShard MUST fail on the corrupted signal/heavy block.
	if _, err := OpenWShard(corruptPath); err == nil {
		t.Fatal("expected unfiltered OpenWShard to fail on corrupted signal/heavy")
	}

	// Lane-filtered read (Lanes: ["residual", "omen"]) skips signal/heavy before reading!
	gotLanes, err := OpenWShardWithOptions(corruptPath, OpenWShardOptions{
		Lanes: []string{"residual", "omen"},
	})
	if err != nil {
		t.Fatalf("OpenWShardWithOptions(Lanes=[residual, omen]) failed: %v", err)
	}
	if len(gotLanes.Observations) != 0 || len(gotLanes.Actions) != 0 {
		t.Errorf("expected empty Observations/Actions, got %d/%d", len(gotLanes.Observations), len(gotLanes.Actions))
	}
	if gotLanes.Rewards != nil || gotLanes.Terminations != nil {
		t.Errorf("expected nil Rewards/Terminations when excluded by Lanes")
	}
	if gotLanes.Residuals["fast"] == nil || gotLanes.Omens["fast"]["wm"] == nil {
		t.Fatal("expected residual and omen for 'fast' to be loaded")
	}

	// Channel+Lane intersection read (Channels: ["fast"], Lanes: ["signal"]) skips signal/heavy!
	gotChan, err := OpenWShardWithOptions(corruptPath, OpenWShardOptions{
		Channels: []string{"fast"},
		Lanes:    []string{"signal"},
	})
	if err != nil {
		t.Fatalf("OpenWShardWithOptions(Channels=[fast], Lanes=[signal]) failed: %v", err)
	}
	if len(gotChan.Observations) != 1 || gotChan.Observations["fast"] == nil {
		t.Fatalf("expected only 'fast' observation, got %v", gotChan.Observations)
	}
	if !reflect.DeepEqual(gotChan.Observations["fast"].Data, fastData) {
		t.Error("fast observation data mismatch")
	}
}

func TestRealWSRLLabPushTAndDerivedEpisodes(t *testing.T) {
	const (
		pushTPath   = "/home/omen/wsrl-lab/pusht-wshard/wshard/episode_000000.wshard"
		derivedPath = "/home/omen/wsrl-lab/pusht-derived/episode_000000.wshard"
	)
	if _, err := os.Stat(pushTPath); err != nil {
		t.Skipf("wsrl-lab fixture not present on this host: %v", err)
	}
	if _, err := os.Stat(derivedPath); err != nil {
		t.Skipf("wsrl-lab derived fixture not present on this host: %v", err)
	}

	// 1. Verify and open real zstd-compressed PushT episode
	pushTID, err := VerifyIdentity(pushTPath)
	if err != nil {
		t.Fatalf("VerifyIdentity(pusht): %v", err)
	}
	if len(pushTID) != 64 {
		t.Fatalf("unexpected PushT identity %q", pushTID)
	}

	pushTEp, err := OpenWShard(pushTPath)
	if err != nil {
		t.Fatalf("OpenWShard(pusht): %v", err)
	}
	if pushTEp.ID != "lerobot_pusht_ep000000" || pushTEp.LengthT != 161 {
		t.Fatalf("PushT episode meta mismatch: ID=%q LengthT=%d", pushTEp.ID, pushTEp.LengthT)
	}
	if len(pushTEp.Observations) != 4 || len(pushTEp.Actions) != 1 {
		t.Fatalf("PushT channels: obs=%d act=%d", len(pushTEp.Observations), len(pushTEp.Actions))
	}
	if len(pushTEp.Rewards) != 161 || len(pushTEp.Terminations) != 161 {
		t.Fatalf("PushT reward/done len: %d/%d", len(pushTEp.Rewards), len(pushTEp.Terminations))
	}

	// Selective read on PushT: load only state without decompressing 4.45 MB image block
	stateOnly, err := OpenWShardWithOptions(pushTPath, OpenWShardOptions{
		Channels: []string{"state"},
		Lanes:    []string{"signal"},
	})
	if err != nil {
		t.Fatalf("OpenWShardWithOptions(pusht state): %v", err)
	}
	if len(stateOnly.Observations) != 1 || stateOnly.Observations["state"] == nil {
		t.Fatalf("expected only state observation, got %d", len(stateOnly.Observations))
	}

	// 2. Verify and open real derived PushT episode (no reward, no done, provenance link!)
	derivedID, err := VerifyIdentity(derivedPath)
	if err != nil {
		t.Fatalf("VerifyIdentity(pusht-derived): %v", err)
	}
	if len(derivedID) != 64 {
		t.Fatalf("unexpected derived identity %q", derivedID)
	}

	derivedEp, err := OpenWShard(derivedPath)
	if err != nil {
		t.Fatalf("OpenWShard(pusht-derived): %v", err)
	}
	if derivedEp.LengthT != 161 {
		t.Fatalf("derived LengthT = %d, want 161", derivedEp.LengthT)
	}
	if derivedEp.Rewards != nil || derivedEp.Terminations != nil {
		t.Fatalf("expected nil Rewards & Terminations on derived shard, got %v / %v", derivedEp.Rewards, derivedEp.Terminations)
	}
	if derivedEp.Provenance == nil || derivedEp.Provenance.PrevIdentity != pushTID {
		t.Fatalf("derived Provenance.PrevIdentity = %v, want %q", derivedEp.Provenance, pushTID)
	}
	if derivedEp.Omens["latent"]["dyn_v1"] == nil || derivedEp.Omens["latent"]["dyn_v1"].DType != "f32" {
		t.Fatalf("derived omen missing or wrong dtype: %+v", derivedEp.Omens["latent"])
	}
	if derivedEp.Uncerts["uncert/latent/dyn_v1/variance"] == nil {
		t.Fatal("derived uncert missing")
	}
	if derivedEp.Residuals["latent"] == nil {
		t.Fatal("derived residual missing")
	}

	// Lane-selective read for residual-only on pusht-derived
	resOnly, err := OpenWShardWithOptions(derivedPath, OpenWShardOptions{
		Lanes: []string{"residual"},
	})
	if err != nil {
		t.Fatalf("OpenWShardWithOptions(derived residual): %v", err)
	}
	if len(resOnly.Observations) != 0 || len(resOnly.Omens) != 0 || len(resOnly.Uncerts) != 0 {
		t.Fatalf("expected only residual lane loaded, got obs=%d omens=%d uncerts=%d",
			len(resOnly.Observations), len(resOnly.Omens), len(resOnly.Uncerts))
	}
	if resOnly.Residuals["latent"] == nil || len(resOnly.Residuals["latent"].Data) != 800 {
		t.Fatalf("expected 800-byte latent residual, got %+v", resOnly.Residuals["latent"])
	}
}

func TestTickHz1024BankersRoundingIdentityParity(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "hz1024.wshard")

	// 1e9 / 1024.0 == 976562.5 exact in IEEE-754 float64.
	// Round-half-to-even MUST produce dt_ns = 976562 (matching Python round()), NOT 976563.
	ep := &WShardEpisode{
		ID:       "hz1024",
		EnvID:    "imu",
		LengthT:  2,
		Timebase: WShardTimebase{Type: "ticks", TickHz: 1024.0},
		Observations: map[string]*WShardChannel{
			"acc": {Name: "acc", DType: "f32", Shape: []int{3}, Data: make([]byte, 2*3*4)},
		},
	}
	if err := CreateWShard(path, ep); err != nil {
		t.Fatalf("CreateWShard: %v", err)
	}

	r, err := OpenShard(path)
	if err != nil {
		t.Fatalf("OpenShard: %v", err)
	}
	epRaw, err := r.ReadEntryByName("meta/episode")
	r.Close()
	if err != nil {
		t.Fatalf("read meta/episode: %v", err)
	}
	wantMeta := `{"env_id":"imu","episode_id":"hz1024","length_T":2,"timebase":{"dt_ns":976562,"tick_hz":1024,"type":"ticks"}}`
	if string(epRaw) != wantMeta {
		t.Fatalf("meta/episode:\n got %s\nwant %s", epRaw, wantMeta)
	}

	id1, err := VerifyIdentity(path)
	if err != nil {
		t.Fatalf("VerifyIdentity: %v", err)
	}
	const wantPyIdentity = "c53a2fd49ee70a33c00dedf4dbf54b21d859fbeff2c288cdccdccaa204cbab89"
	if id1 != wantPyIdentity {
		t.Fatalf("1024 Hz identity %s != Python canonical identity %s", id1, wantPyIdentity)
	}
	loaded, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard: %v", err)
	}
	resaved := filepath.Join(dir, "hz1024_resaved.wshard")
	if err := CreateWShard(resaved, loaded); err != nil {
		t.Fatalf("CreateWShard(resaved): %v", err)
	}
	id2, err := VerifyIdentity(resaved)
	if err != nil || id1 != id2 {
		t.Fatalf("resaved identity = (%s, %v), want (%s, nil)", id2, err, id1)
	}

	// Also verify 5120.0 Hz (1e9 / 5120 == 195312.5 -> 195312).
	if tb := episodeTimebaseMeta(WShardTimebase{Type: "ticks", TickHz: 5120.0}); tb.DtNS != 195312 {
		t.Fatalf("5120 Hz DtNS = %d, want 195312", tb.DtNS)
	}
}

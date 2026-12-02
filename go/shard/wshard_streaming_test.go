package shard

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestStreamingWriterBasic(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "stream_test.wshard")

	defs := []*WShardChannelDef{
		{Name: "state", DType: "f32", Shape: []int{2}},
	}

	w, err := NewWShardStreamWriter(path, "stream-001", defs,
		WithMaxTimesteps(100),
	)
	if err != nil {
		t.Fatalf("NewWShardStreamWriter: %v", err)
	}

	if err := w.BeginEpisode("CartPole-v1", WShardTimebase{Type: "ticks", TickHz: 30}); err != nil {
		t.Fatalf("BeginEpisode: %v", err)
	}

	T := 10
	for i := 0; i < T; i++ {
		obsBuf := make([]byte, 2*4) // 2 floats
		binary.LittleEndian.PutUint32(obsBuf[0:4], math.Float32bits(float32(i)))
		binary.LittleEndian.PutUint32(obsBuf[4:8], math.Float32bits(float32(i)*0.5))

		actBuf := make([]byte, 2*4)
		binary.LittleEndian.PutUint32(actBuf[0:4], math.Float32bits(0.1))
		binary.LittleEndian.PutUint32(actBuf[4:8], math.Float32bits(0.2))

		err := w.WriteTimestep(i,
			map[string][]byte{"state": obsBuf},
			map[string][]byte{"state": actBuf},
			float32(i)*0.1,
			i == T-1,
		)
		if err != nil {
			t.Fatalf("WriteTimestep(%d): %v", i, err)
		}
	}

	totalSize, err := w.EndEpisode()
	if err != nil {
		t.Fatalf("EndEpisode: %v", err)
	}
	if totalSize <= 0 {
		t.Fatalf("totalSize = %d, want > 0", totalSize)
	}

	// Verify the .partial file is gone
	if _, err := os.Stat(path + ".partial"); !os.IsNotExist(err) {
		t.Error(".partial file still exists after EndEpisode")
	}

	// Verify the final file exists
	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("final file not found: %v", err)
	}
	if info.Size() != totalSize {
		t.Errorf("file size = %d, want %d", info.Size(), totalSize)
	}

	// Read it back with OpenWShard
	ep, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard: %v", err)
	}
	if ep.ID != "stream-001" {
		t.Errorf("ID = %q, want %q", ep.ID, "stream-001")
	}
	if ep.LengthT != T {
		t.Errorf("LengthT = %d, want %d", ep.LengthT, T)
	}
	if len(ep.Rewards) != T {
		t.Errorf("Rewards length = %d, want %d", len(ep.Rewards), T)
	}
	if len(ep.Terminations) != T {
		t.Errorf("Terminations length = %d, want %d", len(ep.Terminations), T)
	}
	if !ep.Terminations[T-1] {
		t.Error("last termination should be true")
	}
}

func TestStreamingWriterCloseWithoutFinalize(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "abandon.wshard")

	defs := []*WShardChannelDef{
		{Name: "x", DType: "f32", Shape: []int{1}},
	}
	w, err := NewWShardStreamWriter(path, "abandon-001", defs)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.BeginEpisode("test", WShardTimebase{Type: "ticks", TickHz: 10}); err != nil {
		t.Fatal(err)
	}

	// Write a few timesteps then abandon
	for i := 0; i < 3; i++ {
		buf := make([]byte, 4)
		binary.LittleEndian.PutUint32(buf, math.Float32bits(1.0))
		w.WriteTimestep(i, map[string][]byte{"x": buf}, nil, 0, false)
	}

	// Close without EndEpisode should clean up .partial
	w.Close()

	if _, err := os.Stat(path + ".partial"); !os.IsNotExist(err) {
		t.Error(".partial file should be removed on Close without finalize")
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Error("final file should not exist when not finalized")
	}
}

// TestWithFlushIntervalRejected pins that the option fails loudly. A block's
// index entry is a single (offset, size) extent, so a periodic flush would
// interleave blocks while each extent grew over its neighbours' bytes -- shape,
// length and CRC all still check out, and the values are another channel's.
// Accepting the option and ignoring it hands that silence to the caller who
// asked for durability, so it is an error instead.
func TestWithFlushIntervalRejected(t *testing.T) {
	defs := []*WShardChannelDef{{Name: "state", DType: "f32", Shape: []int{2}}}
	w, err := NewWShardStreamWriter(filepath.Join(t.TempDir(), "e.wshard"),
		"ep", defs, WithFlushInterval(4))
	if err == nil {
		t.Fatal("NewWShardStreamWriter with WithFlushInterval: want error, got nil")
	}
	if w != nil {
		t.Errorf("writer = %v; want nil alongside the error", w)
	}
}

func TestStreamingWriterCompressionAndIdentityParity(t *testing.T) {
	dir := t.TempDir()
	const T = 64

	defs := []*WShardChannelDef{
		{Name: "state", DType: "f32", Shape: []int{8}, Modality: "proprioception"},
		{Name: "ctrl", DType: "f32", Shape: []int{4}},
	}

	// Build identical batch episode
	stateAll := make([]byte, T*8*4)
	ctrlAll := make([]byte, T*4*4)
	rewards := make([]float32, T)
	dones := make([]bool, T)
	for step := 0; step < T; step++ {
		for j := 0; j < 8; j++ {
			binary.LittleEndian.PutUint32(stateAll[(step*8+j)*4:], math.Float32bits(float32(step%4)*0.5))
		}
		for j := 0; j < 4; j++ {
			binary.LittleEndian.PutUint32(ctrlAll[(step*4+j)*4:], math.Float32bits(0.25))
		}
		rewards[step] = 1.0
	}
	dones[T-1] = true

	batchEp := &WShardEpisode{
		ID:       "stream-comp-parity",
		EnvID:    "CompEnv-v0",
		LengthT:  T,
		Timebase: WShardTimebase{Type: "ticks", TickHz: 50},
		Observations: map[string]*WShardChannel{
			"state": {Name: "state", DType: "f32", Shape: []int{8}, Data: stateAll, Modality: "proprioception"},
		},
		Actions: map[string]*WShardChannel{
			"ctrl": {Name: "ctrl", DType: "f32", Shape: []int{4}, Data: ctrlAll},
		},
		Rewards:      rewards,
		Terminations: dones,
	}

	batchNonePath := filepath.Join(dir, "batch_none.wshard")
	if err := CreateWShard(batchNonePath, batchEp); err != nil {
		t.Fatalf("CreateWShard: %v", err)
	}
	wantID, err := VerifyIdentity(batchNonePath)
	if err != nil {
		t.Fatalf("VerifyIdentity(batch_none): %v", err)
	}

	for _, comp := range []CompressType{CompressNone, CompressZstd, CompressLZ4} {
		// Batch with options
		batchPath := filepath.Join(dir, "batch_"+string(rune('0'+comp))+".wshard")
		if err := CreateWShardWithOptions(batchPath, batchEp, CreateWShardOptions{Compression: comp}); err != nil {
			t.Fatalf("CreateWShardWithOptions(comp=%d): %v", comp, err)
		}
		gotBatchID, err := VerifyIdentity(batchPath)
		if err != nil {
			t.Fatalf("VerifyIdentity(batch comp=%d): %v", comp, err)
		}
		if gotBatchID != wantID {
			t.Fatalf("batch comp=%d identity %s != %s", comp, gotBatchID, wantID)
		}

		// Stream with WithStreamCompression
		streamPath := filepath.Join(dir, "stream_"+string(rune('0'+comp))+".wshard")
		w, err := NewWShardStreamWriter(streamPath, "stream-comp-parity", defs, WithStreamCompression(comp))
		if err != nil {
			t.Fatalf("NewWShardStreamWriter(comp=%d): %v", comp, err)
		}
		if err := w.BeginEpisode("CompEnv-v0", WShardTimebase{Type: "ticks", TickHz: 50}); err != nil {
			t.Fatalf("BeginEpisode: %v", err)
		}
		for step := 0; step < T; step++ {
			sStep := stateAll[step*8*4 : (step+1)*8*4]
			cStep := ctrlAll[step*4*4 : (step+1)*4*4]
			if err := w.WriteTimestep(step, map[string][]byte{"state": sStep}, map[string][]byte{"ctrl": cStep}, rewards[step], dones[step]); err != nil {
				t.Fatalf("WriteTimestep(%d): %v", step, err)
			}
		}
		if _, err := w.EndEpisode(); err != nil {
			t.Fatalf("EndEpisode(comp=%d): %v", comp, err)
		}

		gotStreamID, err := VerifyIdentity(streamPath)
		if err != nil {
			t.Fatalf("VerifyIdentity(stream comp=%d): %v", comp, err)
		}
		if gotStreamID != wantID {
			t.Fatalf("stream comp=%d identity %s != batch %s", comp, gotStreamID, wantID)
		}

		// Verify WithStreamCompression actually compressed signal/state on disk!
		if comp != CompressNone {
			r, err := OpenShard(streamPath)
			if err != nil {
				t.Fatalf("OpenShard: %v", err)
			}
			idx := r.Lookup("signal/state")
			info := r.GetEntryInfo(idx)
			r.Close()
			if !info.IsCompressed() || info.DiskSize >= info.OrigSize {
				t.Fatalf("comp=%d: expected signal/state to be compressed on disk (flags=0x%x disk=%d orig=%d)",
					comp, info.Flags, info.DiskSize, info.OrigSize)
			}
		}
	}
}

func TestStreamingWriterTimestepIndexHandling(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "ticks_stream.wshard")
	defs := []*WShardChannelDef{{Name: "x", DType: "f32", Shape: []int{1}}}

	w, err := NewWShardStreamWriter(path, "ticks-ep", defs)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.BeginEpisode("Env", WShardTimebase{Type: "ticks", TickHz: 10}); err != nil {
		t.Fatal(err)
	}

	stepBuf := make([]byte, 4)
	// Negative t rejected
	if err := w.WriteTimestep(-1, map[string][]byte{"x": stepBuf}, nil, 0, false); err == nil {
		t.Fatal("expected error for negative timestep t=-1")
	}
	// Wrong byte size rejected without corrupting state
	if err := w.WriteTimestep(10, map[string][]byte{"x": []byte{1, 2}}, nil, 0, false); err == nil {
		t.Fatal("expected error for wrong byte length")
	}

	// Custom strictly increasing tick indices
	wantTicks := []int32{10, 12, 15}
	for i, tick := range wantTicks {
		if err := w.WriteTimestep(int(tick), map[string][]byte{"x": stepBuf}, nil, float32(i), i == len(wantTicks)-1); err != nil {
			t.Fatalf("WriteTimestep(%d): %v", tick, err)
		}
	}
	// Duplicate and backwards t rejected
	if err := w.WriteTimestep(15, map[string][]byte{"x": stepBuf}, nil, 0, false); err == nil {
		t.Fatal("expected error for duplicate timestep 15")
	}
	if err := w.WriteTimestep(14, map[string][]byte{"x": stepBuf}, nil, 0, false); err == nil {
		t.Fatal("expected error for backwards timestep 14 < 15")
	}

	if _, err := w.EndEpisode(); err != nil {
		t.Fatalf("EndEpisode: %v", err)
	}

	ep, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard: %v", err)
	}
	if len(ep.Ticks) != len(wantTicks) {
		t.Fatalf("Ticks = %v, want %v", ep.Ticks, wantTicks)
	}
	for i, want := range wantTicks {
		if ep.Ticks[i] != want {
			t.Errorf("Ticks[%d] = %d, want %d", i, ep.Ticks[i], want)
		}
	}
}

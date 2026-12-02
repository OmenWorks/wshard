// bench_go_test.go — Go benchmarks for sealed W-SHARD write/read across compression types.
//
// Remediations (PREREGISTERED_BENCHMARKS.md §1 & B5):
//   1. Replaces unsealed writeEpisodeComp with official shard.CreateWShardWithOptions
//      so NONE / ZSTD / LZ4 all write canonical sealed W-SHARD files with meta/identity
//      and time/ticks.
//   2. Excludes os.Remove(p) cleanup from benchmark timers via b.StopTimer()/b.StartTimer().
//   3. Benchmarks BOTH typed shard.OpenWShardWithOptions(Lanes/Channels) AND low-level
//      ShardReader.ReadEntryByName("action/ctrl") on sealed ~50 MB episodes.
//   4. Includes TestBenchOutputsVerifyIdentity proving 100% of benchmarked Go outputs
//      pass shard.VerifyIdentity and preserve identical 64-hex content identity.
//
// Run:
//   cd bench && GOCACHE=/tmp/go-build-cache go test -v -bench=. -benchmem -benchtime=200ms ./...
package bench

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/phenomenon0/wshard/go/shard"
)

const (
	T        = 1000
	jointDim = 7
	rgbH     = 84
	rgbW     = 84
	rgbC     = 3
	ctrlDim  = 7
)

var rawBytes = int64(
	T*jointDim*4 + // joint_pos f32[7]
		T*rgbH*rgbW*rgbC + // rgb u8[84,84,3]
		T*ctrlDim*4 + // ctrl f32[7]
		T*4 + // reward f32
		T*1, // done bool
)

func makeJointPos() []byte {
	rng := rand.New(rand.NewSource(42))
	buf := make([]byte, T*jointDim*4)
	for i := 0; i < T*jointDim; i++ {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(float32(rng.NormFloat64())))
	}
	return buf
}

func makeRGB() []byte {
	rng := rand.New(rand.NewSource(43))
	buf := make([]byte, T*rgbH*rgbW*rgbC)
	for t := 0; t < T; t++ {
		for row := 0; row < rgbH; row++ {
			base := float64(row) / float64(rgbH-1) * 255.0
			for col := 0; col < rgbW; col++ {
				for ch := 0; ch < rgbC; ch++ {
					noise := float64(rng.Intn(4)) - 2.0 // [-2, +1]
					v := base + noise
					if v < 0 {
						v = 0
					} else if v > 255 {
						v = 255
					}
					idx := t*rgbH*rgbW*rgbC + row*rgbW*rgbC + col*rgbC + ch
					buf[idx] = byte(v)
				}
			}
		}
	}
	return buf
}

func makeCtrl() []byte {
	rng := rand.New(rand.NewSource(44))
	buf := make([]byte, T*ctrlDim*4)
	for i := 0; i < T*ctrlDim; i++ {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(float32(rng.NormFloat64())))
	}
	return buf
}

func makeRewards() []float32 {
	rng := rand.New(rand.NewSource(45))
	r := make([]float32, T)
	for i := range r {
		r[i] = float32(rng.NormFloat64())
	}
	return r
}

func makeTerminations() []bool {
	rng := rand.New(rand.NewSource(46))
	t := make([]bool, T)
	for i := range t {
		t[i] = rng.Intn(100) == 0
	}
	return t
}

func makeEpisode() *shard.WShardEpisode {
	return &shard.WShardEpisode{
		ID:      "bench_ep",
		EnvID:   "BenchEnv-v0",
		LengthT: T,
		Timebase: shard.WShardTimebase{
			Type:   "ticks",
			TickHz: 30.0,
		},
		Observations: map[string]*shard.WShardChannel{
			"joint_pos": {
				Name:  "joint_pos",
				DType: "f32",
				Shape: []int{jointDim},
				Data:  makeJointPos(),
			},
			"rgb": {
				Name:  "rgb",
				DType: "u8",
				Shape: []int{rgbH, rgbW, rgbC},
				Data:  makeRGB(),
			},
		},
		Actions: map[string]*shard.WShardChannel{
			"ctrl": {
				Name:  "ctrl",
				DType: "f32",
				Shape: []int{ctrlDim},
				Data:  makeCtrl(),
			},
		},
		Rewards:      makeRewards(),
		Terminations: makeTerminations(),
	}
}

func makeDepthFiller(seed int64) []byte {
	rng := rand.New(rand.NewSource(seed))
	buf := make([]byte, T*rgbH*rgbW*1)
	for t := 0; t < T; t++ {
		for row := 0; row < rgbH; row++ {
			base := float64(row) / float64(rgbH-1) * 200.0
			for col := 0; col < rgbW; col++ {
				noise := float64(rng.Intn(4)) - 2.0
				v := base + noise
				if v < 0 {
					v = 0
				} else if v > 255 {
					v = 255
				}
				idx := t*rgbH*rgbW + row*rgbW + col
				buf[idx] = byte(v)
			}
		}
	}
	return buf
}

func makeLargeEpisode() *shard.WShardEpisode {
	ep := makeEpisode()
	ep.ID = "bench_partial"
	for i, tag := range []string{"a", "b", "c", "d"} {
		name := "depth_" + tag
		ep.Observations[name] = &shard.WShardChannel{
			Name:  name,
			DType: "u8",
			Shape: []int{rgbH, rgbW, 1},
			Data:  makeDepthFiller(int64(100 + i)),
		}
	}
	return ep
}

// ── Class 1 gate test: all Go benchmark outputs are valid sealed W-SHARDs ──────

func TestBenchOutputsVerifyIdentity(t *testing.T) {
	ep := makeEpisode()
	dir := t.TempDir()

	modes := []struct {
		name string
		comp shard.CompressType
	}{
		{"none", shard.CompressNone},
		{"zstd", shard.CompressZstd},
		{"lz4", shard.CompressLZ4},
	}

	var refID string
	for _, m := range modes {
		p := filepath.Join(dir, "ep_"+m.name+".wshard")
		if err := shard.CreateWShardWithOptions(p, ep, shard.CreateWShardOptions{Compression: m.comp}); err != nil {
			t.Fatalf("CreateWShardWithOptions(%s): %v", m.name, err)
		}
		id, err := shard.VerifyIdentity(p)
		if err != nil {
			t.Fatalf("VerifyIdentity(%s) failed: %v", m.name, err)
		}
		if len(id) != 64 {
			t.Fatalf("expected 64-hex identity for %s, got %q", m.name, id)
		}
		if refID == "" {
			refID = id
		} else if id != refID {
			t.Fatalf("identity drift under compression %s: got %s, want %s", m.name, id, refID)
		}

		// Verify time/ticks and meta/identity exist in the shard index
		r, err := shard.OpenShard(p)
		if err != nil {
			t.Fatalf("OpenShard(%s): %v", m.name, err)
		}
		if r.Lookup("meta/identity") < 0 {
			r.Close()
			t.Fatalf("%s missing meta/identity", m.name)
		}
		if r.Lookup("time/ticks") < 0 {
			r.Close()
			t.Fatalf("%s missing time/ticks", m.name)
		}
		r.Close()
	}

	// Also verify the ~50 MB partial-read fixture
	largePath := writeLargeEpisode(t, shard.CompressZstd)
	if _, err := shard.VerifyIdentity(largePath); err != nil {
		t.Fatalf("VerifyIdentity(large): %v", err)
	}
	partial, err := shard.OpenWShardWithOptions(largePath, shard.OpenWShardOptions{
		Lanes:    []string{"action"},
		Channels: []string{"ctrl"},
	})
	if err != nil {
		t.Fatalf("OpenWShardWithOptions(partial): %v", err)
	}
	if len(partial.Observations) != 0 {
		t.Fatalf("expected 0 observations on action-only filter, got %d", len(partial.Observations))
	}
	if ctrl, ok := partial.Actions["ctrl"]; !ok || len(ctrl.Data) != T*ctrlDim*4 {
		t.Fatalf("unexpected ctrl channel on partial load: %+v", partial.Actions["ctrl"])
	}
}

// ── benchmarks: sealed write (os.Remove excluded from timer) ──────────────────

func benchWriteWithComp(b *testing.B, comp shard.CompressType, filename string) {
	b.Helper()
	ep := makeEpisode()
	dir := b.TempDir()
	b.SetBytes(rawBytes)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		p := filepath.Join(dir, filename)
		if err := shard.CreateWShardWithOptions(p, ep, shard.CreateWShardOptions{Compression: comp}); err != nil {
			b.Fatal(err)
		}
		b.StopTimer()
		_ = os.Remove(p)
		b.StartTimer()
	}
}

func BenchmarkWriteNone(b *testing.B) {
	benchWriteWithComp(b, shard.CompressNone, "ep_none.wshard")
}

func BenchmarkWriteZstd(b *testing.B) {
	benchWriteWithComp(b, shard.CompressZstd, "ep_zstd.wshard")
}

func BenchmarkWriteLz4(b *testing.B) {
	benchWriteWithComp(b, shard.CompressLZ4, "ep_lz4.wshard")
}

// ── benchmarks: sealed read ───────────────────────────────────────────────────

func writeTempEpisode(tb testing.TB, comp shard.CompressType) string {
	tb.Helper()
	ep := makeEpisode()
	dir := tb.TempDir()
	p := filepath.Join(dir, "ep.wshard")
	if err := shard.CreateWShardWithOptions(p, ep, shard.CreateWShardOptions{Compression: comp}); err != nil {
		tb.Fatalf("CreateWShardWithOptions(comp=%d): %v", comp, err)
	}
	if _, err := shard.VerifyIdentity(p); err != nil {
		tb.Fatalf("VerifyIdentity(comp=%d): %v", comp, err)
	}
	return p
}

func BenchmarkReadNone(b *testing.B) {
	p := writeTempEpisode(b, shard.CompressNone)
	b.SetBytes(rawBytes)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := shard.OpenWShard(p); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkReadZstd(b *testing.B) {
	p := writeTempEpisode(b, shard.CompressZstd)
	b.SetBytes(rawBytes)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := shard.OpenWShard(p); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkReadLz4(b *testing.B) {
	p := writeTempEpisode(b, shard.CompressLZ4)
	b.SetBytes(rawBytes)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := shard.OpenWShard(p); err != nil {
			b.Fatal(err)
		}
	}
}

// ── benchmark: open + scan index only ─────────────────────────────────────────

func BenchmarkOpenAndIndex(b *testing.B) {
	p := writeTempEpisode(b, shard.CompressNone)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		r, err := shard.OpenShard(p)
		if err != nil {
			b.Fatal(err)
		}
		_ = r.Header()
		r.Close()
	}
}

// ── benchmarks: partial-block read (typed OpenWShardWithOptions & low-level) ──

func writeLargeEpisode(tb testing.TB, comp shard.CompressType) string {
	tb.Helper()
	dir := tb.TempDir()
	p := filepath.Join(dir, "large.wshard")
	ep := makeLargeEpisode()
	if err := shard.CreateWShardWithOptions(p, ep, shard.CreateWShardOptions{Compression: comp}); err != nil {
		tb.Fatalf("CreateWShardWithOptions(large): %v", err)
	}
	return p
}

// BenchmarkPartialReadCtrlTyped measures typed selective loading via
// OpenWShardWithOptions(Lanes=["action"], Channels=["ctrl"]) on a ~50 MB sealed file.
func BenchmarkPartialReadCtrlTyped(b *testing.B) {
	p := writeLargeEpisode(b, shard.CompressZstd)
	opts := shard.OpenWShardOptions{
		Lanes:    []string{"action"},
		Channels: []string{"ctrl"},
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		ep, err := shard.OpenWShardWithOptions(p, opts)
		if err != nil {
			b.Fatal(err)
		}
		if len(ep.Actions["ctrl"].Data) == 0 {
			b.Fatal("empty ctrl")
		}
	}
}

// BenchmarkPartialReadCtrl measures low-level ShardReader + ReadEntryByName("action/ctrl").
func BenchmarkPartialReadCtrl(b *testing.B) {
	p := writeLargeEpisode(b, shard.CompressZstd)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		r, err := shard.OpenShard(p)
		if err != nil {
			b.Fatal(err)
		}
		buf, err := r.ReadEntryByName("action/ctrl")
		if err != nil {
			r.Close()
			b.Fatal(err)
		}
		if len(buf) == 0 {
			r.Close()
			b.Fatal("empty ctrl")
		}
		r.Close()
	}
}

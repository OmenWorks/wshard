package shard

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func writeSampleEpisode(t *testing.T, dir, epID string, lengthT int, seed float32) (string, string) {
	t.Helper()
	// Make one large incompressible channel ("rgb", ~100 KiB on disk) and one tiny
	// channel ("state") to prove selective OpenEpisode over WPack skips the large block.
	rgb := make([]byte, lengthT*64*64*3)
	x := uint64(0x9E3779B97F4A7C15) ^ uint64(seed*1000+1)
	for i := range rgb {
		x ^= x << 13
		x ^= x >> 7
		x ^= x << 17
		rgb[i] = byte(x)
	}
	ep := &WShardEpisode{
		ID:       epID,
		EnvID:    "pusht",
		LengthT:  lengthT,
		Timebase: WShardTimebase{Type: "ticks", TickHz: 30},
		Observations: map[string]*WShardChannel{
			"rgb":   {Name: "rgb", DType: "u8", Shape: []int{64, 64, 3}, Data: rgb, Modality: string(ModalityRGB)},
			"state": {Name: "state", DType: "f32", Shape: []int{4}, Data: makeFloat32Data(lengthT, 4, seed)},
		},
		Actions: map[string]*WShardChannel{
			"ctrl": {Name: "ctrl", DType: "f32", Shape: []int{2}, Data: makeFloat32Data(lengthT, 2, -seed)},
		},
		Rewards:      make([]float32, lengthT),
		Terminations: make([]bool, lengthT),
	}
	ep.Terminations[lengthT-1] = true
	path := filepath.Join(dir, epID+".wshard")
	if err := CreateWShardWithOptions(path, ep, CreateWShardOptions{Compression: CompressZstd}); err != nil {
		t.Fatalf("CreateWShard(%s): %v", epID, err)
	}
	id, err := VerifyIdentity(path)
	if err != nil {
		t.Fatalf("VerifyIdentity(%s): %v", epID, err)
	}
	return path, id
}

func TestWPackRoundtripRangeCountsOpenShardAndUnpack(t *testing.T) {
	for _, comp := range []struct {
		name string
		ct   CompressType
	}{
		{"uncompressed_index", CompressNone},
		{"zstd_index", CompressZstd},
	} {
		t.Run(comp.name, func(t *testing.T) {
			dir := t.TempDir()
			inDir := filepath.Join(dir, "in")
			if err := os.MkdirAll(inDir, 0o755); err != nil {
				t.Fatal(err)
			}

			// Deliberately pass inputs out of alphabetical order to verify sorting!
			p2, id2 := writeSampleEpisode(t, inDir, "ep_002", 12, 2.0)
			p0, id0 := writeSampleEpisode(t, inDir, "ep_000", 8, 0.5)
			p1, id1 := writeSampleEpisode(t, inDir, "ep_001", 10, 1.0)
			origPaths := map[string]string{"ep_000": p0, "ep_001": p1, "ep_002": p2}
			origIDs := map[string]string{"ep_000": id0, "ep_001": id1, "ep_002": id2}

			packPath := filepath.Join(dir, "bundle.wpack")
			if err := PackWShards(packPath, []string{p2, p0, p1}, PackOptions{
				IndexCompression: comp.ct,
			}); err != nil {
				t.Fatalf("PackWShards: %v", err)
			}

			// 1. Generic OpenShard compatibility check on .wpack!
			sr, err := OpenShard(packPath)
			if err != nil {
				t.Fatalf("generic OpenShard(.wpack) failed: %v", err)
			}
			if sr.Header().Role != ShardRoleWPack {
				t.Fatalf("Role = %s, want WPack", sr.Header().Role)
			}
			if sr.Header().Alignment != Align64 {
				t.Fatalf("Alignment = %d, want 64", sr.Header().Alignment)
			}
			if sr.EntryCount() != 4 {
				t.Fatalf("EntryCount = %d, want 4", sr.EntryCount())
			}
			if sr.EntryName(0) != PackIndexBlock {
				t.Fatalf("Entry[0] = %q, want %q", sr.EntryName(0), PackIndexBlock)
			}
			wantNames := []string{PackIndexBlock, "ep/ep_000", "ep/ep_001", "ep/ep_002"}
			if !reflect.DeepEqual(sr.EntryNames(), wantNames) {
				t.Fatalf("EntryNames = %v, want %v", sr.EntryNames(), wantNames)
			}
			for i := 0; i < sr.EntryCount(); i++ {
				info := sr.GetEntryInfo(i)
				if i > 0 {
					if info.IsCompressed() {
						t.Fatalf("entry %d (%s) MUST be uncompressed inside .wpack", i, sr.EntryName(i))
					}
					if info.DataOffset%64 != 0 {
						t.Fatalf("entry %d (%s) offset %d not 64B-aligned", i, sr.EntryName(i), info.DataOffset)
					}
					if info.ContentType() != ContentTypeBlob {
						t.Fatalf("entry %d content_type = 0x%04x, want ContentTypeBlob", i, info.ContentType())
					}
				}
				// Verify every outer entry's CRC32C passes via generic ReadEntry
				if _, err := sr.ReadEntry(i); err != nil {
					t.Fatalf("generic ReadEntry(%d) failed: %v", i, err)
				}
			}
			sr.Close()

			// 2. OpenWPackRange with counting RangeReader: assert startup <= 2 reads!
			f, err := os.Open(packPath)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			st, _ := f.Stat()
			cra := &countingReaderAt{ra: f, size: st.Size()}

			wp, err := OpenWPackRange(cra)
			if err != nil {
				t.Fatalf("OpenWPackRange: %v", err)
			}
			defer wp.Close()

			if gotReads := cra.readCalls.Load(); gotReads > 2 {
				t.Fatalf("OpenWPackRange startup issued %d ReadAt calls, want <= 2", gotReads)
			}
			if len(wp.PackIdentity()) != 64 {
				t.Fatalf("unexpected PackIdentity %q", wp.PackIdentity())
			}
			if !reflect.DeepEqual(wp.EpisodeIDs(), []string{"ep_000", "ep_001", "ep_002"}) {
				t.Fatalf("EpisodeIDs = %v", wp.EpisodeIDs())
			}
			for id, wantHex := range origIDs {
				e, ok := wp.GetEntry(id)
				if !ok {
					t.Fatalf("GetEntry(%q) not found", id)
				}
				if e.Identity != wantHex {
					t.Fatalf("entry %q identity = %s, want %s", id, e.Identity, wantHex)
				}
			}

			// 3. Selective OpenEpisode("ep_001", Channels: ["state"], Lanes: ["signal"]):
			// MUST issue minimal reads and read far fewer bytes than ep_001's total size!
			e1, _ := wp.GetEntry("ep_001")
			cra.readCalls.Store(0)
			cra.bytesRead.Store(0)

			ep1Sel, err := wp.OpenEpisode("ep_001", OpenWShardOptions{
				Channels: []string{"state"},
				Lanes:    []string{"signal"},
			})
			if err != nil {
				t.Fatalf("OpenEpisode(selective): %v", err)
			}
			if len(ep1Sel.Observations) != 1 || ep1Sel.Observations["state"] == nil {
				t.Fatalf("expected only state obs, got %d", len(ep1Sel.Observations))
			}
			if len(ep1Sel.Actions) != 0 || ep1Sel.Rewards != nil || ep1Sel.Terminations != nil {
				t.Fatalf("expected filtered-out lanes empty")
			}
			selReads := cra.readCalls.Load()
			selBytes := cra.bytesRead.Load()
			if selReads > 3 {
				t.Fatalf("selective OpenEpisode issued %d ReadAt calls, want <= 3", selReads)
			}
			if uint64(selBytes) >= e1.Size/2 {
				t.Fatalf("selective OpenEpisode read %d bytes (episode size %d) — failed to skip large rgb block", selBytes, e1.Size)
			}

			// 4. Full OpenEpisode matches original episode
			ep2Full, err := wp.OpenEpisode("ep_002", OpenWShardOptions{})
			if err != nil {
				t.Fatalf("OpenEpisode(full): %v", err)
			}
			origEp2, err := OpenWShard(p2)
			if err != nil {
				t.Fatal(err)
			}
			if ep2Full.ID != origEp2.ID || ep2Full.LengthT != origEp2.LengthT ||
				!bytes.Equal(ep2Full.Observations["rgb"].Data, origEp2.Observations["rgb"].Data) ||
				!bytes.Equal(ep2Full.Observations["state"].Data, origEp2.Observations["state"].Data) {
				t.Fatal("OpenEpisode full mismatch against original .wshard")
			}

			// 5. Verify() passes with 0 errors
			if errs := wp.Verify(); len(errs) != 0 {
				t.Fatalf("Verify() returned errors: %v", errs)
			}

			// 6. ReadRawWShard + Unpack bit-exactness
			raw0, err := wp.ReadRawWShard("ep_000")
			if err != nil {
				t.Fatalf("ReadRawWShard: %v", err)
			}
			disk0, err := os.ReadFile(p0)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(raw0, disk0) {
				t.Fatal("ReadRawWShard(ep_000) not bit-exact")
			}

			unpackDir := filepath.Join(dir, "unpacked")
			if err := wp.Unpack(unpackDir, nil, true); err != nil {
				t.Fatalf("Unpack: %v", err)
			}
			for epID, origPath := range origPaths {
				wantBytes, err := os.ReadFile(origPath)
				if err != nil {
					t.Fatal(err)
				}
				gotBytes, err := os.ReadFile(filepath.Join(unpackDir, epID+".wshard"))
				if err != nil {
					t.Fatalf("read unpacked %s: %v", epID, err)
				}
				if !bytes.Equal(gotBytes, wantBytes) {
					t.Fatalf("unpacked %s is not bit-exact", epID)
				}
			}

			// Also check OpenWPack(path) convenience wrapper
			wpFile, err := OpenWPack(packPath)
			if err != nil {
				t.Fatalf("OpenWPack: %v", err)
			}
			if wpFile.PackIdentity() != wp.PackIdentity() {
				t.Fatal("OpenWPack identity != OpenWPackRange identity")
			}
			if err := wpFile.Close(); err != nil {
				t.Fatalf("Close: %v", err)
			}
		})
	}
}

func TestWPackRejectionsDuplicateTamperAndPathTraversal(t *testing.T) {
	dir := t.TempDir()
	inDir := filepath.Join(dir, "in")
	_ = os.MkdirAll(inDir, 0o755)

	p0, _ := writeSampleEpisode(t, inDir, "ep_dup", 6, 1.0)
	p0Copy := filepath.Join(inDir, "ep_dup_copy.wshard")
	b0, _ := os.ReadFile(p0)
	_ = os.WriteFile(p0Copy, b0, 0o644)

	// 1. Duplicate episode_id rejected
	if err := PackWShards(filepath.Join(dir, "dup.wpack"), []string{p0, p0Copy}, PackOptions{}); err == nil {
		t.Fatal("expected PackWShards to reject duplicate episode_id")
	}

	// 2. Tampered input .wshard rejected by PackWShards (default Verify=true)
	tamperedIn := filepath.Join(inDir, "tampered.wshard")
	tb := append([]byte(nil), b0...)
	tb[len(tb)-12] ^= 0xFF
	_ = os.WriteFile(tamperedIn, tb, 0o644)
	if err := PackWShards(filepath.Join(dir, "bad.wpack"), []string{tamperedIn}, PackOptions{}); err == nil {
		t.Fatal("expected PackWShards to reject tampered input shard")
	}

	// 3. Build a valid pack, then tamper an embedded episode payload and check Verify() & Unpack(verify=true) catch it!
	p1, _ := writeSampleEpisode(t, inDir, "ep_ok", 6, 2.0)
	packPath := filepath.Join(dir, "valid.wpack")
	if err := PackWShards(packPath, []string{p0, p1}, PackOptions{IndexCompression: CompressZstd}); err != nil {
		t.Fatalf("PackWShards: %v", err)
	}

	wp, err := OpenWPack(packPath)
	if err != nil {
		t.Fatal(err)
	}
	e1, _ := wp.GetEntry("ep_ok")
	wp.Close()

	tamperedPackPath := filepath.Join(dir, "tampered.wpack")
	packBytes, _ := os.ReadFile(packPath)
	// Flip a byte inside embedded ep_ok's payload area
	packBytes[e1.Offset+e1.Size-8] ^= 0xFF
	_ = os.WriteFile(tamperedPackPath, packBytes, 0o644)

	wpBad, err := OpenWPack(tamperedPackPath)
	if err != nil {
		t.Fatalf("OpenWPack(tampered payload): %v", err)
	}
	defer wpBad.Close()
	if errs := wpBad.Verify(); len(errs) == 0 {
		t.Fatal("expected Verify() to detect tampered embedded episode")
	}
	if err := wpBad.Unpack(filepath.Join(dir, "bad_unpack"), nil, true); err == nil {
		t.Fatal("expected Unpack(verify=true) to reject tampered embedded episode")
	}

	// 4. Corrupted Entry 0 name_hash rejected by OpenWPack
	badHashPath := filepath.Join(dir, "bad_hash.wpack")
	bh := append([]byte(nil), packBytes...)
	binary.LittleEndian.PutUint64(bh[ShardHeaderSize:ShardHeaderSize+8], 0xdeadbeef)
	_ = os.WriteFile(badHashPath, bh, 0o644)
	if _, err := OpenWPack(badHashPath); err == nil {
		t.Fatal("expected OpenWPack to reject corrupted Entry 0 name_hash")
	}

	// 5. Path traversal episode_id rejected by Unpack!
	evilEp := identityEpisode()
	evilEp.ID = "../evil_escape"
	evilPath := filepath.Join(inDir, "evil.wshard")
	if err := CreateWShard(evilPath, evilEp); err != nil {
		t.Fatalf("CreateWShard(evil): %v", err)
	}
	evilPack := filepath.Join(dir, "evil.wpack")
	if err := PackWShards(evilPack, []string{evilPath}, PackOptions{}); err != nil {
		t.Fatalf("PackWShards(evil): %v", err)
	}
	wpEvil, err := OpenWPack(evilPack)
	if err != nil {
		t.Fatalf("OpenWPack(evil): %v", err)
	}
	defer wpEvil.Close()
	outSub := filepath.Join(dir, "safe_out")
	if err := wpEvil.Unpack(outSub, nil, false); err == nil {
		t.Fatal("expected Unpack to reject path-traversal episode_id '../evil_escape'")
	}
	if _, err := os.Stat(filepath.Join(dir, "evil_escape.wshard")); err == nil {
		t.Fatal("path traversal wrote file outside outputDir!")
	}
}

func TestWPackManyEpisodesZstdFixedPoint(t *testing.T) {
	// Pack 25 episodes with ZSTD index to exercise fixed-point convergence when
	// compressed meta/pack_index exceeds the initial 64B placeholder slack.
	dir := t.TempDir()
	inDir := filepath.Join(dir, "in")
	_ = os.MkdirAll(inDir, 0o755)

	paths := make([]string, 25)
	for i := range paths {
		ep := &WShardEpisode{
			ID:       fmt.Sprintf("dataset_ep_%04d", i),
			EnvID:    "aloha/bimanual",
			LengthT:  4,
			Timebase: WShardTimebase{Type: "ticks", TickHz: 50},
			Observations: map[string]*WShardChannel{
				"qpos": {Name: "qpos", DType: "f32", Shape: []int{7}, Data: makeFloat32Data(4, 7, float32(i))},
			},
		}
		p := filepath.Join(inDir, fmt.Sprintf("ep_%04d.wshard", i))
		if err := CreateWShard(p, ep); err != nil {
			t.Fatal(err)
		}
		paths[i] = p
	}

	packPath := filepath.Join(dir, "many.wpack")
	if err := PackWShards(packPath, paths, PackOptions{IndexCompression: CompressZstd}); err != nil {
		t.Fatalf("PackWShards(25): %v", err)
	}

	// Verify both generic OpenShard and WPackReader validate it cleanly.
	sr, err := OpenShard(packPath)
	if err != nil {
		t.Fatalf("OpenShard(many): %v", err)
	}
	if sr.EntryCount() != 26 {
		t.Fatalf("EntryCount = %d, want 26", sr.EntryCount())
	}
	sr.Close()

	wp, err := OpenWPack(packPath)
	if err != nil {
		t.Fatalf("OpenWPack(many): %v", err)
	}
	defer wp.Close()
	if errs := wp.Verify(); len(errs) != 0 {
		t.Fatalf("Verify(many) errors: %v", errs)
	}
	ep17, err := wp.OpenEpisode("dataset_ep_0017", OpenWShardOptions{})
	if err != nil {
		t.Fatalf("OpenEpisode(17): %v", err)
	}
	if ep17.ID != "dataset_ep_0017" || ep17.LengthT != 4 {
		t.Fatalf("unexpected ep17: %+v", ep17)
	}
}

package shard

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func float64Ptr(v float64) *float64 { return &v }
func boolPtr(v bool) *bool          { return &v }

func makeFloat32Data(n, dim int, base float32) []byte {
	buf := make([]byte, n*dim*4)
	for i := 0; i < n*dim; i++ {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(base+float32(i)*0.1))
	}
	return buf
}

func TestVersion01Vs02Rule(t *testing.T) {
	dir := t.TempDir()

	// 1. Pure v0.1 episode MUST emit version "0.1"
	v01Path := filepath.Join(dir, "v01.wshard")
	ep01 := identityEpisode()
	if err := CreateWShard(v01Path, ep01); err != nil {
		t.Fatalf("CreateWShard(v01): %v", err)
	}
	r01, err := OpenShard(v01Path)
	if err != nil {
		t.Fatal(err)
	}
	raw01, _ := r01.ReadEntryByName("meta/wshard")
	r01.Close()
	if string(raw01) != `{"endianness":"little","format":"W-SHARD","residual_edges":"pad","version":"0.1"}` {
		t.Fatalf("v0.1 meta/wshard = %s", raw01)
	}

	// 2. Adding an event track MUST bump version to "0.2"
	v02Path := filepath.Join(dir, "v02_ev.wshard")
	ep02 := identityEpisode()
	ep02.Events = map[string]*WShardEventTrack{
		"subtasks": {
			Name:     "subtasks",
			Segments: []WShardEventSegment{{StartNS: 0, EndNS: 1_000_000, Label: "reach"}},
		},
	}
	if err := CreateWShard(v02Path, ep02); err != nil {
		t.Fatalf("CreateWShard(v02): %v", err)
	}
	r02, err := OpenShard(v02Path)
	if err != nil {
		t.Fatal(err)
	}
	raw02, _ := r02.ReadEntryByName("meta/wshard")
	r02.Close()
	if string(raw02) != `{"endianness":"little","format":"W-SHARD","residual_edges":"pad","version":"0.2"}` {
		t.Fatalf("v0.2 meta/wshard = %s", raw02)
	}
}

func TestMultiRateAsyncTimelinesRoundtripAndValidation(t *testing.T) {
	dir := t.TempDir()

	// Pure multi-rate episode: LengthT == 0 (no time/ticks!), IMU @ 200Hz (10 samples), ctrl @ 50Hz (3 samples)
	imuTS := make([]int64, 10)
	for i := range imuTS {
		imuTS[i] = int64(i) * 5_000_000
	}
	ctrlTS := []int64{0, 20_000_000, 40_000_000}

	ep := &WShardEpisode{
		ID:      "async-ep-01",
		EnvID:   "ros2/mobile",
		LengthT: 0,
		Timebase: WShardTimebase{
			Type:       "timestamps_ns",
			EpochNSStr: "1735689600000000000",
		},
		Observations: map[string]*WShardChannel{
			"imu": {
				Name:           "imu",
				DType:          "f32",
				Shape:          []int{6},
				Data:           makeFloat32Data(10, 6, 1.0),
				SamplingRateHz: float64Ptr(200.0),
				TimestampsNS:   imuTS,
			},
		},
		Actions: map[string]*WShardChannel{
			"ctrl": {
				Name:           "ctrl",
				DType:          "f32",
				Shape:          []int{2},
				Data:           makeFloat32Data(3, 2, -1.0),
				SamplingRateHz: float64Ptr(50.0),
				TimestampsNS:   ctrlTS,
			},
		},
	}

	path := filepath.Join(dir, "async.wshard")
	if err := CreateWShard(path, ep); err != nil {
		t.Fatalf("CreateWShard(async): %v", err)
	}

	id1, err := VerifyIdentity(path)
	if err != nil {
		t.Fatalf("VerifyIdentity(async): %v", err)
	}

	// Verify time/ticks is omitted when LengthT == 0, while per-channel time/* blocks exist
	sr, err := OpenShard(path)
	if err != nil {
		t.Fatal(err)
	}
	if sr.Lookup("time/ticks") >= 0 {
		t.Fatal("expected time/ticks to be omitted for pure multi-rate LengthT==0 episode")
	}
	if sr.Lookup("time/signal/imu") < 0 || sr.Lookup("time/action/ctrl") < 0 {
		t.Fatalf("missing per-channel time blocks: %v", sr.EntryNames())
	}
	sr.Close()

	loaded, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard(async): %v", err)
	}
	if loaded.LengthT != 0 {
		t.Fatalf("LengthT = %d, want 0", loaded.LengthT)
	}
	if loaded.Timebase.EpochNSStr != "1735689600000000000" {
		t.Fatalf("EpochNSStr = %q, want 1735689600000000000", loaded.Timebase.EpochNSStr)
	}
	if !reflect.DeepEqual(loaded.Observations["imu"].TimestampsNS, imuTS) {
		t.Fatalf("imu timestamps mismatch: got %v, want %v", loaded.Observations["imu"].TimestampsNS, imuTS)
	}
	if loaded.Observations["imu"].Length != 10 || loaded.Observations["imu"].TimeBlock != "time/signal/imu" {
		t.Fatalf("imu length/timeblock = %d/%q", loaded.Observations["imu"].Length, loaded.Observations["imu"].TimeBlock)
	}
	if !reflect.DeepEqual(loaded.Actions["ctrl"].TimestampsNS, ctrlTS) {
		t.Fatalf("ctrl timestamps mismatch: got %v, want %v", loaded.Actions["ctrl"].TimestampsNS, ctrlTS)
	}

	// Resave identity invariance
	resaved := filepath.Join(dir, "async_resaved.wshard")
	if err := CreateWShard(resaved, loaded); err != nil {
		t.Fatalf("resave async: %v", err)
	}
	id2, err := VerifyIdentity(resaved)
	if err != nil || id1 != id2 {
		t.Fatalf("resaved async identity = (%s, %v), want (%s, nil)", id2, err, id1)
	}

	// Negative validations:
	// (a) Non-monotonic per-channel timestamps rejected
	badMono := &WShardEpisode{
		ID:      "bad-mono",
		LengthT: 0,
		Observations: map[string]*WShardChannel{
			"imu": {Name: "imu", DType: "f32", Shape: []int{1}, Data: makeFloat32Data(2, 1, 0), TimestampsNS: []int64{100, 50}},
		},
	}
	if err := CreateWShard(filepath.Join(dir, "bad_mono.wshard"), badMono); err == nil {
		t.Fatal("expected error for non-monotonic per-channel timestamps")
	}

	// (b) Length mismatch on async channel rejected
	badLen := &WShardEpisode{
		ID:      "bad-len",
		LengthT: 0,
		Observations: map[string]*WShardChannel{
			"imu": {Name: "imu", DType: "f32", Shape: []int{1}, Data: makeFloat32Data(3, 1, 0), TimestampsNS: []int64{0, 10}},
		},
	}
	if err := CreateWShard(filepath.Join(dir, "bad_len.wshard"), badLen); err == nil {
		t.Fatal("expected error for async timestamps length mismatch")
	}

	// (c) Uniform channel mismatch without TimestampsNS rejected
	badUnif := &WShardEpisode{
		ID:      "bad-unif",
		LengthT: 5,
		Observations: map[string]*WShardChannel{
			"imu": {Name: "imu", DType: "f32", Shape: []int{1}, Data: makeFloat32Data(10, 1, 0)},
		},
	}
	if err := CreateWShard(filepath.Join(dir, "bad_unif.wshard"), badUnif); err == nil {
		t.Fatal("expected error for uniform channel data length != LengthT")
	}

	// (d) Video channel with mismatched per-channel TimestampsNS vs PTSNS rejected
	stream, vidx := buildSyntheticVideo(4, 2)
	badVidTS := &WShardEpisode{
		ID:      "bad-vid-ts",
		LengthT: 0,
		Observations: map[string]*WShardChannel{
			"cam": {
				Name:  "cam",
				DType: "u8",
				Shape: []int{64, 64, 3},
				Data:  stream,
				Video: &WShardVideoMeta{Codec: "h264", PixFmt: "yuv420p", Width: 64, Height: 64, GopSize: 2, FPS: 30},
				VideoIndex: vidx,
				TimestampsNS: []int64{0, 1, 2, 3}, // does not match PTSNS!
			},
		},
	}
	if err := CreateWShard(filepath.Join(dir, "bad_vid_ts.wshard"), badVidTS); err == nil {
		t.Fatal("expected error when video TimestampsNS != VideoIndex.Entries[i].PTSNS")
	}
}

func TestEventSegmentsSortingCanonAndActiveEvents(t *testing.T) {
	dir := t.TempDir()

	// Two episodes with identical segments inserted in different order MUST produce identical identity!
	segsOrderA := []WShardEventSegment{
		{StartNS: 2_500_000_000, EndNS: 6_000_000_000, Label: "grasp", Meta: nil}, // nil -> {}
		{StartNS: 0, EndNS: 2_500_000_000, Label: "reach", Meta: map[string]any{"arm": "right", "confidence": 0.95}},
		{StartNS: 2_500_000_000, EndNS: 2_500_000_000, Label: "contact_point"}, // point event!
	}
	segsOrderB := []WShardEventSegment{segsOrderA[2], segsOrderA[0], segsOrderA[1]}

	mkEp := func(segs []WShardEventSegment) *WShardEpisode {
		ep := identityEpisode()
		ep.Timebase.EpochNSStr = "1735689600000000000"
		ep.Events = map[string]*WShardEventTrack{
			"subtasks": {Name: "subtasks", Segments: segs},
		}
		return ep
	}

	pathA := filepath.Join(dir, "ev_a.wshard")
	pathB := filepath.Join(dir, "ev_b.wshard")
	if err := CreateWShard(pathA, mkEp(segsOrderA)); err != nil {
		t.Fatalf("CreateWShard(A): %v", err)
	}
	if err := CreateWShard(pathB, mkEp(segsOrderB)); err != nil {
		t.Fatalf("CreateWShard(B): %v", err)
	}

	idA, err := VerifyIdentity(pathA)
	if err != nil {
		t.Fatalf("VerifyIdentity(A): %v", err)
	}
	idB, err := VerifyIdentity(pathB)
	if err != nil {
		t.Fatalf("VerifyIdentity(B): %v", err)
	}
	if idA != idB {
		t.Fatalf("segment insertion order altered identity: %s != %s", idA, idB)
	}

	// Verify exact canonical JSON of event/subtasks
	sr, err := OpenShard(pathA)
	if err != nil {
		t.Fatal(err)
	}
	evRaw, err := sr.ReadEntryByName("event/subtasks")
	sr.Close()
	if err != nil {
		t.Fatal(err)
	}
	wantJSON := `{"schema":"wshard.event.v1","segments":[` +
		`{"end_ns":2500000000,"label":"reach","meta":{"arm":"right","confidence":0.95},"start_ns":0},` +
		`{"end_ns":2500000000,"label":"contact_point","meta":{},"start_ns":2500000000},` +
		`{"end_ns":6000000000,"label":"grasp","meta":{},"start_ns":2500000000}]}`
	if string(evRaw) != wantJSON {
		t.Fatalf("event/subtasks canonical JSON:\n got %s\nwant %s", evRaw, wantJSON)
	}

	loaded, err := OpenWShard(pathA)
	if err != nil {
		t.Fatalf("OpenWShard(A): %v", err)
	}

	// Query ActiveEvents with relative timestamps
	relQuery := []int64{1_000_000_000, 2_500_000_000, 5_999_999_999, 6_000_000_000}
	activeRel, err := loaded.ActiveEvents("subtasks", relQuery)
	if err != nil {
		t.Fatalf("ActiveEvents(rel): %v", err)
	}
	if len(activeRel[0]) != 1 || activeRel[0][0].Label != "reach" {
		t.Fatalf("t=1s: got %+v, want [reach]", activeRel[0])
	}
	// At t=2.5s: reach ended (half-open), contact_point & grasp are active!
	if len(activeRel[1]) != 2 || activeRel[1][0].Label != "contact_point" || activeRel[1][1].Label != "grasp" {
		t.Fatalf("t=2.5s: got %+v, want [contact_point, grasp]", activeRel[1])
	}
	if len(activeRel[2]) != 1 || activeRel[2][0].Label != "grasp" {
		t.Fatalf("t=5.999s: got %+v, want [grasp]", activeRel[2])
	}
	if len(activeRel[3]) != 0 {
		t.Fatalf("t=6.0s: got %+v, want []", activeRel[3])
	}

	// Query ActiveEvents with absolute Unix ns timestamps — MUST auto-subtract EpochNSStr!
	const epoch int64 = 1735689600_000_000_000
	absQuery := []int64{epoch + 1_000_000_000, epoch + 2_500_000_000, epoch + 6_000_000_000}
	activeAbs, err := loaded.ActiveEvents("subtasks", absQuery)
	if err != nil {
		t.Fatalf("ActiveEvents(abs): %v", err)
	}
	if len(activeAbs[0]) != 1 || activeAbs[0][0].Label != "reach" ||
		len(activeAbs[1]) != 2 || len(activeAbs[2]) != 0 {
		t.Fatalf("ActiveEvents(abs) mismatch: %+v", activeAbs)
	}

	// Negative validations: path traversal, start > end, safe-int overflow
	for _, tc := range []struct {
		name  string
		track string
		segs  []WShardEventSegment
	}{
		{"empty_name", "", nil},
		{"leading_slash", "/bad", nil},
		{"dotdot", "../escape", nil},
		{"nested_dotdot", "a/../b", nil},
		{"start_gt_end", "bad_order", []WShardEventSegment{{StartNS: 100, EndNS: 50, Label: "x"}}},
		{"past_safe_int", "overflow", []WShardEventSegment{{StartNS: 0, EndNS: maxSafeInt + 1, Label: "x"}}},
	} {
		epBad := identityEpisode()
		epBad.Events = map[string]*WShardEventTrack{
			tc.track: {Name: tc.track, Segments: tc.segs},
		}
		if err := CreateWShard(filepath.Join(dir, "bad_"+tc.name+".wshard"), epBad); err == nil {
			t.Errorf("%s: expected error, got nil", tc.name)
		}
	}
}

func TestDerivedOverlaysVerifyMergeConflictAndSelectiveLanes(t *testing.T) {
	dir := t.TempDir()
	srcPath := filepath.Join(dir, "source.wshard")
	ovPath := filepath.Join(dir, "overlay_wm.wshard")

	src := identityEpisode() // LengthT = 20, obs=state, act=ctrl, rewards, dones
	src.Provenance = probeProvenance()
	if err := CreateWShard(srcPath, src); err != nil {
		t.Fatalf("CreateWShard(source): %v", err)
	}
	srcID, err := VerifyIdentity(srcPath)
	if err != nil {
		t.Fatalf("VerifyIdentity(source): %v", err)
	}

	// Build derived world-model overlay: omens + uncerts + residuals + events, NO observations/reward/done/ticks!
	omenData := makeFloat32Data(src.LengthT, 4, 3.0)
	uncertData := makeFloat32Data(src.LengthT, 4, 0.05)
	resData := []byte{0xAA, 0x55, 0xCC, 0x33}
	ovEp := &WShardEpisode{
		ID:      src.ID,
		EnvID:   src.EnvID,
		LengthT: src.LengthT,
		Timebase: src.Timebase,
		Omens: map[string]map[string]*WShardChannel{
			"state": {
				"dyn_v1": {Name: OmenBlockName("state", "dyn_v1"), DType: "f32", Shape: []int{4}, Data: omenData},
			},
		},
		Uncerts: map[string]*WShardChannel{
			UncertBlockName("state", "dyn_v1", "variance"): {
				Name:  UncertBlockName("state", "dyn_v1", "variance"),
				DType: "f32",
				Shape: []int{4},
				Data:  uncertData,
			},
		},
		Residuals: map[string]*WShardResidual{
			"state": {ChannelID: "state", Type: "sign2nddiff", Data: resData},
		},
		Events: map[string]*WShardEventTrack{
			"qa_flags": {
				Name:     "qa_flags",
				Segments: []WShardEventSegment{{StartNS: 0, EndNS: 100_000_000, Label: "clean"}},
			},
		},
		Overlay: &WShardOverlayMeta{
			Schema:          OverlaySchemaV1,
			ParentIdentity:  srcID,
			ParentEpisodeID: src.ID,
			OverlayKind:     "world_model",
			AllowOverride:   false,
		},
	}

	if err := CreateOverlayWShard(ovPath, ovEp); err != nil {
		t.Fatalf("CreateOverlayWShard: %v", err)
	}
	ovID, err := VerifyIdentity(ovPath)
	if err != nil {
		t.Fatalf("VerifyIdentity(overlay): %v", err)
	}

	// Verify overlay omits reward/done/truncation/time/ticks and commits meta/overlay before meta/identity
	ovShard, err := OpenShard(ovPath)
	if err != nil {
		t.Fatal(err)
	}
	for _, absent := range []string{"reward", "done", "truncation", "time/ticks"} {
		if ovShard.Lookup(absent) >= 0 {
			t.Fatalf("overlay should omit %q", absent)
		}
	}
	ovMetaRaw, err := ovShard.ReadEntryByName(OverlayBlock)
	if err != nil {
		t.Fatalf("missing meta/overlay: %v", err)
	}
	var ovCheck map[string]any
	if err := json.Unmarshal(ovMetaRaw, &ovCheck); err != nil {
		t.Fatal(err)
	}
	if ovCheck["parent_identity"] != srcID || ovCheck["schema"] != OverlaySchemaV1 {
		t.Fatalf("unexpected meta/overlay: %s", ovMetaRaw)
	}
	ovShard.Close()

	// 1. Happy path: open base + overlay with default VerifyLinks (nil -> true)
	merged, err := OpenWShardWithOptions(srcPath, OpenWShardOptions{
		Overlays: []string{ovPath},
	})
	if err != nil {
		t.Fatalf("OpenWShardWithOptions(merge): %v", err)
	}
	if merged.Overlay != nil {
		t.Fatalf("expected merged.Overlay == nil, got %+v", merged.Overlay)
	}
	if !reflect.DeepEqual(merged.OverlayIdentities, []string{ovID}) {
		t.Fatalf("OverlayIdentities = %v, want [%s]", merged.OverlayIdentities, ovID)
	}
	if merged.Provenance == nil || merged.Provenance.RunID != src.Provenance.RunID {
		t.Fatalf("base provenance not preserved: %+v", merged.Provenance)
	}
	if merged.Observations["state"] == nil || merged.Actions["ctrl"] == nil {
		t.Fatal("missing base observations/actions")
	}
	if merged.Omens["state"]["dyn_v1"] == nil || !bytes.Equal(merged.Omens["state"]["dyn_v1"].Data, omenData) {
		t.Fatal("missing merged omen")
	}
	if merged.Uncerts[UncertBlockName("state", "dyn_v1", "variance")] == nil {
		t.Fatal("missing merged uncert")
	}
	if merged.Residuals["state"] == nil || !bytes.Equal(merged.Residuals["state"].Data, resData) {
		t.Fatal("missing merged residual")
	}
	if merged.Events["qa_flags"] == nil || len(merged.Events["qa_flags"].Segments) != 1 {
		t.Fatal("missing merged event track")
	}

	// 2. Selective read: lanes=["residual"] on base + overlay
	resOnly, err := OpenWShardWithOptions(srcPath, OpenWShardOptions{
		Lanes:    []string{"residual"},
		Overlays: []string{ovPath},
	})
	if err != nil {
		t.Fatalf("OpenWShardWithOptions(residual only): %v", err)
	}
	if len(resOnly.Observations) != 0 || len(resOnly.Actions) != 0 || len(resOnly.Omens) != 0 || len(resOnly.Uncerts) != 0 || len(resOnly.Events) != 0 {
		t.Fatalf("expected only residual lane loaded, got obs=%d act=%d omens=%d uncerts=%d events=%d",
			len(resOnly.Observations), len(resOnly.Actions), len(resOnly.Omens), len(resOnly.Uncerts), len(resOnly.Events))
	}
	if resOnly.Residuals["state"] == nil || !bytes.Equal(resOnly.Residuals["state"].Data, resData) {
		t.Fatal("expected residual/state/sign2nddiff to be loaded")
	}

	// 3. Unknown lane fails closed
	if _, err := OpenWShardWithOptions(srcPath, OpenWShardOptions{Lanes: []string{"bogus"}}); err == nil {
		t.Fatal("expected error for unknown lane")
	}

	// 4. Parent identity mismatch -> ErrOverlayLink (fail-closed)
	wrongParentPath := filepath.Join(dir, "wrong_parent.wshard")
	wrongOv := *ovEp
	wrongOv.Overlay = &WShardOverlayMeta{
		Schema:          OverlaySchemaV1,
		ParentIdentity:  "0000000000000000000000000000000000000000000000000000000000000000",
		ParentEpisodeID: src.ID,
		OverlayKind:     "world_model",
	}
	if err := CreateOverlayWShard(wrongParentPath, &wrongOv); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenWShardWithOptions(srcPath, OpenWShardOptions{Overlays: []string{wrongParentPath}}); !errors.Is(err, ErrOverlayLink) {
		t.Fatalf("expected ErrOverlayLink on parent mismatch, got %v", err)
	}

	// 5. Tampered overlay -> ErrOverlayLink
	tamperedOvPath := filepath.Join(dir, "tampered_ov.wshard")
	ovBytes, err := os.ReadFile(ovPath)
	if err != nil {
		t.Fatal(err)
	}
	// Flip a byte near the end (in payload/identity)
	ovBytes[len(ovBytes)-10] ^= 0xFF
	if err := os.WriteFile(tamperedOvPath, ovBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenWShardWithOptions(srcPath, OpenWShardOptions{Overlays: []string{tamperedOvPath}}); !errors.Is(err, ErrOverlayLink) {
		t.Fatalf("expected ErrOverlayLink on tampered overlay, got %v", err)
	}

	// 6. Tampered source -> ErrOverlayLink
	tamperedSrcPath := filepath.Join(dir, "tampered_src.wshard")
	srcBytes, err := os.ReadFile(srcPath)
	if err != nil {
		t.Fatal(err)
	}
	srcBytes[len(srcBytes)-10] ^= 0xFF
	if err := os.WriteFile(tamperedSrcPath, srcBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenWShardWithOptions(tamperedSrcPath, OpenWShardOptions{Overlays: []string{ovPath}}); !errors.Is(err, ErrOverlayLink) {
		t.Fatalf("expected ErrOverlayLink on tampered source, got %v", err)
	}

	// 7. Non-overlay file passed as overlay -> ErrOverlayLink (even with VerifyLinks=false!)
	if _, err := OpenWShardWithOptions(srcPath, OpenWShardOptions{
		Overlays:    []string{srcPath},
		VerifyLinks: boolPtr(false),
	}); !errors.Is(err, ErrOverlayLink) {
		t.Fatalf("expected ErrOverlayLink when overlay lacks meta/overlay, got %v", err)
	}

	// 8. Channel collision -> ErrOverlayConflict when AllowOverride=false (even if overlay meta sets allow_override=true!)
	conflictPath := filepath.Join(dir, "conflict_ov.wshard")
	overrideData := makeFloat32Data(src.LengthT, 4, 99.0)
	conflictEp := &WShardEpisode{
		ID:       src.ID,
		EnvID:    src.EnvID,
		LengthT:  src.LengthT,
		Timebase: src.Timebase,
		Observations: map[string]*WShardChannel{
			"state": {Name: "state", DType: "f32", Shape: []int{4}, Data: overrideData},
		},
		Overlay: &WShardOverlayMeta{
			Schema:          OverlaySchemaV1,
			ParentIdentity:  srcID,
			ParentEpisodeID: src.ID,
			OverlayKind:     "repaired_state",
			AllowOverride:   true, // advisory only — reader default false MUST win!
		},
	}
	if err := CreateOverlayWShard(conflictPath, conflictEp); err != nil {
		t.Fatalf("CreateOverlayWShard(conflict): %v", err)
	}
	if _, err := OpenWShardWithOptions(srcPath, OpenWShardOptions{
		Overlays: []string{conflictPath},
	}); !errors.Is(err, ErrOverlayConflict) {
		t.Fatalf("expected ErrOverlayConflict with AllowOverride=false, got %v", err)
	}

	// 9. Same conflict succeeds when caller passes AllowOverride=true
	overridden, err := OpenWShardWithOptions(srcPath, OpenWShardOptions{
		Overlays:      []string{conflictPath},
		AllowOverride: true,
	})
	if err != nil {
		t.Fatalf("OpenWShardWithOptions(AllowOverride=true): %v", err)
	}
	if !bytes.Equal(overridden.Observations["state"].Data, overrideData) {
		t.Fatal("expected overridden state data")
	}

	// 10. Uniform length mismatch -> ErrOverlayLink
	badLenOvPath := filepath.Join(dir, "badlen_ov.wshard")
	badLenOv := &WShardEpisode{
		ID:       src.ID,
		EnvID:    src.EnvID,
		LengthT:  src.LengthT + 5,
		Timebase: src.Timebase,
		Residuals: map[string]*WShardResidual{
			"state": {ChannelID: "state", Type: "sign2nddiff", Data: resData},
		},
		Overlay: &WShardOverlayMeta{
			Schema:          OverlaySchemaV1,
			ParentIdentity:  srcID,
			ParentEpisodeID: src.ID,
			OverlayKind:     "bad_len",
		},
	}
	if err := CreateOverlayWShard(badLenOvPath, badLenOv); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenWShardWithOptions(srcPath, OpenWShardOptions{Overlays: []string{badLenOvPath}}); !errors.Is(err, ErrOverlayLink) {
		t.Fatalf("expected ErrOverlayLink on uniform length mismatch, got %v", err)
	}
}

func TestUniformOverlayLengthZeroParityAndMismatchRejection(t *testing.T) {
	dir := t.TempDir()
	srcPath := filepath.Join(dir, "src.wshard")
	src := identityEpisode()
	if err := CreateWShard(srcPath, src); err != nil {
		t.Fatalf("CreateWShard(src): %v", err)
	}
	srcID, err := VerifyIdentity(srcPath)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Uniform overlay with ep.LengthT == 0 emits "length": 5 in meta/channels and roundtrips cleanly.
	ovZeroPath := filepath.Join(dir, "ov_len0.wshard")
	omenData := makeFloat32Data(5, 4, 1.5)
	ovZero := &WShardEpisode{
		ID:       src.ID,
		EnvID:    src.EnvID,
		LengthT:  0,
		Timebase: WShardTimebase{Type: "ticks", TickHz: 30},
		Omens: map[string]map[string]*WShardChannel{
			"state": {
				"m1": {Name: OmenBlockName("state", "m1"), DType: "f32", Shape: []int{4}, Data: omenData},
			},
		},
		Overlay: &WShardOverlayMeta{
			Schema:          OverlaySchemaV1,
			ParentIdentity:  srcID,
			ParentEpisodeID: src.ID,
			OverlayKind:     "world_model",
		},
	}
	if err := CreateOverlayWShard(ovZeroPath, ovZero); err != nil {
		t.Fatalf("CreateOverlayWShard(LengthT=0): %v", err)
	}
	id1, err := VerifyIdentity(ovZeroPath)
	if err != nil {
		t.Fatalf("VerifyIdentity(ov_len0): %v", err)
	}

	sr, err := OpenShard(ovZeroPath)
	if err != nil {
		t.Fatal(err)
	}
	chanRaw, err := sr.ReadEntryByName("meta/channels")
	sr.Close()
	if err != nil {
		t.Fatal(err)
	}
	wantChan := `{"channels":[{"dtype":"f32","id":"omen/state/m1","length":5,"shape":[4],"signal_block":"omen/state/m1"}]}`
	if string(chanRaw) != wantChan {
		t.Fatalf("meta/channels = %s, want %s", chanRaw, wantChan)
	}

	loaded, err := OpenWShard(ovZeroPath)
	if err != nil {
		t.Fatalf("OpenWShard(ov_len0): %v", err)
	}
	if loaded.Omens["state"]["m1"].Length != 5 {
		t.Fatalf("loaded omen length = %d, want 5", loaded.Omens["state"]["m1"].Length)
	}
	resavedPath := filepath.Join(dir, "ov_len0_resaved.wshard")
	if err := CreateOverlayWShard(resavedPath, loaded); err != nil {
		t.Fatalf("resave ov_len0: %v", err)
	}
	id2, err := VerifyIdentity(resavedPath)
	if err != nil || id2 != id1 {
		t.Fatalf("resave identity = (%s, %v), want (%s, nil)", id2, err, id1)
	}

	// 2. Uniform overlay with positive ep.LengthT == 10 MUST reject channel with 5 steps (no TimestampsNS).
	ovMismatch := *ovZero
	ovMismatch.LengthT = 10
	if err := CreateOverlayWShard(filepath.Join(dir, "ov_mismatch.wshard"), &ovMismatch); err == nil {
		t.Fatal("expected CreateOverlayWShard to reject uniform channel length 5 != LengthT 10")
	}
}

func TestCompressedVideoBlockRejectedEvenUnderSelectiveLanes(t *testing.T) {
	dir := t.TempDir()
	badVideoPath := filepath.Join(dir, "compressed_video.wshard")

	stream, vidx := buildSyntheticVideo(4, 2)
	idxBytes, err := EncodeVideoIndex(vidx)
	if err != nil {
		t.Fatal(err)
	}
	metaWShard, _ := MarshalCanonJSON(map[string]any{
		"endianness":     "little",
		"format":         "W-SHARD",
		"residual_edges": "pad",
		"version":        "0.2",
	})
	metaEp, _ := MarshalCanonJSON(map[string]any{
		"env_id":     "test",
		"episode_id": "bad_vid",
		"length_T":   4,
		"timebase":   map[string]any{"dt_ns": 33333333, "tick_hz": 30, "type": "ticks"},
	})
	metaCh, _ := MarshalCanonJSON(map[string]any{
		"channels": []any{
			map[string]any{
				"content_type": "video/h264",
				"dtype":        "u8",
				"id":           "cam",
				"index_block":  "index/cam",
				"length":       4,
				"modality":     "video",
				"shape":        []int{64, 64, 3},
				"signal_block": "signal/cam",
				"video": map[string]any{
					"codec": "h264", "fps": 30, "gop_size": 2, "height": 64, "pix_fmt": "yuv420p", "width": 64,
				},
			},
			map[string]any{
				"dtype": "f32", "id": "ctrl", "shape": []int{2}, "signal_block": "action/ctrl",
			},
		},
	})
	actBytes := makeFloat32Data(4, 2, 0.5)

	w, err := NewShardWriter(badVideoPath, ShardRoleWShard)
	if err != nil {
		t.Fatal(err)
	}
	w.SetCompression(CompressZstd)
	leaves := map[string]string{}
	writeBlk := func(name string, payload []byte, compress bool, ct uint16) {
		leaves[name] = leafHex(payload)
		if err := w.writeEntryFull(name, payload, compress, CompressZstd, ct); err != nil {
			t.Fatal(err)
		}
	}
	writeBlk("meta/wshard", metaWShard, false, ContentTypeJSON)
	writeBlk("meta/episode", metaEp, false, ContentTypeJSON)
	writeBlk("meta/channels", metaCh, false, ContentTypeJSON)
	// Force ZSTD compression on a ContentTypeVideo block by writing highly compressible bytes!
	compStream := bytes.Repeat([]byte{0x42}, len(stream))
	writeBlk("signal/cam", compStream, true, ContentTypeVideo)
	writeBlk("index/cam", idxBytes, false, ContentTypeBlob)
	writeBlk("action/ctrl", actBytes, true, ContentTypeUnknown)
	ident, err := identityBlockBytes(leaves)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.writeEntryFull(IdentityBlock, ident, false, CompressNone, ContentTypeJSON); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}

	// Confirm the crafted entry actually has EntryFlagCompressed set on disk.
	sr, err := OpenShard(badVideoPath)
	if err != nil {
		t.Fatal(err)
	}
	camIdx := sr.Lookup("signal/cam")
	if camIdx < 0 || !sr.GetEntryInfo(camIdx).IsCompressed() {
		sr.Close()
		t.Fatal("expected crafted signal/cam block to be compressed on disk")
	}
	sr.Close()

	// Both full OpenWShard AND selective OpenWShardWithOptions(Lanes=["action"]) MUST reject!
	if _, err := OpenWShard(badVideoPath); err == nil {
		t.Fatal("expected OpenWShard to reject compressed ContentTypeVideo block")
	}
	if _, err := OpenWShardWithOptions(badVideoPath, OpenWShardOptions{Lanes: []string{"action"}}); err == nil {
		t.Fatal("expected selective OpenWShardWithOptions(action) to reject compressed ContentTypeVideo block")
	}
}

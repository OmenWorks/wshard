package shard

import (
	"bytes"
	"encoding/json"
	"math"
	"path/filepath"
	"strings"
	"testing"
)

func TestMarshalCanonJSONPrimitivesAndFloats(t *testing.T) {
	var nilPtr *int
	cases := []struct {
		name string
		val  any
		want string
	}{
		{"nil", nil, "null"},
		{"typed_nil_ptr", nilPtr, "null"},
		{"true", true, "true"},
		{"false", false, "false"},
		{"zero_int", 0, "0"},
		{"neg_int", -42, "-42"},
		{"max_safe_int", maxSafeInt, "9007199254740991"},
		{"min_safe_int", -maxSafeInt, "-9007199254740991"},
		{"max_safe_uint64", uint64(maxSafeInt), "9007199254740991"},
		{"pos_zero_float", 0.0, "0"},
		{"neg_zero_float", math.Copysign(0.0, -1.0), "0"},
		{"whole_float_30", 30.0, "30"},
		{"whole_float_neg", -1.0, "-1"},
		{"frac_float", 30.5, "30.5"},
		{"float64_0_1", 0.1, "0.1"},
		{"float32_0_1", float32(0.1), "0.1"},
		{"float_1e_minus_4", 1e-4, "0.0001"},
		{"float_1e_minus_5", 1e-5, "1e-05"},
		{"float_1e_minus_6", 1e-6, "1e-06"},
		{"float_1e6_whole", 1e6, "1000000"},
		{"float_exp_frac", 1234567.5, "1.2345675e+06"},
		{"float_max_safe_int", 9007199254740991.0, "9007199254740991"},
		{"float_2_pow_53", 9007199254740992.0, "9.007199254740992e+15"},
		{"float_1e20", 1e20, "1e+20"},
		{"json_number_int", json.Number("12345"), "12345"},
		{"json_number_whole_float", json.Number("30.0"), "30"},
	}

	for _, tc := range cases {
		got, err := MarshalCanonJSON(tc.val)
		if err != nil {
			t.Fatalf("%s: unexpected error: %v", tc.name, err)
		}
		if string(got) != tc.want {
			t.Errorf("%s: got %s, want %s", tc.name, got, tc.want)
		}
	}

	bad := []struct {
		name string
		val  any
	}{
		{"past_max_safe_int", maxSafeInt + 1},
		{"past_min_safe_int", -maxSafeInt - 1},
		{"past_max_safe_uint64", uint64(maxSafeInt) + 1},
		{"max_int64", int64(math.MaxInt64)},
		{"min_int64", int64(math.MinInt64)},
		{"max_uint64", uint64(math.MaxUint64)},
		{"nan64", math.NaN()},
		{"pos_inf64", math.Inf(1)},
		{"neg_inf64", math.Inf(-1)},
		{"nan32", float32(math.NaN())},
		{"inf32", float32(math.Inf(1))},
		{"json_number_overflow", json.Number("9007199254740992")},
	}
	for _, tc := range bad {
		if got, err := MarshalCanonJSON(tc.val); err == nil {
			t.Errorf("%s: expected error, got %s", tc.name, got)
		}
	}
}

func TestMarshalCanonJSONStringsRFC8785(t *testing.T) {
	// Must NOT HTML-escape <, >, & or escape U+2028 / U+2029; must use short
	// escapes for " \ \b \f \n \r \t and \u00xx for remaining C0 controls.
	in := "a<b>&c\u2028\u2029\"\\\b\f\n\r\t\x00\x07\x1f"
	got, err := MarshalCanonJSON(in)
	if err != nil {
		t.Fatalf("MarshalCanonJSON: %v", err)
	}
	want := "\"a<b>&c\u2028\u2029\\\"\\\\\\b\\f\\n\\r\\t\\u0000\\u0007\\u001f\""
	if string(got) != want {
		t.Fatalf("string canon mismatch:\n got: %q\nwant: %q", string(got), want)
	}
	if bytes.Contains(got, []byte(`\u003c`)) || bytes.Contains(got, []byte(`\u2028`)) {
		t.Fatalf("unexpected encoding/json HTML or line-sep escape in %s", got)
	}
}

func TestMarshalCanonJSONSortingAndStructs(t *testing.T) {
	type sample struct {
		Zeta   string   `json:"zeta"`
		Alpha  int      `json:"alpha"`
		OmitMe string   `json:"omit_me,omitempty"`
		Shape  []int    `json:"shape"`
		Rate   *float64 `json:"rate,omitempty"`
		Skip   string   `json:"-"`
	}
	rate := 30.0
	val := sample{
		Zeta:  "x<y",
		Alpha: 7,
		Shape: []int{},
		Rate:  &rate,
		Skip:  "ignored",
	}
	got, err := MarshalCanonJSON(val)
	if err != nil {
		t.Fatalf("MarshalCanonJSON(struct): %v", err)
	}
	want := `{"alpha":7,"rate":30,"shape":[],"zeta":"x<y"}`
	if string(got) != want {
		t.Fatalf("struct canon:\n got %s\nwant %s", got, want)
	}

	// Map UTF-8 byte order check (valid UTF-8 keys, including BMP U+FF00 vs
	// non-BMP U+1F600 where UTF-8 byte order sorts U+FF00 before U+1F600,
	// unlike UTF-16 JCS).
	m := map[string]any{
		"\U0001f600": 2,
		"b":          1,
		"a":          2,
		"a<b":        "raw&tag",
		"\xc3\xa9":   "utf8",
		"\uff00":     1,
	}
	gotMap, err := MarshalCanonJSON(m)
	if err != nil {
		t.Fatalf("MarshalCanonJSON(map): %v", err)
	}
	wantMap := "{\"a\":2,\"a<b\":\"raw&tag\",\"b\":1,\"\xc3\xa9\":\"utf8\",\"\uff00\":1,\"\U0001f600\":2}"
	if string(gotMap) != wantMap {
		t.Fatalf("map canon:\n got %q\nwant %q", string(gotMap), wantMap)
	}
}

func TestMarshalCanonJSONRejectsInvalidUTF8AndHostileRawMessage(t *testing.T) {
	// 1. Invalid UTF-8 rejected across strings, map keys/values, structs, RawMessage, and identity map.
	invalidStrings := []string{
		"\xc3",
		"\xff\xfe",
		"valid_prefix_\x80_suffix",
		"\xed\xa0\x80", // UTF-8 encoded surrogate half U+D800
	}
	for _, bad := range invalidStrings {
		if got, err := MarshalCanonJSON(bad); err == nil {
			t.Errorf("expected invalid UTF-8 string %x to fail, got %s", []byte(bad), got)
		}
		if got, err := MarshalCanonJSON(map[string]any{bad: 1}); err == nil {
			t.Errorf("expected invalid UTF-8 map key %x to fail, got %s", []byte(bad), got)
		}
		if got, err := MarshalCanonJSON(map[string]any{"k": bad}); err == nil {
			t.Errorf("expected invalid UTF-8 map val %x to fail, got %s", []byte(bad), got)
		}
		type s struct {
			V string `json:"v"`
		}
		if got, err := MarshalCanonJSON(s{V: bad}); err == nil {
			t.Errorf("expected invalid UTF-8 struct field %x to fail, got %s", []byte(bad), got)
		}
		if _, err := identityBlockBytes(map[string]string{bad: "00"}); err == nil {
			t.Errorf("expected invalid UTF-8 identity key %x to fail", []byte(bad))
		}
	}

	// 2. json.RawMessage trailing garbage & duplicate object keys rejected.
	badRaw := []struct {
		name string
		raw  json.RawMessage
	}{
		{"empty", json.RawMessage(``)},
		{"trailing_garbage", json.RawMessage(`{"a":1} GARBAGE`)},
		{"two_objects", json.RawMessage(`{"a":1}{"b":2}`)},
		{"trailing_number", json.RawMessage(`123 456`)},
		{"dup_key_top", json.RawMessage(`{"a":1,"a":2}`)},
		{"dup_key_escaped", json.RawMessage(`{"a":1,"\u0061":2}`)},
		{"dup_key_nested", json.RawMessage(`{"arr":[{"k":1,"k":2}]}`)},
		{"invalid_utf8_raw", json.RawMessage("{\"a\":\"\xff\"}")},
		{"safe_int_overflow_raw", json.RawMessage(`{"n":9007199254740992}`)},
	}
	for _, tc := range badRaw {
		if got, err := MarshalCanonJSON(tc.raw); err == nil {
			t.Errorf("RawMessage(%s): expected error, got %s", tc.name, got)
		}
	}

	// 3. Valid json.RawMessage (including sibling objects sharing key names) succeeds.
	validRaw := json.RawMessage(` { "b" : 30.0 , "arr" : [ {"k":1}, {"k":2} ] , "a" : "x<y" } `)
	gotRaw, err := MarshalCanonJSON(validRaw)
	if err != nil {
		t.Fatalf("MarshalCanonJSON(validRaw): %v", err)
	}
	wantRaw := `{"a":"x<y","arr":[{"k":1},{"k":2}],"b":30}`
	if string(gotRaw) != wantRaw {
		t.Fatalf("validRaw canon:\n got %s\nwant %s", gotRaw, wantRaw)
	}
}

func TestCanonJSONParityInWShardMetadata(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "hostile_meta.wshard")

	hostileID := "ep<0>&1\u2028\b\f"
	hostileCh := "obs<rgb>&cam\u2029"
	chunkIdx := 2
	rate := 50.0

	ep := &WShardEpisode{
		ID:      hostileID,
		EnvID:   "", // empty env_id MUST be emitted as "env_id":""
		LengthT: 4,
		Timebase: WShardTimebase{
			Type:   "timestamps_ns", // non-ticks MUST omit dt_ns and tick_hz
			TickHz: 99.0,            // ignored when Type == "timestamps_ns"
		},
		Observations: map[string]*WShardChannel{
			hostileCh: {
				Name:           hostileCh,
				DType:          "f32",
				Shape:          nil, // nil Shape MUST marshal as [], NOT null
				Data:           make([]byte, 4*4),
				SamplingRateHz: &rate,
				ContentType:    "application/x-tensor",
			},
		},
		ChunkIndex: &chunkIdx, // TotalChunks == nil MUST omit total_chunks
	}

	if err := CreateWShard(path, ep); err != nil {
		t.Fatalf("CreateWShard: %v", err)
	}
	if _, err := VerifyIdentity(path); err != nil {
		t.Fatalf("VerifyIdentity: %v", err)
	}

	r, err := OpenShard(path)
	if err != nil {
		t.Fatalf("OpenShard: %v", err)
	}
	defer r.Close()

	epRaw, err := r.ReadEntryByName("meta/episode")
	if err != nil {
		t.Fatalf("read meta/episode: %v", err)
	}
	epStr := string(epRaw)
	if !strings.Contains(epStr, `"env_id":""`) {
		t.Errorf("meta/episode missing empty env_id: %s", epStr)
	}
	if strings.Contains(epStr, `"dt_ns"`) || strings.Contains(epStr, `"tick_hz"`) {
		t.Errorf("timestamps_ns timebase should omit dt_ns and tick_hz: %s", epStr)
	}
	if strings.Contains(epStr, `"total_chunks"`) {
		t.Errorf("nil TotalChunks should be omitted: %s", epStr)
	}
	if strings.Contains(epStr, `\u003c`) || strings.Contains(epStr, `\u0026`) || strings.Contains(epStr, `\u2028`) {
		t.Errorf("meta/episode escaped HTML or U+2028: %s", epStr)
	}

	chRaw, err := r.ReadEntryByName("meta/channels")
	if err != nil {
		t.Fatalf("read meta/channels: %v", err)
	}
	chStr := string(chRaw)
	if !strings.Contains(chStr, `"shape":[]`) || strings.Contains(chStr, `"shape":null`) {
		t.Errorf("nil Shape must marshal as [], got: %s", chStr)
	}
	if !strings.Contains(chStr, `"sampling_rate_hz":50`) {
		t.Errorf("expected sampling_rate_hz:50 in meta/channels, got: %s", chStr)
	}

	// Resaving through OpenWShard -> CreateWShard must preserve exact EpisodeIdentity.
	loaded, err := OpenWShard(path)
	if err != nil {
		t.Fatalf("OpenWShard: %v", err)
	}
	resaved := filepath.Join(dir, "resaved.wshard")
	if err := CreateWShard(resaved, loaded); err != nil {
		t.Fatalf("CreateWShard(resaved): %v", err)
	}
	id1, _ := VerifyIdentity(path)
	id2, err := VerifyIdentity(resaved)
	if err != nil {
		t.Fatalf("VerifyIdentity(resaved): %v", err)
	}
	if id1 != id2 {
		t.Fatalf("resaved identity mismatch: %s != %s", id2, id1)
	}
}

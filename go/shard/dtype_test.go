package shard

import (
	"strings"
	"testing"
)

func TestDTypeEnumValues(t *testing.T) {
	checks := []struct {
		dt   DType
		val  uint8
		name string
	}{
		{DTypeFloat32, 0x01, "Float32"},
		{DTypeFloat16, 0x02, "Float16"},
		{DTypeBFloat16, 0x03, "BFloat16"},
		{DTypeInt8, 0x04, "Int8"},
		{DTypeInt16, 0x05, "Int16"},
		{DTypeInt32, 0x06, "Int32"},
		{DTypeInt64, 0x07, "Int64"},
		{DTypeUint8, 0x08, "Uint8"},
		{DTypeUint16, 0x09, "Uint16"},
		{DTypeUint32, 0x0A, "Uint32"},
		{DTypeUint64, 0x0B, "Uint64"},
		{DTypeFloat64, 0x0C, "Float64"},
		{DTypeQINT4, 0x10, "QINT4"},
		{DTypeQINT2, 0x11, "QINT2"},
		{DTypeQINT3, 0x12, "QINT3"},
		{DTypeTernary, 0x13, "Ternary"},
		{DTypeBinary, 0x14, "Binary"},
	}
	for _, c := range checks {
		if uint8(c.dt) != c.val {
			t.Errorf("DType%s = 0x%02x, want 0x%02x", c.name, uint8(c.dt), c.val)
		}
	}
}

func TestDTypeName(t *testing.T) {
	cases := map[DType]string{
		DTypeFloat32:  "float32",
		DTypeFloat16:  "float16",
		DTypeBFloat16: "bfloat16",
		DTypeFloat64:  "float64",
		DTypeInt8:     "int8",
		DTypeInt16:    "int16",
		DTypeInt32:    "int32",
		DTypeInt64:    "int64",
		DTypeUint8:    "uint8",
		DTypeUint16:   "uint16",
		DTypeUint32:   "uint32",
		DTypeUint64:   "uint64",
		DTypeQINT4:    "qint4",
		DTypeQINT2:    "qint2",
		DTypeQINT3:    "qint3",
		DTypeTernary:  "ternary",
		DTypeBinary:   "binary",
	}
	for dt, want := range cases {
		got := DTypeName(dt)
		if got != want {
			t.Errorf("DTypeName(0x%02x) = %q, want %q", uint8(dt), got, want)
		}
	}
	unknown := DTypeName(DType(0xFF))
	if !strings.Contains(unknown, "unknown") {
		t.Errorf("DTypeName(0xFF) = %q, want 'unknown' prefix", unknown)
	}
}

func TestParseDTypeName(t *testing.T) {
	cases := []struct {
		name string
		dt   DType
	}{
		{"float32", DTypeFloat32}, {"f32", DTypeFloat32},
		{"float64", DTypeFloat64}, {"f64", DTypeFloat64},
		{"float16", DTypeFloat16}, {"f16", DTypeFloat16},
		{"bfloat16", DTypeBFloat16}, {"bf16", DTypeBFloat16},
		{"int8", DTypeInt8}, {"i8", DTypeInt8},
		{"int16", DTypeInt16}, {"i16", DTypeInt16},
		{"int32", DTypeInt32}, {"i32", DTypeInt32},
		{"int64", DTypeInt64}, {"i64", DTypeInt64},
		{"uint8", DTypeUint8}, {"u8", DTypeUint8},
		{"uint16", DTypeUint16}, {"u16", DTypeUint16},
		{"uint32", DTypeUint32}, {"u32", DTypeUint32},
		{"uint64", DTypeUint64}, {"u64", DTypeUint64},
		{"qint4", DTypeQINT4}, {"q4", DTypeQINT4}, {"int4", DTypeQINT4},
		{"qint2", DTypeQINT2}, {"q2", DTypeQINT2},
		{"qint3", DTypeQINT3}, {"q3", DTypeQINT3},
		{"ternary", DTypeTernary}, {"trit", DTypeTernary},
		{"binary", DTypeBinary}, {"bit", DTypeBinary}, {"b1", DTypeBinary},
	}
	for _, tc := range cases {
		dt, ok := ParseDTypeName(tc.name)
		if !ok {
			t.Errorf("ParseDTypeName(%q) returned false", tc.name)
			continue
		}
		if dt != tc.dt {
			t.Errorf("ParseDTypeName(%q) = 0x%02x, want 0x%02x", tc.name, uint8(dt), uint8(tc.dt))
		}
	}

	unknowns := []string{"", "float128", "complex64", "void", "FLOAT32"}
	for _, name := range unknowns {
		_, ok := ParseDTypeName(name)
		if ok {
			t.Errorf("ParseDTypeName(%q) should return false", name)
		}
	}
}

func TestDTypeSize(t *testing.T) {
	cases := map[DType]int{
		DTypeFloat32: 4, DTypeFloat64: 8,
		DTypeFloat16: 2, DTypeBFloat16: 2,
		DTypeInt8: 1, DTypeInt16: 2, DTypeInt32: 4, DTypeInt64: 8,
		DTypeUint8: 1, DTypeUint16: 2, DTypeUint32: 4, DTypeUint64: 8,
		DTypeQINT4: 1, DTypeQINT2: 1, DTypeQINT3: 1,
		DTypeTernary: 1, DTypeBinary: 1,
	}
	for dt, want := range cases {
		if got := DTypeSize(dt); got != want {
			t.Errorf("DTypeSize(%s) = %d, want %d", DTypeName(dt), got, want)
		}
	}
	if DTypeSize(DType(0xFF)) != 0 {
		t.Error("DTypeSize(unknown) should return 0")
	}
}

func TestDTypeBitsPerElement(t *testing.T) {
	cases := map[DType]int{
		DTypeFloat32: 32, DTypeFloat64: 64,
		DTypeFloat16: 16, DTypeBFloat16: 16,
		DTypeInt8: 8, DTypeUint8: 8,
		DTypeQINT4: 4, DTypeQINT3: 3, DTypeQINT2: 2,
		DTypeTernary: 2, DTypeBinary: 1,
	}
	for dt, want := range cases {
		if got := DTypeBitsPerElement(dt); got != want {
			t.Errorf("DTypeBitsPerElement(%s) = %d, want %d", DTypeName(dt), got, want)
		}
	}
	if DTypeBitsPerElement(DType(0xFF)) != 0 {
		t.Error("DTypeBitsPerElement(unknown) should return 0")
	}
}

func TestDTypeIsQuantized(t *testing.T) {
	quantized := []DType{DTypeQINT4, DTypeQINT2, DTypeQINT3, DTypeTernary, DTypeBinary}
	for _, dt := range quantized {
		if !DTypeIsQuantized(dt) {
			t.Errorf("%s should be quantized", DTypeName(dt))
		}
	}
	notQuantized := []DType{DTypeFloat32, DTypeFloat16, DTypeBFloat16, DTypeFloat64,
		DTypeInt8, DTypeInt16, DTypeInt32, DTypeInt64,
		DTypeUint8, DTypeUint16, DTypeUint32, DTypeUint64}
	for _, dt := range notQuantized {
		if DTypeIsQuantized(dt) {
			t.Errorf("%s should not be quantized", DTypeName(dt))
		}
	}
}

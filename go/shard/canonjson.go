// canonjson.go — glyph SPEC-CANON (with RFC 8785 §3.2.2.2 string escaping)
// canonical JSON encoder.
//
// Every metadata block (meta/wshard, meta/episode, meta/channels,
// meta/provenance, meta/identity, meta/manifest, event/*) is hashed into
// meta/identity or manifest seals, so Go and Python must emit identical bytes
// for identical logical values. Go's encoding/json diverges from glyph
// SPEC-CANON (with RFC 8785 §3.2.2.2 string escaping) on:
//
//   - HTML characters (<, >, &): encoding/json escapes to \u003c etc.; canon writes raw
//   - U+2028 / U+2029: encoding/json escapes; canon writes raw UTF-8
//   - Backspace, formfeed: encoding/json writes \u0008 / \u000c; canon writes \b / \f
//   - Invalid UTF-8: encoding/json substitutes U+FFFD; canon rejects invalid UTF-8
//   - Integers past ±(2^53-1): canon rejects rather than silently collapsing to float64
package shard

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

const maxCanonDepth = 1000

var (
	jsonNumberType     = reflect.TypeOf(json.Number(""))
	jsonRawMessageType = reflect.TypeOf(json.RawMessage(nil))
)

// MarshalCanonJSON serializes v to canonical JSON bytes per glyph SPEC-CANON
// (with RFC 8785 §3.2.2.2 string escaping):
//   - Object keys sorted strictly by UTF-8 byte order, zero insignificant whitespace.
//   - Integers validated against ±(2^53 - 1) (±9007199254740991).
//   - Finite floats only (NaN/Inf rejected); integer-valued floats within safe
//     integer range render without ".0" (e.g. 30.0 -> 30, -0.0 -> 0), matching
//     Python's glyph.canon_json(from_json_loose(...)).
//   - Valid UTF-8 strings only, escaped per RFC 8785 §3.2.2.2 (raw <, >, &,
//     U+2028, U+2029; short escapes \" \\ \b \f \n \r \t; \u00xx for other C0 controls).
func MarshalCanonJSON(v any) ([]byte, error) {
	var b bytes.Buffer
	if err := writeCanonValue(&b, reflect.ValueOf(v), 0); err != nil {
		return nil, err
	}
	return b.Bytes(), nil
}

func writeCanonValue(b *bytes.Buffer, rv reflect.Value, depth int) error {
	if depth > maxCanonDepth {
		return fmt.Errorf("canonjson: nesting depth exceeds %d", maxCanonDepth)
	}
	if !rv.IsValid() {
		b.WriteString("null")
		return nil
	}

	// Unwrap pointers and interfaces first.
	for rv.Kind() == reflect.Interface || rv.Kind() == reflect.Ptr {
		if rv.IsNil() {
			b.WriteString("null")
			return nil
		}
		rv = rv.Elem()
	}

	// Special-case json.Number and json.RawMessage before kind dispatch.
	if rv.Type() == jsonNumberType {
		return writeCanonJSONNumber(b, rv.String())
	}
	if rv.Type() == jsonRawMessageType {
		if rv.IsNil() {
			b.WriteString("null")
			return nil
		}
		parsed, err := decodeStrictRawMessage(rv.Bytes(), depth)
		if err != nil {
			return err
		}
		return writeCanonValue(b, reflect.ValueOf(parsed), depth)
	}

	switch rv.Kind() {
	case reflect.Bool:
		if rv.Bool() {
			b.WriteString("true")
		} else {
			b.WriteString("false")
		}
		return nil

	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		n := rv.Int()
		if n > maxSafeInt || n < -maxSafeInt {
			return fmt.Errorf("canonjson: integer %d exceeds safe bound +/-%d", n, maxSafeInt)
		}
		b.WriteString(strconv.FormatInt(n, 10))
		return nil

	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		u := rv.Uint()
		if u > uint64(maxSafeInt) {
			return fmt.Errorf("canonjson: uint %d exceeds safe bound %d", u, maxSafeInt)
		}
		b.WriteString(strconv.FormatUint(u, 10))
		return nil

	case reflect.Float32:
		f32 := float32(rv.Float())
		if math.IsNaN(float64(f32)) || math.IsInf(float64(f32), 0) {
			return fmt.Errorf("canonjson: non-finite float %v", f32)
		}
		// Convert via shortest 32-bit decimal representation so float32(0.1)
		// renders as 0.1 rather than 0.10000000149011612.
		s32 := strconv.FormatFloat(float64(f32), 'g', -1, 32)
		f64, err := strconv.ParseFloat(s32, 64)
		if err != nil {
			return err
		}
		return writeCanonFloat64(b, f64)

	case reflect.Float64:
		return writeCanonFloat64(b, rv.Float())

	case reflect.String:
		return writeCanonString(b, rv.String())

	case reflect.Slice:
		if rv.IsNil() {
			b.WriteString("null")
			return nil
		}
		return writeCanonSequence(b, rv, depth)

	case reflect.Array:
		return writeCanonSequence(b, rv, depth)

	case reflect.Map:
		if rv.IsNil() {
			b.WriteString("null")
			return nil
		}
		if rv.Type().Key().Kind() != reflect.String {
			return fmt.Errorf("canonjson: unsupported map key type %s", rv.Type().Key())
		}
		type kv struct {
			key string
			val reflect.Value
		}
		entries := make([]kv, 0, rv.Len())
		iter := rv.MapRange()
		for iter.Next() {
			entries = append(entries, kv{
				key: iter.Key().String(),
				val: iter.Value(),
			})
		}
		sort.Slice(entries, func(i, j int) bool {
			return entries[i].key < entries[j].key
		})
		b.WriteByte('{')
		for i, e := range entries {
			if i > 0 {
				b.WriteByte(',')
			}
			if err := writeCanonString(b, e.key); err != nil {
				return err
			}
			b.WriteByte(':')
			if err := writeCanonValue(b, e.val, depth+1); err != nil {
				return err
			}
		}
		b.WriteByte('}')
		return nil

	case reflect.Struct:
		fields, err := collectCanonStructFields(rv)
		if err != nil {
			return err
		}
		sort.Slice(fields, func(i, j int) bool {
			return fields[i].key < fields[j].key
		})
		for i := 1; i < len(fields); i++ {
			if fields[i].key == fields[i-1].key {
				return fmt.Errorf("canonjson: duplicate struct JSON key %q", fields[i].key)
			}
		}
		b.WriteByte('{')
		for i, f := range fields {
			if i > 0 {
				b.WriteByte(',')
			}
			if err := writeCanonString(b, f.key); err != nil {
				return err
			}
			b.WriteByte(':')
			if err := writeCanonValue(b, f.val, depth+1); err != nil {
				return err
			}
		}
		b.WriteByte('}')
		return nil

	default:
		return fmt.Errorf("canonjson: unsupported type %s", rv.Type())
	}
}

type canonStructField struct {
	key string
	val reflect.Value
}

func collectCanonStructFields(rv reflect.Value) ([]canonStructField, error) {
	rt := rv.Type()
	var out []canonStructField
	for i := 0; i < rt.NumField(); i++ {
		sf := rt.Field(i)
		if sf.PkgPath != "" && !sf.Anonymous {
			continue // unexported
		}
		tag := sf.Tag.Get("json")
		if tag == "-" {
			continue
		}
		name, opts := parseJSONTag(tag)
		fv := rv.Field(i)

		if sf.Anonymous && tag == "" {
			inner := fv
			if inner.Kind() == reflect.Ptr {
				if inner.IsNil() {
					continue
				}
				inner = inner.Elem()
			}
			if inner.Kind() == reflect.Struct {
				sub, err := collectCanonStructFields(inner)
				if err != nil {
					return nil, err
				}
				out = append(out, sub...)
				continue
			}
		}
		if sf.PkgPath != "" {
			continue
		}
		if name == "" {
			name = sf.Name
		}
		if opts.contains("omitempty") && isCanonEmptyValue(fv) {
			continue
		}
		out = append(out, canonStructField{key: name, val: fv})
	}
	return out, nil
}

type jsonTagOpts string

func parseJSONTag(tag string) (string, jsonTagOpts) {
	name, rest, ok := strings.Cut(tag, ",")
	if !ok {
		return tag, ""
	}
	return name, jsonTagOpts(rest)
}

func (o jsonTagOpts) contains(opt string) bool {
	if len(o) == 0 {
		return false
	}
	s := string(o)
	for s != "" {
		var name string
		name, s, _ = strings.Cut(s, ",")
		if name == opt {
			return true
		}
	}
	return false
}

func isCanonEmptyValue(v reflect.Value) bool {
	switch v.Kind() {
	case reflect.Array, reflect.Map, reflect.Slice, reflect.String:
		return v.Len() == 0
	case reflect.Bool:
		return !v.Bool()
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return v.Int() == 0
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return v.Uint() == 0
	case reflect.Float32, reflect.Float64:
		return v.Float() == 0
	case reflect.Interface, reflect.Ptr:
		return v.IsNil()
	}
	return false
}

func writeCanonSequence(b *bytes.Buffer, rv reflect.Value, depth int) error {
	b.WriteByte('[')
	n := rv.Len()
	for i := 0; i < n; i++ {
		if i > 0 {
			b.WriteByte(',')
		}
		if err := writeCanonValue(b, rv.Index(i), depth+1); err != nil {
			return err
		}
	}
	b.WriteByte(']')
	return nil
}

func writeCanonFloat64(b *bytes.Buffer, f float64) error {
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return fmt.Errorf("canonjson: non-finite float %v", f)
	}
	if f == 0 {
		b.WriteByte('0')
		return nil
	}
	if math.Trunc(f) == f && f >= -float64(maxSafeInt) && f <= float64(maxSafeInt) {
		b.WriteString(strconv.FormatInt(int64(f), 10))
		return nil
	}
	s := strconv.FormatFloat(f, 'g', -1, 64)
	if !strings.ContainsAny(s, ".e") {
		s += ".0"
	}
	b.WriteString(s)
	return nil
}

func writeCanonJSONNumber(b *bytes.Buffer, raw string) error {
	if raw == "" {
		return fmt.Errorf("canonjson: empty json.Number")
	}
	if !strings.ContainsAny(raw, ".eE") {
		n, err := strconv.ParseInt(raw, 10, 64)
		if err != nil {
			return fmt.Errorf("canonjson: integer %q exceeds int64 or is invalid: %w", raw, err)
		}
		if n > maxSafeInt || n < -maxSafeInt {
			return fmt.Errorf("canonjson: integer %d exceeds safe bound +/-%d", n, maxSafeInt)
		}
		b.WriteString(strconv.FormatInt(n, 10))
		return nil
	}
	f, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return fmt.Errorf("canonjson: invalid float number %q: %w", raw, err)
	}
	return writeCanonFloat64(b, f)
}

func decodeStrictRawMessage(raw []byte, depth int) (any, error) {
	if !utf8.Valid(raw) {
		return nil, fmt.Errorf("canonjson: RawMessage contains invalid UTF-8")
	}
	if !json.Valid(raw) {
		return nil, fmt.Errorf("canonjson: invalid RawMessage JSON")
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	val, err := parseStrictJSONValue(dec, depth)
	if err != nil {
		return nil, err
	}
	if extra, err := dec.Token(); err != io.EOF {
		return nil, fmt.Errorf("canonjson: trailing data in RawMessage: %v (%v)", extra, err)
	}
	return val, nil
}

func parseStrictJSONValue(dec *json.Decoder, depth int) (any, error) {
	if depth > maxCanonDepth {
		return nil, fmt.Errorf("canonjson: nesting depth exceeds %d", maxCanonDepth)
	}
	tok, err := dec.Token()
	if err != nil {
		return nil, fmt.Errorf("canonjson: invalid RawMessage: %w", err)
	}
	if delim, ok := tok.(json.Delim); ok {
		switch delim {
		case '{':
			seen := make(map[string]struct{})
			obj := make(map[string]any)
			for dec.More() {
				ktok, err := dec.Token()
				if err != nil {
					return nil, fmt.Errorf("canonjson: invalid object key in RawMessage: %w", err)
				}
				key, ok := ktok.(string)
				if !ok {
					return nil, fmt.Errorf("canonjson: non-string object key in RawMessage")
				}
				if _, dup := seen[key]; dup {
					return nil, fmt.Errorf("canonjson: duplicate object key %q in RawMessage", key)
				}
				seen[key] = struct{}{}
				val, err := parseStrictJSONValue(dec, depth+1)
				if err != nil {
					return nil, err
				}
				obj[key] = val
			}
			if end, err := dec.Token(); err != nil || end != json.Delim('}') {
				return nil, fmt.Errorf("canonjson: expected '}' in RawMessage")
			}
			return obj, nil
		case '[':
			arr := make([]any, 0)
			for dec.More() {
				val, err := parseStrictJSONValue(dec, depth+1)
				if err != nil {
					return nil, err
				}
				arr = append(arr, val)
			}
			if end, err := dec.Token(); err != nil || end != json.Delim(']') {
				return nil, fmt.Errorf("canonjson: expected ']' in RawMessage")
			}
			return arr, nil
		default:
			return nil, fmt.Errorf("canonjson: unexpected delimiter %q in RawMessage", delim)
		}
	}
	return tok, nil
}

// writeCanonString validates UTF-8 and escapes per glyph SPEC-CANON (with
// RFC 8785 §3.2.2.2 string escaping), matching glyph's writeJSONString byte
// for byte: short forms for " \ \b \f \n \r \t, \u00xx for the other C0
// controls, every other valid UTF-8 byte raw.
func writeCanonString(b *bytes.Buffer, s string) error {
	if !utf8.ValidString(s) {
		return fmt.Errorf("canonjson: invalid UTF-8 string")
	}
	b.WriteByte('"')
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch c {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			if c < 0x20 {
				fmt.Fprintf(b, `\u%04x`, c)
			} else {
				b.WriteByte(c)
			}
		}
	}
	b.WriteByte('"')
	return nil
}

// writeCanonStringMap writes m as a JSON object with keys sorted by UTF-8
// bytes, which for Go strings is plain < . No duplicate check: a Go map cannot
// hold one.
func writeCanonStringMap(b *bytes.Buffer, m map[string]string) error {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	b.WriteByte('{')
	for i, k := range keys {
		if i > 0 {
			b.WriteByte(',')
		}
		if err := writeCanonString(b, k); err != nil {
			return err
		}
		b.WriteByte(':')
		if err := writeCanonString(b, m[k]); err != nil {
			return err
		}
	}
	b.WriteByte('}')
	return nil
}

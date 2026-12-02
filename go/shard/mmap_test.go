package shard

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestMappedFileSliceBoundsAndOverflow(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "sample.bin")
	payload := []byte("0123456789abcdef")
	if err := os.WriteFile(path, payload, 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	mf, err := MmapFile(path)
	if err != nil {
		t.Fatalf("MmapFile: %v", err)
	}
	defer mf.Close()

	if mf.Size() != int64(len(payload)) {
		t.Fatalf("Size() = %d, want %d", mf.Size(), len(payload))
	}

	// Valid slices
	if got := mf.Slice(0, int64(len(payload))); !bytes.Equal(got, payload) {
		t.Fatalf("full Slice mismatch: %q", got)
	}
	if got := mf.Slice(4, 6); !bytes.Equal(got, []byte("456789")) {
		t.Fatalf("interior Slice mismatch: %q", got)
	}
	if got := mf.Slice(0, 0); got == nil || len(got) != 0 {
		t.Fatalf("zero Slice at start: got %v", got)
	}
	if got := mf.Slice(int64(len(payload)), 0); got == nil || len(got) != 0 {
		t.Fatalf("zero Slice at end: got %v", got)
	}

	// Negative and int64-overflow inputs MUST return nil without panicking
	invalid := [][2]int64{
		{-1, 1},
		{-1, 0},
		{-100, 50},
		{math.MinInt64, 1},
		{math.MinInt64, 0},
		{0, -1},
		{5, -1},
		{5, -5},
		{0, math.MinInt64},
		{0, int64(len(payload)) + 1},
		{int64(len(payload)), 1},
		{int64(len(payload)) + 1, 0},
		{math.MaxInt64, 1},
		{math.MaxInt64, 10},
		{1, math.MaxInt64},
		{math.MaxInt64/2 + 2, math.MaxInt64/2 + 2},
	}
	for _, tc := range invalid {
		if got := mf.Slice(tc[0], tc[1]); got != nil {
			t.Errorf("Slice(%d, %d) = %v, want nil", tc[0], tc[1], got)
		}
	}

	// Nil receiver check
	var nilMF *MappedFile
	if got := nilMF.Slice(0, 0); got != nil {
		t.Errorf("nil MappedFile.Slice(0,0) = %v, want nil", got)
	}

	// Empty file check
	emptyPath := filepath.Join(dir, "empty.bin")
	if err := os.WriteFile(emptyPath, nil, 0o644); err != nil {
		t.Fatalf("WriteFile(empty): %v", err)
	}
	emptyMF, err := MmapFile(emptyPath)
	if err != nil {
		t.Fatalf("MmapFile(empty): %v", err)
	}
	defer emptyMF.Close()
	if got := emptyMF.Slice(0, 1); got != nil {
		t.Errorf("empty MappedFile.Slice(0,1) = %v, want nil", got)
	}
	if got := emptyMF.Slice(-1, 1); got != nil {
		t.Errorf("empty MappedFile.Slice(-1,1) = %v, want nil", got)
	}
}

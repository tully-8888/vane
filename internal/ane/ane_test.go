package ane

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"unsafe"
)

func TestUapiLayoutAndIoctlNumbers(t *testing.T) {
	if got := unsafe.Sizeof(GetCapsArgs{}); got != 32 {
		t.Fatalf("sizeof(GetCapsArgs) = %d, want 32", got)
	}
	if got := unsafe.Sizeof(H16Section{}); got != 16 {
		t.Fatalf("sizeof(H16Section) = %d, want 16", got)
	}
	if got := unsafe.Sizeof(H16LoadArgs{}); got != 88 {
		t.Fatalf("sizeof(H16LoadArgs) = %d, want 88", got)
	}
	if got := unsafe.Sizeof(H16Buffer{}); got != 16 {
		t.Fatalf("sizeof(H16Buffer) = %d, want 16", got)
	}
	if got := unsafe.Sizeof(H16ExecArgs{}); got != 16 {
		t.Fatalf("sizeof(H16ExecArgs) = %d, want 16", got)
	}

	wantGetCaps := uintptr((3 << 30) | (32 << 16) | (0x64 << 8) | (0x40 + 0x00))
	wantLoad := uintptr((3 << 30) | (88 << 16) | (0x64 << 8) | (0x40 + 0x07))
	wantExec := uintptr((1 << 30) | (16 << 16) | (0x64 << 8) | (0x40 + 0x08))
	if IoctlGetCaps != wantGetCaps {
		t.Fatalf("IoctlGetCaps = 0x%x, want 0x%x", IoctlGetCaps, wantGetCaps)
	}
	if IoctlH16Load != wantLoad {
		t.Fatalf("IoctlH16Load = 0x%x, want 0x%x", IoctlH16Load, wantLoad)
	}
	if IoctlH16Exec != wantExec {
		t.Fatalf("IoctlH16Exec = 0x%x, want 0x%x", IoctlH16Exec, wantExec)
	}
	if MmapOffset(0) != 1<<32 || MmapOffset(3) != 4<<32 {
		t.Fatalf("unexpected MmapOffset values")
	}
}

func TestDiscoverProbeAndMockExecution(t *testing.T) {
	// Empty device list -> ErrNoMatchingDevice
	emptyTr := NewMockTransport(map[string]MockDeviceSpec{}, nil)
	if _, _, err := DiscoverDevice(emptyTr, "", ChipH17); !errors.Is(err, ErrNoMatchingDevice) {
		t.Fatalf("expected ErrNoMatchingDevice, got %v", err)
	}

	// Permission error does not masquerade as ErrNoMatchingDevice
	permTr := NewMockTransport(map[string]MockDeviceSpec{
		"/dev/accel/accel0": {OpenErr: syscall.EACCES},
	}, nil)
	if _, _, err := DiscoverDevice(permTr, "", ChipH17); err == nil || errors.Is(err, ErrNoMatchingDevice) {
		t.Fatalf("expected EACCES error, got %v", err)
	}

	// Probe skips non-ANE devices and discovers H17 node
	tr := NewMockTransport(map[string]MockDeviceSpec{
		"/dev/accel/accel0": {GetCapsErr: syscall.ENOTTY},
		"/dev/accel/accel1": {ABIVersion: ABIV3, ChipFamily: ChipH17},
	}, nil)
	devs, err := ProbeDevices(tr, "")
	if err != nil || len(devs) != 1 || devs[0].Path != "/dev/accel/accel1" || devs[0].ChipFamily != ChipH17 {
		t.Fatalf("ProbeDevices unexpected result: devs=%+v err=%v", devs, err)
	}

	// Mock copy + poison + repeatability + in-place page-size check
	fd, caps, err := DiscoverDevice(tr, "", ChipH17)
	if err != nil {
		t.Fatalf("DiscoverDevice failed: %v", err)
	}
	defer tr.Close(fd)

	loaded := LoadedProgram{
		SurfaceCount:      2,
		SurfaceSizes:      []uint64{64, 64},
		SurfaceDirections: []uint32{1, 2},
	}
	tr.openFDs[fd].loaded = &loaded
	tr.openFDs[fd].surfaces = [][]byte{make([]byte, PageSize16K), make([]byte, PageSize16K)}

	inData := make([]byte, 64)
	for i := range inData {
		inData[i] = byte(i + 1)
	}
	outBytes, rep, err := ExecuteProgram(tr, fd, caps, loaded, [][]byte{inData}, ExecOptions{Runs: 3})
	if err != nil {
		t.Fatalf("ExecuteProgram copy mode failed: %v", err)
	}
	if !bytes.Equal(outBytes, inData) || !rep.Repeatable || len(rep.LatenciesMS) != 3 {
		t.Fatalf("unexpected copy mode report: %+v", rep)
	}
	if len(tr.ObservedOutputPoisonOK) != 3 || !tr.ObservedOutputPoisonOK[0] || !tr.ObservedOutputPoisonOK[1] || !tr.ObservedOutputPoisonOK[2] {
		t.Fatalf("expected 0xff output poison before every run, got %v", tr.ObservedOutputPoisonOK)
	}

	// In-place mode succeeds on 16 KiB host page size
	outIP, repIP, err := ExecuteProgram(tr, fd, caps, loaded, [][]byte{inData}, ExecOptions{Runs: 2, InPlace: true})
	if err != nil || !bytes.Equal(outIP, inData) || repIP.Mode != "in-place" {
		t.Fatalf("in-place mode failed: err=%v rep=%+v", err, repIP)
	}

	// In-place mode rejects 4 KiB host page size
	tr.HostPageSize = 4096
	if _, _, err := ExecuteProgram(tr, fd, caps, loaded, [][]byte{inData}, ExecOptions{Runs: 1, InPlace: true}); err == nil {
		t.Fatalf("expected 4 KiB in-place rejection")
	}
	tr.HostPageSize = PageSize16K

	// Non-deterministic repeatability failure detection
	tr.ComputeFn = func(inputs [][]byte, call int) []byte {
		cp := make([]byte, len(inputs[0]))
		copy(cp, inputs[0])
		if call%2 == 0 {
			cp[0] ^= 1
		}
		return cp
	}
	if _, _, err := ExecuteProgram(tr, fd, caps, loaded, [][]byte{inData}, ExecOptions{Runs: 2}); err == nil {
		t.Fatalf("expected non-deterministic output error")
	}

	// LinuxTransport.H16Exec rejects empty buffer slice and empty individual buffers without panicking
	var lt LinuxTransport
	if err := lt.H16Exec(-1, nil, 0, false); err == nil {
		t.Fatalf("expected error on empty bufs in LinuxTransport.H16Exec")
	}
	if err := lt.H16Exec(-1, [][]byte{make([]byte, 64), {}}, 2, false); err == nil {
		t.Fatalf("expected error on zero-length buffer in LinuxTransport.H16Exec")
	}
}

type zeroSizeLoadTransport struct {
	*MockTransport
}

func (z zeroSizeLoadTransport) H16Load(fd int, hwx []byte, sections [4]struct {
	Kind uint32
	Data []byte
}) (H16LoadArgs, error) {
	return H16LoadArgs{
		SurfaceCount:     2,
		SurfaceSize:      [MaxSurfaces]uint64{64, 0},
		SurfaceDirection: [MaxSurfaces]uint32{1, 2},
	}, nil
}

func TestLoadProgramRejectsZeroSurfaceSize(t *testing.T) {
	base := NewMockTransport(map[string]MockDeviceSpec{
		"/dev/accel/accel0": {ABIVersion: ABIV3, ChipFamily: ChipH17},
	}, nil)
	tr := zeroSizeLoadTransport{MockTransport: base}
	fd, _, err := DiscoverDevice(tr, "", ChipH17)
	if err != nil {
		t.Fatalf("DiscoverDevice failed: %v", err)
	}
	defer tr.Close(fd)
	secs := map[uint32][]byte{
		SectionGeneric:        make([]byte, SectionMin),
		SectionOperation:      make([]byte, SectionMin),
		SectionProcedure:      make([]byte, SectionMin),
		SectionTextProperties: make([]byte, SectionMin),
	}
	if _, err := LoadProgram(tr, fd, []byte{1, 2, 3, 4}, secs); err == nil {
		t.Fatalf("expected LoadProgram to reject zero SurfaceSize[1]")
	}
}

func TestComputeLatencyStatsAndWarmup(t *testing.T) {
	approxEq := func(a, b float64) bool { return math.Abs(a-b) < 1e-9 }

	// Single sample
	mn, md, p95, mean := ComputeLatencyStats([]float64{4.25})
	if !approxEq(mn, 4.25) || !approxEq(md, 4.25) || !approxEq(p95, 4.25) || !approxEq(mean, 4.25) {
		t.Fatalf("single sample stats mismatch: min=%v med=%v p95=%v mean=%v", mn, md, p95, mean)
	}

	// Even count (unsorted input): [10, 2, 8, 4] -> sorted [2, 4, 8, 10]
	// min=2, median=6, p95 at pos=0.95*3=2.85 -> 8 + 0.85*(10-8) = 9.7, mean=6
	mn, md, p95, mean = ComputeLatencyStats([]float64{10, 2, 8, 4})
	if !approxEq(mn, 2.0) || !approxEq(md, 6.0) || !approxEq(p95, 9.7) || !approxEq(mean, 6.0) {
		t.Fatalf("even sample stats mismatch: min=%v med=%v p95=%v mean=%v", mn, md, p95, mean)
	}

	// Odd count 1..20 (21 values: 1..21) -> min=1, median=11, p95 at pos=0.95*20=19 -> 20, mean=11
	vals := make([]float64, 21)
	for i := range vals {
		vals[i] = float64(21 - i)
	}
	mn, md, p95, mean = ComputeLatencyStats(vals)
	if !approxEq(mn, 1.0) || !approxEq(md, 11.0) || !approxEq(p95, 20.0) || !approxEq(mean, 11.0) {
		t.Fatalf("21-sample stats mismatch: min=%v med=%v p95=%v mean=%v", mn, md, p95, mean)
	}

	// Warmup executes warmup+runs total calls, checks determinism on warmup too, and records only timed runs
	calls := 0
	tr := NewMockTransport(map[string]MockDeviceSpec{
		"/dev/accel/accel0": {ABIVersion: ABIV3, ChipFamily: ChipH17},
	}, func(inputs [][]byte, _ int) []byte {
		calls++
		cp := make([]byte, len(inputs[0]))
		copy(cp, inputs[0])
		return cp
	})
	fd, caps, err := DiscoverDevice(tr, "", ChipH17)
	if err != nil {
		t.Fatalf("DiscoverDevice: %v", err)
	}
	defer tr.Close(fd)
	loaded := LoadedProgram{
		SurfaceCount:      2,
		SurfaceSizes:      []uint64{64, 64},
		SurfaceDirections: []uint32{1, 2},
	}
	tr.openFDs[fd].loaded = &loaded
	tr.openFDs[fd].surfaces = [][]byte{make([]byte, PageSize16K), make([]byte, PageSize16K)}

	inData := make([]byte, 64)
	inData[0] = 0x42
	_, rep, err := ExecuteProgram(tr, fd, caps, loaded, [][]byte{inData}, ExecOptions{Runs: 5, Warmup: 3})
	if err != nil {
		t.Fatalf("ExecuteProgram with warmup failed: %v", err)
	}
	if calls != 8 {
		t.Fatalf("expected 8 total executions (3 warmup + 5 timed), got %d", calls)
	}
	if rep.Runs != 5 || rep.Warmup != 3 || len(rep.LatenciesMS) != 5 {
		t.Fatalf("unexpected warmup report counts: runs=%d warmup=%d len(lat)=%d", rep.Runs, rep.Warmup, len(rep.LatenciesMS))
	}
	if !(rep.MinMS <= rep.MedianMS && rep.MedianMS <= rep.P95MS) {
		t.Fatalf("latency ordering violated: min=%v med=%v p95=%v", rep.MinMS, rep.MedianMS, rep.P95MS)
	}

	// Non-determinism between a warmup run and a timed run must fail
	badCalls := 0
	tr.ComputeFn = func(inputs [][]byte, _ int) []byte {
		badCalls++
		cp := make([]byte, len(inputs[0]))
		copy(cp, inputs[0])
		if badCalls == 1 {
			cp[0] ^= 0x01 // corrupt warmup run 1
		}
		return cp
	}
	if _, _, err := ExecuteProgram(tr, fd, caps, loaded, [][]byte{inData}, ExecOptions{Runs: 2, Warmup: 1}); err == nil {
		t.Fatalf("expected non-determinism between warmup and timed run to fail")
	}

	// Negative warmup rejected
	if _, _, err := ExecuteProgram(tr, fd, caps, loaded, [][]byte{inData}, ExecOptions{Runs: 1, Warmup: -1}); err == nil {
		t.Fatalf("expected negative warmup to be rejected")
	}
}

func TestMultiABIProbeAndFilter(t *testing.T) {
	tr := NewMockTransport(map[string]MockDeviceSpec{
		"/dev/accel/accel0": {GetCapsErr: syscall.ENOTTY},
		"/dev/accel/accel1": {ABIVersion: ABIV1, ChipFamily: ChipH13},
		"/dev/accel/accel2": {ABIVersion: ABIV2, ChipFamily: ChipH14, SectionSize: 24, BindSize: 24, ExecIOSize: 32},
		"/dev/accel/accel3": {ABIVersion: ABIV3, ChipFamily: ChipH16},
		"/dev/accel/accel4": {ABIVersion: ABIV3, ChipFamily: ChipH17},
	}, nil)

	all, err := ProbeDevices(tr, "")
	if err != nil {
		t.Fatalf("ProbeDevices failed: %v", err)
	}
	if len(all) != 4 {
		t.Fatalf("ProbeDevices returned %d devices, want 4: %+v", len(all), all)
	}
	if all[0].ABIVersion != ABIV1 || all[0].ChipFamily != ChipH13 {
		t.Fatalf("unexpected dev[0]: %+v", all[0])
	}
	if all[1].ABIVersion != ABIV2 || all[1].ChipFamily != ChipH14 || all[1].SectionSize != 24 || all[1].BindSize != 24 || all[1].ExecIOSize != 32 {
		t.Fatalf("unexpected dev[1]: %+v", all[1])
	}
	if all[2].ABIVersion != ABIV3 || all[2].ChipFamily != ChipH16 {
		t.Fatalf("unexpected dev[2]: %+v", all[2])
	}
	if all[3].ABIVersion != ABIV3 || all[3].ChipFamily != ChipH17 {
		t.Fatalf("unexpected dev[3]: %+v", all[3])
	}

	v1Devs, err := ProbeDevicesFilter(tr, "", ABIV1)
	if err != nil || len(v1Devs) != 1 || v1Devs[0].ChipFamily != ChipH13 {
		t.Fatalf("ProbeDevicesFilter(v1) = %+v, err=%v", v1Devs, err)
	}
	v2Devs, err := ProbeDevicesFilter(tr, "", ABIV2)
	if err != nil || len(v2Devs) != 1 || v2Devs[0].ChipFamily != ChipH14 {
		t.Fatalf("ProbeDevicesFilter(v2) = %+v, err=%v", v2Devs, err)
	}
	v3Devs, err := ProbeDevicesFilter(tr, "", ABIV3)
	if err != nil || len(v3Devs) != 2 {
		t.Fatalf("ProbeDevicesFilter(v3) = %+v, err=%v", v3Devs, err)
	}

	fd, caps, err := DiscoverDeviceABI(tr, "", ABIV1, ChipH13)
	if err != nil || caps.ABIVersion != ABIV1 || caps.ChipFamily != ChipH13 || caps.Path != "/dev/accel/accel1" {
		t.Fatalf("DiscoverDeviceABI(v1, H13) = (%d, %+v, %v)", fd, caps, err)
	}
	_ = tr.Close(fd)
}

func TestStrictABIv3SingleOutputValidation(t *testing.T) {
	tr := NewMockTransport(map[string]MockDeviceSpec{
		"/dev/accel/accel0": {ABIVersion: ABIV3, ChipFamily: ChipH17},
	}, nil)

	fd, caps, err := DiscoverDevice(tr, "", ChipH17)
	if err != nil {
		t.Fatalf("DiscoverDevice: %v", err)
	}
	defer tr.Close(fd)

	// ABI v3 strictly requires exactly 1 HWX output surface; 2 output surfaces must be rejected.
	loaded := LoadedProgram{
		SurfaceCount:      3,
		SurfaceSizes:      []uint64{64, 64, 64},
		SurfaceDirections: []uint32{1, 2, 2},
	}
	tr.openFDs[fd].loaded = &loaded
	tr.openFDs[fd].surfaces = [][]byte{
		make([]byte, PageSize16K),
		make([]byte, PageSize16K),
		make([]byte, PageSize16K),
	}

	inData := make([]byte, 64)
	if _, _, err := ExecuteProgram(tr, fd, caps, loaded, [][]byte{inData}, ExecOptions{Runs: 1}); err == nil {
		t.Fatalf("expected ExecuteProgram to reject 2 output surfaces under strict ABI v3")
	}
}

type surfaceTransport struct {
	*MockTransport
	caps              GetCapsExtArgs
	reply             H16LoadExtArgs
	flags             uint32
	queries, extended int
}

func (m *surfaceTransport) GetCapsExt(int) (GetCapsExtArgs, error) {
	m.queries++
	return m.caps, nil
}

func (m *surfaceTransport) H16LoadExtended(fd int, hwx []byte, sections loadSections, flags uint32) (H16LoadExtArgs, error) {
	m.extended++
	m.flags = flags
	for i, s := range sections {
		if s.Kind != uint32(i+1) || len(s.Data) == 0 {
			return H16LoadExtArgs{}, syscall.EINVAL
		}
	}
	return m.reply, nil
}

func surfaceFixture(t *testing.T, n, output int) (*surfaceTransport, []byte, map[uint32][]byte) {
	t.Helper()
	tr := &surfaceTransport{
		MockTransport: NewMockTransport(map[string]MockDeviceSpec{"ane": {ABIVersion: ABIV3, ChipFamily: ChipH17}}, nil),
		caps:          GetCapsExtArgs{Size: 40, ABIVersion: ABIV3, ChipFamily: ChipH17, H16MaxSurfaces: 16, H16MaxOutputs: 1},
		reply:         H16LoadExtArgs{SurfaceCount: uint32(n)},
	}
	surfs := make([]syntheticSurface, n)
	for i := range surfs {
		s := syntheticSurface{1, uint64(64 * (i + 1))}
		if i == output {
			s.dir = 2
		}
		surfs[i] = s
		if i < 4 {
			tr.reply.SurfaceSize[i], tr.reply.SurfaceDirection[i] = s.size, s.dir
		} else {
			tr.reply.ExtSurfaceSize[i-4], tr.reply.ExtSurfaceDirection[i-4] = s.size, s.dir
		}
	}
	hwx := buildSyntheticHWX(ChipH17, surfs)
	secs, err := BuildSectionsFromHWX(hwx)
	if err != nil {
		t.Fatal(err)
	}
	return tr, hwx, secs
}

func TestSingleOutputLoadWireAndOrder(t *testing.T) {
	if ioctlH16LoadSurfaces != 0xc0e86447 || unsafe.Offsetof(H16LoadExtArgs{}.ExtSurfaceSize) != 88 || unsafe.Offsetof(H16LoadExtArgs{}.ExtSurfaceDirection) != 184 {
		t.Fatal("minor 3 LOAD layout changed")
	}
	for _, tc := range []struct{ n, out int }{{2, 1}, {3, 0}, {4, 3}, {5, 4}, {16, 3}} {
		tr, hwx, secs := surfaceFixture(t, tc.n, tc.out)
		fd, err := tr.Open("ane")
		if err != nil {
			t.Fatal(err)
		}
		got, err := LoadProgram(tr, fd, hwx, secs)
		tr.Close(fd)
		if err != nil || got.SurfaceCount != tc.n {
			t.Fatalf("%d surfaces: %+v, %v", tc.n, got, err)
		}
		if tc.n <= 4 {
			if tr.LoadCalls != 1 || tr.extended != 0 || tr.queries != 0 || tr.flags != 0 {
				t.Fatal("legacy wire changed")
			}
		} else if tr.LoadCalls != 0 || tr.extended != 1 || tr.queries != 1 || tr.flags != 1 {
			t.Fatal("expected one negotiated LOAD_SURFACES")
		}
		next := uint32(5)
		for i := 0; i < tc.n; i++ {
			id, dir := next, uint32(1)
			if i == tc.out {
				id, dir = 4, 2
			} else {
				next++
			}
			if got.SurfaceSizes[i] != uint64(64*(i+1)) || got.SurfaceDirections[i] != dir {
				t.Fatalf("surface %d: %+v", i, got)
			}
			u32 := binary.LittleEndian.Uint32
			if u32(secs[SectionGeneric][0x20c+0x30*i:]) != id || u32(secs[SectionOperation][0x10+8*i:]) != uint32(i) || u32(secs[SectionOperation][0x14+8*i:]) != id {
				t.Fatalf("surface %d missing ID %d or BAR binding", i, id)
			}
		}
	}
}

func TestExtendedLoadLimits(t *testing.T) {
	for _, tc := range []struct{ size, surfaces, outputs uint32 }{{39, 16, 1}, {40, 4, 1}, {48, 16, 0}} {
		tr, hwx, secs := surfaceFixture(t, 5, 4)
		tr.caps.Size, tr.caps.H16MaxSurfaces, tr.caps.H16MaxOutputs = tc.size, tc.surfaces, tc.outputs
		if _, err := LoadProgram(tr, 0, hwx, secs); err == nil || !strings.Contains(err.Error(), "GET_CAPS") || tr.LoadCalls+tr.extended != 0 {
			t.Fatalf("caps %+v: %v", tc, err)
		}
	}
	s := make([]syntheticSurface, 17)
	for i := range s {
		s[i] = syntheticSurface{1, 64}
	}
	s[0].dir = 2
	if _, err := BuildSectionsFromHWX(buildSyntheticHWX(ChipH17, s)); err == nil {
		t.Fatal("accepted 17 surfaces")
	}
	// The engine must match the program and report room for it, whichever it is.
	for _, tc := range []struct {
		chip, surfaces uint32
		ok             bool
	}{{ChipH16, 4, false}, {ChipH17, 16, false}, {ChipH16, 16, true}} {
		tr, _, _ := surfaceFixture(t, 5, 0)
		tr.caps.ChipFamily, tr.caps.H16MaxSurfaces = tc.chip, tc.surfaces
		for i := range s[:5] {
			s[i].size = uint64(64 * (i + 1))
		}
		hwx := buildSyntheticHWX(ChipH16, s[:5])
		secs, err := BuildSectionsFromHWX(hwx)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := LoadProgram(tr, 0, hwx, secs); (err == nil) != tc.ok || tr.LoadCalls != 0 || (tr.extended == 1) != tc.ok {
			t.Fatalf("H16 program, caps %+v: %v", tc, err)
		}
	}
	s[4].dir = 2
	if _, err := BuildSectionsFromHWX(buildSyntheticHWX(ChipH17, s[:5])); err == nil {
		t.Fatal("accepted two outputs")
	}
}

func TestExtendedLoadRejectsBadReplyAndUnsupportedPaths(t *testing.T) {
	tr, hwx, secs := surfaceFixture(t, 5, 4)
	for _, edit := range []func(*H16LoadExtArgs){
		func(a *H16LoadExtArgs) { a.SurfaceCount = 4 },
		func(a *H16LoadExtArgs) { a.SurfaceCount = 17 },
		func(a *H16LoadExtArgs) { a.ExtSurfaceSize[0] = 0 },
		func(a *H16LoadExtArgs) { a.ExtSurfaceDirection[0] = 1 },
	} {
		bad := *tr
		edit(&bad.reply)
		if _, err := LoadProgram(&bad, 0, hwx, secs); err == nil {
			t.Fatal("accepted invalid extended reply")
		}
	}
	if _, err := loadProgramExternal(tr, 0, hwx, secs, make([]int32, 5)); err == nil || !strings.Contains(err.Error(), "external") {
		t.Fatalf("external: %v", err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "stage.hwx"), hwx, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadDAGChainAssets(&ChainManifest{BaseDir: dir, Stages: []ChainStageSpec{{HWX: "stage.hwx"}}}); err == nil || !strings.Contains(err.Error(), "chain") {
		t.Fatalf("chain: %v", err)
	}
}

func TestScratchIsNotASurface(t *testing.T) {
	for _, n := range []int{4, 5, 16} {
		s := make([]syntheticSurface, n+1)
		for i := range s {
			s[i] = syntheticSurface{1, 64}
		}
		s[0].dir = 2
		hwx := buildSyntheticHWX(ChipH17, s)
		// Reuse the last synthetic segment and its BAR as __DATA,__bss.
		off := bytes.LastIndex(hwx, []byte("__FVMLIB")) - 8
		copy(hwx[off+8:], "__DATA\x00")
		copy(hwx[off+72:], "__bss\x00")
		secs, err := BuildSectionsFromHWX(hwx)
		if err != nil {
			t.Fatal(err)
		}
		layouts, err := extendedLayouts(hwx, secs)
		if err != nil || (n == 4 && layouts != nil) || (n > 4 && len(layouts) != n) {
			t.Fatalf("%d surfaces + scratch: %d layouts, %v", n, len(layouts), err)
		}
		want := uint32(4 + n)
		if binary.LittleEndian.Uint32(secs[SectionGeneric][0x20c+0x30*n:]) != want || binary.LittleEndian.Uint32(secs[SectionOperation][0x14+8*n:]) != want {
			t.Fatalf("scratch ID should be %d", want)
		}
	}
}

func TestExtendedExecBuffers(t *testing.T) {
	tr, hwx, secs := surfaceFixture(t, 16, 3)
	fd, err := tr.Open("ane")
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close(fd)
	l, err := LoadProgram(tr, fd, hwx, secs)
	if err != nil {
		t.Fatal(err)
	}
	st := tr.openFDs[fd]
	st.loaded = &l
	for range l.SurfaceSizes {
		st.surfaces = append(st.surfaces, make([]byte, PageSize16K))
	}
	tr.ComputeFn = func(inputs [][]byte, call int) []byte {
		if len(inputs) != 15 || len(inputs[14]) != 1024 {
			t.Fatal("missing last input")
		}
		return inputs[14]
	}
	for _, inPlace := range []bool{false, true} {
		if _, _, err := ExecuteProgram(tr, fd, DeviceCaps{}, l, nil, ExecOptions{Runs: 1, InPlace: inPlace}); err != nil {
			t.Fatal(err)
		}
	}
}

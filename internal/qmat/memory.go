package qmat

import (
	"fmt"

	"github.com/pplmx/orbix/internal/cuda"
)

// deviceMemoryHeadroom is the margin the load preflight keeps free beyond the estimate. Prefill
// and batched decode grow their scratch buffers after load; refusing a configuration whose
// estimate fills the device exactly turns a later allocation into an obvious load error instead
// of a mid-request failure.
const deviceMemoryHeadroom = 64 << 20

// DeviceMemoryUse is one device rank's estimated load-time device memory: uploaded weights plus
// the device-attention K/V caches and scratch. Every mode computes it before uploading so a rank
// that cannot fit is refused with required and free MiB instead of an allocator error partway
// through a load.
type DeviceMemoryUse struct {
	Weights uint64
	KV      uint64
	Scratch uint64
}

// Add returns the sum of two estimates.
func (u DeviceMemoryUse) Add(other DeviceMemoryUse) DeviceMemoryUse {
	u.Weights += other.Weights
	u.KV += other.KV
	u.Scratch += other.Scratch
	return u
}

// Total is the device bytes the estimate charges before the runtime headroom.
func (u DeviceMemoryUse) Total() uint64 {
	return u.Weights + u.KV + u.Scratch
}

// memoryShortfall is the refusal produced by DeviceMemoryUse.Shortfall. Its Error text starts
// with the requirement so a caller can prepend the mode, rank and device.
type memoryShortfall struct {
	need, weights, kv, scratch, free, total uint64
}

func (e *memoryShortfall) Error() string {
	return fmt.Sprintf("needs %d MiB (weights %d MiB, attention KV %d MiB, attention scratch %d MiB, %d MiB headroom) "+
		"but only %d MiB of %d MiB is free",
		e.need>>20, e.weights>>20, e.kv>>20, e.scratch>>20, deviceMemoryHeadroom>>20,
		e.free>>20, e.total>>20)
}

// Shortfall reports whether free memory can hold the estimate plus the runtime headroom. It
// returns nil when it can and an error naming required, component and free MiB when it cannot.
func (u DeviceMemoryUse) Shortfall(free, total uint64) error {
	if u.Total() == 0 {
		return nil
	}
	need := u.Total() + deviceMemoryHeadroom
	if free >= need {
		return nil
	}
	return &memoryShortfall{need: need, weights: u.Weights, kv: u.KV, scratch: u.Scratch, free: free, total: total}
}

// ProbeDeviceMemory opens a short-lived explicit context on device and returns its free and
// total memory. A load preflight calls it before opening the workers that upload weights, so an
// undersized device is refused before any rank is initialized. A caller treats an error as
// "cannot check" and lets the load attempt report the real failure.
func ProbeDeviceMemory(device int) (free, total uint64, err error) {
	ctx, err := cuda.Open(device)
	if err != nil {
		return 0, 0, err
	}
	free, total, err = ctx.MemInfo()
	closeErr := ctx.Close()
	if err != nil {
		return 0, 0, err
	}
	if closeErr != nil {
		return 0, 0, fmt.Errorf("qmat: close memory probe context: %w", closeErr)
	}
	return free, total, nil
}

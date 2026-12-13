package server

import (
	"net/http"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/engine"
)

// TestGPUMetricsSeries checks the exposition shape and values for two ranks, including the
// device-nanoseconds-to-milliseconds conversion and one HELP/TYPE pair per family.
func TestGPUMetricsSeries(t *testing.T) {
	var b metricsBuilder
	b.gpuSeries([]engine.GPURankStats{
		{Device: 4, Matrices: 3, WeightBytes: 1000, FastMatrices: 7, FastWeightBytes: 2000,
			Calls: 11, Launches: 13, Rows: 17, DeviceNanos: 2_500_000},
		{Device: 5, Matrices: 4, WeightBytes: 3000, FastMatrices: 8, FastWeightBytes: 4000,
			Calls: 19, Launches: 23, Rows: 29, DeviceNanos: 5_000_000},
	})
	out := b.buf.String()
	for _, want := range []string{
		`orbix_gpu_matrices{rank="0"} 3`,
		`orbix_gpu_matrices{rank="1"} 4`,
		`orbix_gpu_fast_matrices{rank="1"} 8`,
		`orbix_gpu_weight_bytes{rank="0"} 1000`,
		`orbix_gpu_fast_weight_bytes{rank="1"} 4000`,
		`orbix_gpu_calls_total{rank="0"} 11`,
		`orbix_gpu_kernels_total{rank="1"} 23`,
		`orbix_gpu_rows_total{rank="1"} 29`,
		`orbix_gpu_device_ms_total{rank="0"} 2.5`,
		`orbix_gpu_device_ms_total{rank="1"} 5`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("GPU exposition missing %q:\n%s", want, out)
		}
	}
	for _, name := range []string{"gpu_matrices", "gpu_calls_total", "gpu_device_ms_total"} {
		help := "# HELP orbix_" + name + " "
		if strings.Count(out, help) != 1 {
			t.Errorf("%s emitted %d HELP lines, want 1", name, strings.Count(out, help))
		}
	}
}

// TestMetricsNoGPU checks that a CPU server's scrape is still complete and simply omits the GPU
// families rather than panicking or inventing zeroes.
func TestMetricsNoGPU(t *testing.T) {
	srv, _ := newTestServer(t)
	h := srv.Handler()
	resp := get(t, h, "/metrics")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	body := readBody(t, resp)
	if strings.Contains(body, "orbix_gpu_") {
		t.Fatalf("CPU server exported a GPU family:\n%s", body)
	}
	if !strings.Contains(body, "# HELP orbix_requests_submitted_total ") {
		t.Fatalf("CPU metrics exposition is incomplete:\n%s", body)
	}
}

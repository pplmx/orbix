package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/pplmx/orbix/internal/cublas"
	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/nccl"
)

// cmdGPUInfo implements "orbix gpu-info".
//
// It reports what the driver advertises plus whether the optional cuBLAS/NCCL images load. That
// is the same preflight the GPU flags need: a driver without cublas passes gpu-info's device
// section but cannot run --gpu-fast, and a TP/DCP deployment also needs NCCL.
//
// The error is returned rather than printed because the three cases already carry their own
// sentences: ErrUnsupported names the platform, a dlopen failure names libcuda, and a zero
// device count says so. Replacing them with "gpu-info: unavailable" would erase the difference.
func cmdGPUInfo(args []string) error {
	fs := flag.NewFlagSet("gpu-info", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	asJSON := fs.Bool("json", false, "print the driver version and device list as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("gpu-info: unexpected arguments %q", fs.Args())
	}
	version, err := cuda.DriverVersion()
	if err != nil {
		return err
	}
	devices, err := cuda.Devices()
	if err != nil {
		return err
	}

	if *asJSON {
		type deviceReport struct {
			Index             int    `json:"index"`
			Name              string `json:"name"`
			MemoryBytes       uint64 `json:"memory_bytes"`
			ComputeCapability string `json:"compute_capability"`
		}
		report := struct {
			DriverVersion string         `json:"driver_version"`
			Devices       []deviceReport `json:"devices"`
			Libraries     struct {
				CUBLAS bool `json:"cublas"`
				NCCL   bool `json:"nccl"`
			} `json:"libraries"`
		}{
			DriverVersion: driverVersionString(version),
			Devices:       make([]deviceReport, 0, len(devices)),
		}
		report.Libraries.CUBLAS = cublas.Available()
		report.Libraries.NCCL = nccl.Available()
		for _, d := range devices {
			major, minor := d.ComputeCapability()
			report.Devices = append(report.Devices, deviceReport{
				Index:             d.Index(),
				Name:              d.Name(),
				MemoryBytes:       d.TotalMem(),
				ComputeCapability: fmt.Sprintf("%d.%d", major, minor),
			})
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}

	fmt.Printf("CUDA driver %s\n", driverVersionString(version))
	fmt.Printf("devices: %d\n", len(devices))
	fmt.Printf("libraries: cublas=%s nccl=%s\n", availability(cublas.Available()), availability(nccl.Available()))
	for _, d := range devices {
		major, minor := d.ComputeCapability()
		fmt.Printf("  %d  %s  %d MiB  compute %d.%d\n",
			d.Index(), d.Name(), d.TotalMem()>>20, major, minor)
	}
	return nil
}

func availability(ok bool) string {
	if ok {
		return "available"
	}
	return "unavailable"
}

// driverVersionString renders the encoding cuDriverGetVersion returns, where 13020 is 13.2.
func driverVersionString(version int) string {
	return fmt.Sprintf("%d.%d", version/1000, (version%1000)/10)
}

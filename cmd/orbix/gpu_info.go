package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/pplmx/orbix/internal/cuda"
)

// cmdGPUInfo implements "orbix gpu-info".
//
// It reports what the driver advertises, not what the engine uses: no inference path in orbix
// runs on the GPU today. The command exists so an operator can tell "no driver", "driver but
// no device" and "device visible" apart without nvidia-smi, and so the binding has a caller
// outside its tests.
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
		}{
			DriverVersion: driverVersionString(version),
			Devices:       make([]deviceReport, 0, len(devices)),
		}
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
	for _, d := range devices {
		major, minor := d.ComputeCapability()
		fmt.Printf("  %d  %s  %d MiB  compute %d.%d\n",
			d.Index(), d.Name(), d.TotalMem()>>20, major, minor)
	}
	return nil
}

// driverVersionString renders the encoding cuDriverGetVersion returns, where 13020 is 13.2.
func driverVersionString(version int) string {
	return fmt.Sprintf("%d.%d", version/1000, (version%1000)/10)
}

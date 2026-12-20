package main

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

// GPU is one row of nvidia-smi's CSV output. Memory and Utilization are in the raw units
// nvidia-smi prints with nounits: MiB and percent.
type GPU struct {
	Index       int    `json:"index"`
	Name        string `json:"name"`
	MemoryUsed  int    `json:"memory_used_mib"`
	MemoryTotal int    `json:"memory_total_mib"`
	Utilization int    `json:"utilization"`
}

// Environment is the machine state a measurement is only comparable within. Hardware and load
// move the numbers more than most code changes do, so every record stores them next to the
// command.
type Environment struct {
	Time         string            `json:"time"`
	Hostname     string            `json:"hostname,omitempty"`
	GoVersion    string            `json:"go_version,omitempty"`
	GOOS         string            `json:"goos"`
	GOARCH       string            `json:"goarch"`
	NumCPU       int               `json:"num_cpu"`
	LoadAverage  []float64         `json:"load_average,omitempty"`
	GitCommit    string            `json:"git_commit,omitempty"`
	GitBranch    string            `json:"git_branch,omitempty"`
	GitDirty     bool              `json:"git_dirty"`
	Env          map[string]string `json:"env,omitempty"`
	GPUAvailable bool              `json:"gpu_available"`
	GPUError     string            `json:"gpu_error,omitempty"`
	GPUs         []GPU             `json:"gpus,omitempty"`
	Models       []ModelFile       `json:"models,omitempty"`
}

// ModelFile records the checkpoint an experiment ran against. The path is never committed; the
// name, size and SHA-256 are what make two runs comparable.
type ModelFile struct {
	Env  string `json:"env"`
	Path string `json:"path"`
	Size int64  `json:"size_bytes"`
	Hash string `json:"sha256,omitempty"`
}

// ModelEnvVars are the checkpoint selectors the tests and CLI read.
var ModelEnvVars = []string{"MODEL", "ORBIX_MODEL", "ORBIX_EP_MODEL"}

// TrackedEnvVars is the allowlist of environment variables copied into records. No credentials
// are ever read: the allowlist exists so a stray token in the environment cannot end up in a
// ledger file.
var TrackedEnvVars = []string{
	"MODEL", "ORBIX_MODEL", "ORBIX_CUDA_DEVICE", "ORBIX_PP_DEVICES", "ORBIX_EP_MODEL",
	"ORBIX_EP_RANKS", "ORBIX_CUDA_LIB_DIR", "ORBIX_CUBLAS_LIB", "ORBIX_NCCL_LIB",
	"ORBIX_BENCH_BATCH", "ORBIX_BENCH_WORKERS", "ORBIX_TP_PROFILE", "ORBIX_PREFILL_PROFILE",
	"CGO_ENABLED", "CUDA_VISIBLE_DEVICES",
}

// ProbeGpus runs nvidia-smi. A host without the tool or driver is not an error for preflight:
// the record says GPUAvailable=false and carries the reason.
func ProbeGpus(ctx context.Context) ([]GPU, error) {
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "nvidia-smi",
		"--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
		"--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("nvidia-smi: %w", err)
	}
	var gpus []GPU
	sc := bufio.NewScanner(strings.NewReader(string(out)))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		if len(parts) != 5 {
			return nil, fmt.Errorf("nvidia-smi: unexpected row %q", line)
		}
		index, err := strconv.Atoi(strings.TrimSpace(parts[0]))
		if err != nil {
			return nil, fmt.Errorf("nvidia-smi: bad index in %q: %w", line, err)
		}
		used, err := strconv.Atoi(strings.TrimSpace(parts[2]))
		if err != nil {
			return nil, fmt.Errorf("nvidia-smi: bad memory.used in %q: %w", line, err)
		}
		total, err := strconv.Atoi(strings.TrimSpace(parts[3]))
		if err != nil {
			return nil, fmt.Errorf("nvidia-smi: bad memory.total in %q: %w", line, err)
		}
		util, err := strconv.Atoi(strings.TrimSpace(parts[4]))
		if err != nil {
			return nil, fmt.Errorf("nvidia-smi: bad utilization in %q: %w", line, err)
		}
		gpus = append(gpus, GPU{
			Index:       index,
			Name:        strings.TrimSpace(parts[1]),
			MemoryUsed:  used,
			MemoryTotal: total,
			Utilization: util,
		})
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("nvidia-smi output: %w", err)
	}
	return gpus, nil
}

// ReadLoadAverage parses /proc/loadavg. Other platforms return nil.
func ReadLoadAverage() []float64 {
	data, err := os.ReadFile("/proc/loadavg")
	if err != nil {
		return nil
	}
	fields := strings.Fields(string(data))
	if len(fields) < 3 {
		return nil
	}
	out := make([]float64, 0, 3)
	for _, f := range fields[:3] {
		v, err := strconv.ParseFloat(f, 64)
		if err != nil {
			return nil
		}
		out = append(out, v)
	}
	return out
}

// git runs a read-only git command in dir and trims its output. A missing git or a non-repository
// directory yields an empty string, not an error: the ledger still records the run.
func git(dir string, args ...string) string {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "git", append([]string{"-C", dir}, args...)...)
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

// GitState returns the commit, branch and dirty flag of the repository containing dir.
func GitState(dir string) (commit, branch string, dirty bool) {
	commit = git(dir, "rev-parse", "HEAD")
	branch = git(dir, "rev-parse", "--abbrev-ref", "HEAD")
	dirty = git(dir, "status", "--porcelain") != ""
	return commit, branch, dirty
}

// ProbeModels stats and hashes the checkpoint selectors that are set. Hashing is only done for
// files that exist; a set-but-missing path is still recorded so a skip is explainable. values
// is the effective environment the run's command will see, which may include assignments from
// an explicit env wrapper that the rsi process itself did not inherit.
func ProbeModels(values map[string]string) []ModelFile {
	if values == nil {
		values = currentEnv()
	}
	var out []ModelFile
	for _, name := range ModelEnvVars {
		path := values[name]
		if path == "" {
			continue
		}
		m := ModelFile{Env: name, Path: path}
		if st, err := os.Stat(path); err == nil {
			m.Size = st.Size()
			if hash, err := fileSHA256(path); err == nil {
				m.Hash = hash
			}
		}
		out = append(out, m)
	}
	return out
}

func currentEnv() map[string]string {
	out := make(map[string]string)
	for _, name := range TrackedEnvVars {
		if v, ok := os.LookupEnv(name); ok && v != "" {
			out[name] = v
		}
	}
	return out
}

// CommandEnvAssignments returns the leading KEY=VALUE assignments of an `env` command, e.g.
// env CGO_ENABLED=0 MODEL=/path go test ... . This is how the documented RSI commands pass their
// settings, so the record must see them even though the rsi process does not inherit them.
// Non-env commands, env options, and trailing command arguments are ignored.
func CommandEnvAssignments(command []string) map[string]string {
	out := make(map[string]string)
	if len(command) == 0 || command[0] != "env" {
		return out
	}
	for _, arg := range command[1:] {
		if arg == "" || arg[0] == '-' || !strings.Contains(arg, "=") {
			break
		}
		name, value, _ := strings.Cut(arg, "=")
		if name == "" || strings.ContainsAny(name, " /") {
			break
		}
		out[name] = value
	}
	return out
}

// ProbeEnvironment collects everything a record keeps about the machine. modelHash is true for
// records that run inference; hashing a 400 MiB checkpoint is cheap enough at experiment time and
// too noisy on every run, so callers that only check load can pass false.
func ProbeEnvironment(ctx context.Context, dir string, withModels bool) Environment {
	env := Environment{
		Time:        time.Now().UTC().Format(time.RFC3339),
		GoVersion:   runtime.Version(),
		GOOS:        runtime.GOOS,
		GOARCH:      runtime.GOARCH,
		NumCPU:      runtime.NumCPU(),
		LoadAverage: ReadLoadAverage(),
	}
	if host, err := os.Hostname(); err == nil {
		env.Hostname = host
	}
	env.GitCommit, env.GitBranch, env.GitDirty = GitState(dir)
	env.Env = currentEnv()
	gpus, err := ProbeGpus(ctx)
	if err != nil {
		env.GPUError = err.Error()
	} else {
		env.GPUAvailable = true
		env.GPUs = gpus
	}
	if withModels {
		env.Models = ProbeModels(env.Env)
	}
	return env
}

// MergeCommandEnv overlays an env command's leading assignments onto a probed environment for
// the tracked variables, then refreshes the checkpoint fingerprints from the merged values. It
// returns the merged environment; env is not modified in place.
func MergeCommandEnv(env Environment, command []string) Environment {
	assignments := CommandEnvAssignments(command)
	if len(assignments) == 0 {
		return env
	}
	merged := make(map[string]string, len(env.Env)+len(assignments))
	for k, v := range env.Env {
		merged[k] = v
	}
	for name, value := range assignments {
		if _, tracked := trackedEnvSet()[name]; tracked {
			merged[name] = value
		}
	}
	env.Env = merged
	env.Models = ProbeModels(merged)
	return env
}

func trackedEnvSet() map[string]struct{} {
	out := make(map[string]struct{}, len(TrackedEnvVars))
	for _, name := range TrackedEnvVars {
		out[name] = struct{}{}
	}
	return out
}

// ParseDeviceList parses a comma-separated GPU index list such as "0,1,2". It trims spaces,
// drops duplicates while keeping first-seen order, and rejects empty, negative or non-numeric
// entries so a typo is an error rather than a subtly narrower check.
func ParseDeviceList(spec string) ([]int, error) {
	if strings.TrimSpace(spec) == "" {
		return nil, nil
	}
	seen := make(map[int]bool)
	var out []int
	for _, field := range strings.Split(spec, ",") {
		field = strings.TrimSpace(field)
		if field == "" {
			return nil, fmt.Errorf("empty GPU index in %q", spec)
		}
		index, err := strconv.Atoi(field)
		if err != nil || index < 0 {
			return nil, fmt.Errorf("bad GPU index %q in %q", field, spec)
		}
		if seen[index] {
			continue
		}
		seen[index] = true
		out = append(out, index)
	}
	return out, nil
}

// IdleDeviceError describes why the listed GPU indices are not all idle, or "" when they are.
// It names missing and busy indices with their memory and utilization so a wrong device list is
// distinguishable from a busy card.
func IdleDeviceError(gpus []GPU, indices []int) string {
	if len(indices) == 0 {
		return ""
	}
	byIndex := make(map[int]GPU, len(gpus))
	for _, g := range gpus {
		byIndex[g.Index] = g
	}
	var missing, busy []string
	for _, index := range indices {
		g, ok := byIndex[index]
		if !ok {
			missing = append(missing, strconv.Itoa(index))
			continue
		}
		if g.MemoryUsed == 0 && g.Utilization == 0 {
			continue
		}
		busy = append(busy, fmt.Sprintf("%d(%dMiB,%d%%)", g.Index, g.MemoryUsed, g.Utilization))
	}
	if len(missing) == 0 && len(busy) == 0 {
		return ""
	}
	var parts []string
	if len(missing) > 0 {
		parts = append(parts, "missing "+strings.Join(missing, " "))
	}
	if len(busy) > 0 {
		parts = append(parts, "busy "+strings.Join(busy, " "))
	}
	return fmt.Sprintf("required GPU(s) %s not idle: %s", formatDeviceList(indices), strings.Join(parts, "; "))
}

func formatDeviceList(indices []int) string {
	parts := make([]string, len(indices))
	for i, index := range indices {
		parts[i] = strconv.Itoa(index)
	}
	return strings.Join(parts, ",")
}

// IdleGPUError describes why the host does not have n idle cards, or "" when it does. A card is
// idle only when no process holds memory and the utilization sample is zero.
func IdleGPUError(gpus []GPU, need int) string {
	var busy []string
	for _, g := range gpus {
		if g.MemoryUsed == 0 && g.Utilization == 0 {
			continue
		}
		busy = append(busy, fmt.Sprintf("%d(%dMiB,%d%%)", g.Index, g.MemoryUsed, g.Utilization))
	}
	idle := len(gpus) - len(busy)
	if idle < need {
		return fmt.Sprintf("need %d idle GPU(s), have %d of %d (busy: %s)",
			need, idle, len(gpus), strings.Join(busy, " "))
	}
	return ""
}

// OutputDir resolves the ledger directory relative to the working directory and creates it.
func ensureDir(path string) error {
	if err := os.MkdirAll(path, 0o755); err != nil {
		return fmt.Errorf("rsi: create %s: %w", path, err)
	}
	return nil
}

// AbsLedger resolves the ledger path and makes it absolute so log paths stored in records are
// readable from anywhere.
func AbsLedger(dir string) (string, error) {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return "", fmt.Errorf("rsi: resolve ledger %q: %w", dir, err)
	}
	if err := ensureDir(abs); err != nil {
		return "", err
	}
	return abs, nil
}

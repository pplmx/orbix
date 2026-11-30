package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestCIJobsThatRunTheSuiteFetchTagsAndHistory checks that every workflow job which runs the Go
// test suite clones with fetch-depth 0.
//
// Two guards in that suite read the checkout's git data rather than the working tree:
// TestReviewedCommitsExist runs `git cat-file` on every hash a document cites, and the tag guards
// read `git tag`. actions/checkout defaults to a depth-1 clone with no tags, so both fail on the
// runner while passing on a developer machine, which has both.
//
// That is what happened: CI was red from 2026-11-28 to 2026-11-30 for this reason alone, across
// five runs, while every local `just check` in between was green. Nothing compared the two
// conditions, so nothing could point at the difference.
//
// The rule: a job that runs the suite must fetch what the suite reads. Jobs that do not run it
// keep the cheap clone.
//
// The workflow is read with regular expressions rather than a YAML decoder, the same way
// TestArchitectureReviewCIJobCountMatchesTheWorkflow counts jobs: this module has no dependencies,
// and adding one for a test would outweigh what the test buys.
func TestCIJobsThatRunTheSuiteFetchTagsAndHistory(t *testing.T) {
	root := repoRoot(t)
	files, err := filepath.Glob(filepath.Join(root, ".github", "workflows", "*.yml"))
	if err != nil {
		t.Fatalf("globbing workflows: %v", err)
	}
	if len(files) == 0 {
		t.Fatal("no workflow files found; this check would pass by looking at nothing")
	}

	sawJob, sawSuite := 0, 0
	for _, path := range files {
		raw, err := os.ReadFile(filepath.Clean(path))
		if err != nil {
			t.Fatalf("reading %s: %v", path, err)
		}
		jobs := splitWorkflowJobs(string(raw))
		if len(jobs) == 0 {
			t.Fatalf("%s: parsed no jobs; the shape of the file changed", filepath.Base(path))
		}
		for _, job := range jobs {
			sawJob++
			if !jobRunsSuite(job.body) {
				continue
			}
			sawSuite++
			if jobFetchesFullHistory(job.body) {
				continue
			}
			t.Errorf("%s: job %q runs the test suite but its checkout does not set "+
				"fetch-depth: 0; TestReviewedCommitsExist and the tag guards then fail on the "+
				"runner while passing locally, which is how CI stayed red for three days",
				filepath.Base(path), job.id)
		}
	}
	if sawSuite == 0 {
		t.Fatal("found no job that runs the suite; the recipe names changed and this check no " +
			"longer recognises them")
	}
	if sawJob < 8 {
		t.Fatalf("parsed %d jobs across the workflows, too few to be the real CI", sawJob)
	}
}

// ciJob is one job entry of a workflow file: its id and the text of its block.
type ciJob struct {
	id   string
	body string
}

// workflowJobHeader matches a job key, which GitHub Actions writes at two spaces of indentation.
var workflowJobHeader = regexp.MustCompile(`(?m)^  ([a-zA-Z][a-zA-Z0-9-]*):\s*$`)

// splitWorkflowJobs cuts a workflow into its jobs.
func splitWorkflowJobs(workflow string) []ciJob {
	idx := workflowJobHeader.FindAllStringSubmatchIndex(workflow, -1)
	if len(idx) == 0 {
		return nil
	}
	out := make([]ciJob, 0, len(idx))
	for i, m := range idx {
		end := len(workflow)
		if i+1 < len(idx) {
			end = idx[i+1][0]
		}
		out = append(out, ciJob{
			id:   workflow[m[2]:m[3]],
			body: workflow[m[1]:end],
		})
	}
	return out
}

// suiteRun matches the commands that reach `go test`: `just check` ends in a test run, `just
// test-race` and `just isolate` are the suite again, and `just test` is it directly.
var suiteRun = regexp.MustCompile(`\b(just\s+(check|test|test-race|isolate)\b|go\s+test\b)`)

// runLine matches a step's `run:` value, with or without a block scalar.
var runLine = regexp.MustCompile(`(?m)^\s+run:\s*(.*)$`)

// jobRunsSuite reports whether any step of the job invokes the suite.
func jobRunsSuite(body string) bool {
	for _, m := range runLine.FindAllStringSubmatch(body, -1) {
		if suiteRun.MatchString(m[1]) {
			return true
		}
	}
	return false
}

// jobFetchesFullHistory reports whether the job's checkout step asks for the full history.
func jobFetchesFullHistory(body string) bool {
	if !strings.Contains(body, "actions/checkout") {
		return false
	}
	return regexp.MustCompile(`(?m)^\s+fetch-depth:\s*0\s*$`).MatchString(body)
}

// TestCIJobsThatRunTheSuiteAreTheOnesThatFetchHistory states the reverse direction of the check
// above, so the list cannot grow silently on the other side.
//
// A job that fetches full history but never runs the suite is not a defect -- `commits` reads the
// range it is asked to check -- but a new job that runs the suite and is missed by the rule above
// would be. This test names the jobs that fetch, so adding one is a visible edit rather than a
// quiet copy of the block.
func TestCIJobsThatRunTheSuiteAreTheOnesThatFetchHistory(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, ".github", "workflows", "ci.yml"))
	if err != nil {
		t.Fatalf("reading ci.yml: %v", err)
	}

	var fetching []string
	for _, job := range splitWorkflowJobs(string(raw)) {
		if jobFetchesFullHistory(job.body) {
			fetching = append(fetching, job.id)
		}
	}
	slices.Sort(fetching)
	if len(fetching) == 0 {
		t.Fatal("no job fetches full history; the workflow shape changed and this check " +
			"no longer reads it")
	}

	// The jobs below fetch because the guards they run need tags and older commits.
	want := []string{"check", "commits", "isolate", "race", "test-darwin"}
	if !slices.Equal(fetching, want) {
		t.Errorf("the jobs fetching full history are %v; this test records %v. If a job started "+
			"or stopped needing git history, update the list here and the reason beside it",
			fetching, want)
	}
}

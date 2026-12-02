package server

import (
	"bufio"
	"context"
	"fmt"
	"net"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/pplmx/orbix/internal/engine"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/tokenize"
)

// TestTCPResetStopsGeneration covers what the comment in streamResponse claims and nothing tested:
// that a client which resets the connection mid-stream stops the engine.
//
// The claim is easy to state and hard to test, because it depends on the request context rather
// than on any error the handler sees: a flush error is deliberately not checked, and the reasoning
// is that the context notices first. What has been tested until now is the other half -- a
// ResponseWriter whose Write fails, with a hand-built channel standing in for the engine -- which
// says the handler returns and says nothing about whether the model stops.
//
// This runs the real thing over a real socket, because the property is about TCP: SetLinger(0)
// makes Close send RST rather than FIN, which is what distinguishes "the client is gone" from "the
// client has stopped writing but is still reading". An earlier attempt over http.Post measured
// nothing because a plain close left generation running to its full budget.
//
// It used to be gated on MODEL, with the fixture described as too fast for a reset to land
// mid-stream. That was wrong, and so was the shape it was replaced with. On the default fixture --
// two 32-wide layers over a 64-position window -- the whole 40-token budget finishes before the
// client has read two SSE chunks whenever the reading goroutine is scheduled late, so the counters
// snapshotted after those two chunks showed a finished request and no cancellation to measure:
//
//	2 chunks read, then 0 of a 40-token budget generated after the reset
//
// That ran 10 of 10 times under GOMAXPROCS=1 and 0 of 10 at GOMAXPROCS>=2, which is a defect in the
// test rather than in the engine: it measured the reply's race against the reader, and the reset
// only ever landed after the sequence had already ended at its length limit. The socket buffer
// holds the entire reply, so nothing about the client's timing reaches the engine at all.
//
// The fixture below is scaled up for that reason alone -- four 256-wide layers over 512 positions,
// with NoEOS so generation cannot stop on its own. A budget of 400 then leaves the sequence running
// when the reset arrives, which is what the test needs to observe. Measured at GOMAXPROCS=1: the
// snapshot taken after two chunks shows active=1 and no finish recorded, and the run ends with
// FinishCancel 15 to 17 tokens later. With the cancellation removed -- Cancel: nil instead of
// r.Context().Done() -- all three runs end FinishAbandoned after generating 67 more tokens once the
// two-second abandonGrace expires, and the assertion below fails on the missing cancel.
//
// The cost is wall-clock: about 0.2s normally, 2.2s when the cancellation is broken and the grace
// has to expire. That is the price of a reset that lands while there is still something to stop.
func TestTCPResetStopsGeneration(t *testing.T) {
	path := os.Getenv("MODEL")
	if path == "" {
		path = gguftest.Model{
			NoEOS:      true,
			Layers:     4,
			Hidden:     256,
			ContextLen: 512,
		}.Write(t, t.TempDir())
	}
	gf, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	eng, err := engine.New(path, engine.Options{MaxActive: 1, BlockSize: 16, Blocks: 512})
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	cfg := eng.Model().Config()
	srv, err := New(eng, tok, Config{ModelName: cfg.Name, ContextLen: cfg.ContextLen})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	srv.StartPump(ctx)

	ts := httptest.NewUnstartedServer(srv.Handler())
	ts.Start()
	defer ts.Close()
	addr := ts.Listener.Addr().String()

	conn, err := net.Dial("tcp", addr)
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	const budget = 400
	body := fmt.Sprintf(`{"model":%q,"prompt":"The quick brown fox","max_tokens":%d,"stream":true}`,
		cfg.Name, budget)
	req := fmt.Sprintf("POST /v1/completions HTTP/1.1\r\nHost: %s\r\n"+
		"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", addr, len(body), body)
	if _, err := conn.Write([]byte(req)); err != nil {
		t.Fatalf("write request: %v", err)
	}

	// Read until the stream is genuinely running. A 404 or a refused request would satisfy a
	// single Read, so waiting for the SSE framing is what makes the reset land mid-stream.
	_ = conn.SetReadDeadline(time.Now().Add(90 * time.Second))
	br := bufio.NewReader(conn)
	chunks := 0
	for chunks < 2 {
		line, err := br.ReadString('\n')
		if err != nil {
			t.Fatalf("reading the stream after %d chunks: %v", chunks, err)
		}
		if strings.HasPrefix(line, "data: ") {
			chunks++
		}
	}

	beforeStats := eng.Stats()
	// The reset has to land while there is still something to stop, or the assertions below
	// describe a request that had already finished. That is not hypothetical: on the default
	// fixture the entire budget completed before these two chunks were read, and the test spent
	// its time reporting a cancellation that could never have happened. Asserting the state here
	// makes the fixture's size a checkable precondition instead of a comment, so shrinking it
	// again fails loudly at the place that depends on it.
	if beforeStats.Active == 0 {
		t.Fatalf("the sequence finished before the reset could land: %d of a %d-token budget "+
			"generated after two chunks, so this run says nothing about cancellation; the "+
			"fixture must be large enough that generation outlives the client's first reads",
			beforeStats.TokensGenerated, budget)
	}
	// RST rather than FIN: SetLinger(0) makes Close send a reset, which is what makes the server
	// notice. A plain close is indistinguishable from a client that is still reading.
	if tc, ok := conn.(*net.TCPConn); ok {
		if err := tc.SetLinger(0); err != nil {
			t.Fatalf("SetLinger: %v", err)
		}
	}
	if err := conn.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}

	deadline := time.Now().Add(90 * time.Second)
	for time.Now().Before(deadline) && eng.Stats().Active != 0 {
		time.Sleep(100 * time.Millisecond)
	}
	s := eng.Stats()
	ran := int64(s.TokensGenerated) - int64(beforeStats.TokensGenerated)
	cancels := s.FinishedByReason[engine.FinishCancel] - beforeStats.FinishedByReason[engine.FinishCancel]
	t.Logf("%d chunks read, then %d of a %d-token budget generated after the reset", chunks, ran, budget)

	if s.Active != 0 {
		t.Errorf("the engine still holds a request whose client sent RST")
	}
	// The reason the sequence ended, not how many tokens it managed first. Writing to a socket
	// that has been reset keeps succeeding until the peer's RST is processed, so the engine can
	// finish several batched rounds and count their tokens as delivered before the cancellation
	// reaches it. How many fit depends on the kernel's socket buffer and how fast the loopback
	// is: a bound of budget/4 passed on linux (2 tokens) and failed on darwin (26) for that
	// reason alone, and raising the bound to the whole budget does not work either.
	//
	// The counter separates the two cases without depending on timing: cancelled ends
	// FinishCancel, and a run that never cancelled ends at the length limit, on a stop token, or
	// abandoned once the event buffer fills and the two-second grace expires. Comparing reasons
	// rather than counts is what makes this independent of how fast the machine is.
	//
	// The counters are cumulative, so the comparison is against the snapshot taken before the
	// request: reading the absolute value lets a previous run in the same process answer for this
	// one, which is how this passed `just test` and failed `just isolate` (-count=2).
	if cancels == 0 {
		t.Errorf("the sequence did not end by cancellation after the client reset the connection "+
			"(%s, %d of a %d-token budget generated first); the request context did not cancel "+
			"it", endedBy(s, beforeStats), ran, budget)
	}
}

// endedBy names the finish reason this run recorded, for the message above. It reads the delta
// against the snapshot taken before the request, since the counters are cumulative.
//
// Every reason a reset run can reach is named, because the message is what tells the next reader
// whether the cancellation never arrived (length, stop) or arrived too late to be read. The
// abandoned case is the shape a broken Cancel wiring actually takes here: the reply fills the
// 64-slot event buffer, nothing drains it, and the two-second grace retires the sequence instead.
func endedBy(after, before engine.Stats) string {
	switch {
	case after.FinishedByReason[engine.FinishCancel] > before.FinishedByReason[engine.FinishCancel]:
		return "ended by cancellation"
	case after.FinishedByReason[engine.FinishLength] > before.FinishedByReason[engine.FinishLength]:
		return "ended at the length limit"
	case after.FinishedByReason[engine.FinishStop] > before.FinishedByReason[engine.FinishStop]:
		return "ended at a stop token"
	case after.FinishedByReason[engine.FinishAbandoned] > before.FinishedByReason[engine.FinishAbandoned]:
		return "was abandoned, so the cancellation never reached it"
	default:
		return "no finish reason recorded"
	}
}

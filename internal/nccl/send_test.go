package nccl

import "testing"

// TestSendRecvRejectsClosedComm covers the argument checks that run before any CUDA context is
// needed, so the bindings stay testable on a host without NCCL.
func TestSendRecvRejectsClosedComm(t *testing.T) {
	c := &Comm{}
	if err := c.Send(1, 1, 0, 0); err == nil {
		t.Fatal("Send accepted a closed communicator")
	}
	if err := c.Recv(1, 1, 0, 0); err == nil {
		t.Fatal("Recv accepted a closed communicator")
	}
}

func TestSendRecvAcceptSymbols(t *testing.T) {
	if !Available() {
		t.Skip("libnccl.so.2 is not available on this host")
	}
	// A nil handle fails before the driver call; reaching the handle check proves both symbols
	// resolved during load.
	c := &Comm{handle: 1}
	if err := c.Send(1, -1, 0, 0); err == nil {
		t.Fatal("Send accepted a negative count")
	}
	if err := c.Recv(1, 1, -1, 0); err == nil {
		t.Fatal("Recv accepted a negative peer")
	}
}

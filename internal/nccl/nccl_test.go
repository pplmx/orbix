package nccl

import "testing"

// TestGetUniqueID checks the binding loads and the library returns an id. It does not create a
// communicator: that needs one live CUDA context per rank and belongs to the TP integration test.
func TestGetUniqueID(t *testing.T) {
	if !Available() {
		t.Skip("libnccl.so.2 is not available on this host")
	}
	id, err := GetUniqueID()
	if err != nil {
		t.Fatalf("GetUniqueID: %v", err)
	}
	nonzero := false
	for _, b := range id {
		if b != 0 {
			nonzero = true
			break
		}
	}
	if !nonzero {
		t.Fatal("GetUniqueID returned an all-zero id")
	}
}

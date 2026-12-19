// Package parallel plans the non-overlapping shards used by the multi-GPU
// strategies.
//
// The package is deliberately separate from the inference engine: a plan is a
// pure function of the model geometry and the rank count, so it can be tested
// without opening a CUDA context or loading a checkpoint. EP uses PlanExperts
// for its expert shards and Route to group a layer's selected experts by owner
// rank; DCP uses PlanKVHeads for its q/KV head split and the PCP2 prototype uses
// PlanContext for its position split.
package parallel

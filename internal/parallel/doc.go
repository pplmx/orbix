// Package parallel plans the non-overlapping shards used by the multi-GPU
// strategies.
//
// The package is deliberately separate from the inference engine: a plan is a
// pure function of the model geometry and the rank count, so it can be tested
// without opening a CUDA context or loading a checkpoint. EP uses PlanExperts
// for its expert shards and DCP uses PlanKVHeads for its q/KV head split; the
// context planners are not used by the prefill PCP prototype.
package parallel

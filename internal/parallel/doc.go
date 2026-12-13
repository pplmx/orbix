// Package parallel plans the non-overlapping shards used by the multi-GPU
// strategies.
//
// The package is deliberately separate from the inference engine: a plan is a
// pure function of the model geometry and the rank count, so it can be tested
// without opening a CUDA context or loading a checkpoint. The engine currently
// uses PP and TP directly; the EP and context-parallel planners are the
// skeletons those paths will consume once a MoE or long-context checkpoint is
// available.
package parallel

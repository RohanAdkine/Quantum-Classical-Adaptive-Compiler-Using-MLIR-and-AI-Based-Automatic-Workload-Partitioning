# Step 9 — making "optimal execution target" provable (protocol; needs GPU hardware, not run here)

Why: the dataset profiles CPU, GPU and Quantum samples separately, so `execution_target` says where a benchmark
was profiled, not where it runs fastest. Until the same workload is timed on every device, call the output a
*recommended* target.

1. Pick workloads that exist on >=2 devices (matmul, FFT, sort, stencil, BFS on CPU+GPU; small circuits on a
   quantum simulator vs a classical statevector simulation on CPU/GPU for the quantum-suitable ones).
2. Same input sizes and seeds on every device; fix compiler flags (CPU -O2, GPU -O3 sm_xx), warm up 3 runs,
   measure >=30 runs, record median and std.
3. Count host<->device transfer time for GPU, and queue + transpile + execution time for QPU/simulator.
4. Define best_device = argmin(median time); if the best two are within 10% (or within the std) mark the sample
   `tie` and drop it from training/eval or treat both as acceptable.
5. Relabel the dataset with best_device, keep `workload` as the group key (NOT a feature), re-run
   Workload_Partitioning_ML_Colab_Hybrid_v2.ipynb, and compare group-CV accuracy to the current numbers.
6. Report the fraction of samples where the old (profiled-on) label equals best_device — that is the direct
   measure of how wrong the current labels are.

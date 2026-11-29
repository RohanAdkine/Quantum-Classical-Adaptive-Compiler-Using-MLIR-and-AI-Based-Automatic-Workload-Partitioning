// 1-D 3-point stencil repeated T times (regular, branch-free, memory-bound).
#ifndef N
#define N 4096
#endif
#ifndef T
#define T 100
#endif
static float in[N], out[N];
extern "C" void kernel() {
  for (int t = 0; t < T; t++)
    for (int i = 1; i < N - 1; i++) out[i] = 0.25f * in[i - 1] + 0.5f * in[i] + 0.25f * in[i + 1];
}

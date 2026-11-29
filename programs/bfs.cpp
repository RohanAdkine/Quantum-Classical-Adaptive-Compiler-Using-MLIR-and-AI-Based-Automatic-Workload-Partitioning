// BFS over a CSR graph: inner loop bounds come from memory (trip count NOT statically known).
#ifndef N
#define N 64
#endif
#ifndef E
#define E (N * 4)
#endif
static int rowptr[N + 1], col[E], dist[N], queue_[N];
extern "C" void kernel() {
  for (int i = 0; i < N; i++) dist[i] = -1;
  int head = 0, tail = 0;
  queue_[tail++] = 0; dist[0] = 0;
  while (head < tail) {
    int v = queue_[head++];
    for (int e = rowptr[v]; e < rowptr[v + 1]; e++) {
      int u = col[e];
      if (dist[u] < 0) { dist[u] = dist[v] + 1; queue_[tail++] = u; }
    }
  }
}

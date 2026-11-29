// Dense matrix multiply, C = A*B. Problem size N is a compile-time constant (-DN=...).
#ifndef N
#define N 64
#endif
static double A[N][N], B[N][N], C[N][N];
extern "C" void kernel() {
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      double s = 0.0;
      for (int k = 0; k < N; k++) s += A[i][k] * B[k][j];
      C[i][j] = s;
    }
}

// Insertion sort: data-dependent inner loop and branches (trip count NOT statically known).
#ifndef N
#define N 64
#endif
static int a[N];
extern "C" void kernel() {
  for (int i = 1; i < N; i++) {
    int key = a[i], j = i - 1;
    while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
    a[j + 1] = key;
  }
}

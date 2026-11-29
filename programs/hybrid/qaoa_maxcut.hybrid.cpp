// Hybrid QAOA MaxCut prototype: graph/angle preparation -> 4-qubit QAOA circuit -> cut evaluation.

// @region name=graph_prep device_hint=auto inputs=- outputs=angles:double[4]
static int adj[4][4];
for (int i = 0; i < 4; i++) {
  for (int j = 0; j < 4; j++) {
    adj[i][j] = (i != j) ? 1 : 0;
  }
}
int edge_sum = 0;
for (int i = 0; i < 4; i++) {
  for (int j = 0; j < 4; j++) {
    edge_sum += adj[i][j];
  }
}
angles[0] = 0.05 * (double)edge_sum;
angles[1] = 0.04 * (double)edge_sum;
angles[2] = 0.03 * (double)edge_sum;
angles[3] = 0.65;
// @endregion

// @region name=qaoa_circuit kind=qasm file=circuits/qaoa_4q.qasm inputs=angles:double[4] outputs=bit_counts:int[16]
// @endregion

// @region name=cut_eval device_hint=auto inputs=bit_counts:int[16] outputs=best_score:double[1]
double total = 0.0;
for (int b = 0; b < 16; b++) {
  int pop = ((b >> 0) & 1) + ((b >> 1) & 1) + ((b >> 2) & 1) + ((b >> 3) & 1);
  double cut_val = (double)(pop * (4 - pop));
  total += cut_val * (double)bit_counts[b];
}
best_score[0] = total / 1024.0;
// @endregion

// Hybrid QML Pipeline: dense matrix projection (GPU-friendly) -> 6-qubit feature map (QPU) -> linear classifier (CPU).

// @region name=dense_transform device_hint=auto inputs=- outputs=latent:double[8]
static double A[512][512], B[512][512], C[512][512];
for (int i = 0; i < 512; i++) {
  for (int j = 0; j < 512; j++) {
    double s = 0.0;
    for (int k = 0; k < 512; k++) {
      s += A[i][k] * B[k][j];
    }
    C[i][j] = s;
  }
}
for (int m = 0; m < 8; m++) {
  latent[m] = 0.001 * C[m][0] + 0.1 * (double)(m + 1);
}
// @endregion

// @region name=quantum_map kind=qasm file=circuits/qml_feature_map.qasm inputs=latent:double[8] outputs=qcounts:int[64]
// @endregion

// @region name=classical_head device_hint=auto inputs=qcounts:int[64] outputs=logits:double[2]
double s0 = 0.0, s1 = 0.0;
for (int i = 0; i < 64; i++) {
  double p = (double)qcounts[i] / 1024.0;
  if (i < 32) {
    s0 += p * (double)(i + 1) * 0.05;
  } else {
    s1 += p * (double)(64 - i) * 0.05;
  }
}
logits[0] = s0;
logits[1] = s1;
// @endregion

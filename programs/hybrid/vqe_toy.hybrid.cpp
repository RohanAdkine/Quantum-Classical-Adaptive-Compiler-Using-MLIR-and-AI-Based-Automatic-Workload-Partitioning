// Hybrid VQE toy loop: small classical prep & optimizer stay on CPU (transfers dominate),
// while the 4-qubit ansatz runs on the QPU (Aer simulator).

// @region name=prep device_hint=auto inputs=- outputs=params:double[8]
for (int i = 0; i < 8; i++) {
  params[i] = 0.20 * (double)(i + 1);
}
// @endregion

// @region name=circuit kind=qasm file=circuits/vqe_ansatz.qasm inputs=params:double[8] outputs=counts:int[16]
// @endregion

// @region name=optimize device_hint=auto inputs=counts:int[16] outputs=params:double[8]
double energy = 0.0;
for (int i = 0; i < 16; i++) {
  double w = (i % 2 == 0) ? 1.0 : -1.0;
  energy += w * (double)counts[i] * 0.001;
}
for (int j = 0; j < 8; j++) {
  params[j] = 0.15 * (double)(j + 1) - 0.05 * energy;
}
// @endregion

// @loop count=10 regions=prep,circuit,optimize

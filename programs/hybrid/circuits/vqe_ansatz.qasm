OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
creg c[4];
ry(0.250000) q[0]; // @bind params[0]
ry(0.500000) q[1]; // @bind params[1]
ry(0.750000) q[2]; // @bind params[2]
ry(1.000000) q[3]; // @bind params[3]
cx q[0],q[1];
cx q[1],q[2];
cx q[2],q[3];
rz(0.125000) q[0]; // @bind params[4]
rz(0.375000) q[1]; // @bind params[5]
rz(0.625000) q[2]; // @bind params[6]
rz(0.875000) q[3]; // @bind params[7]
measure q -> c;

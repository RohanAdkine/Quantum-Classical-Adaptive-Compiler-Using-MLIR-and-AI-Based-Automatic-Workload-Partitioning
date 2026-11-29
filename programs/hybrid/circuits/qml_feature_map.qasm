OPENQASM 2.0;
include "qelib1.inc";
qreg q[6];
creg c[6];
h q[0];
h q[1];
h q[2];
h q[3];
h q[4];
h q[5];
ry(0.300000) q[0]; // @bind latent[0]
ry(0.300000) q[1]; // @bind latent[1]
ry(0.300000) q[2]; // @bind latent[2]
ry(0.300000) q[3]; // @bind latent[3]
ry(0.300000) q[4]; // @bind latent[4]
ry(0.300000) q[5]; // @bind latent[5]
cx q[0],q[1];
cx q[2],q[3];
cx q[4],q[5];
cx q[1],q[2];
cx q[3],q[4];
measure q -> c;

package cuda

import (
	"github.com/mumax/3/data"
)

// Add spin-orbit torque (Tesla) from a heavy-metal charge current j under a
// film with normal n: Slonczewski torque with polarization n × j, see
// spinorbittorque.cu. n may be a nil slice with a uniform multiplier.
func AddSpinOrbitTorque(torque, m *data.Slice, Msat, j, n, alpha, thetaSH, λ, ε_prime, thickness MSlice, mesh *data.Mesh) {
	N := torque.Len()
	cfg := make1DConf(N)
	meshThickness := mesh.WorldSize()[Z]

	k_addspinorbittorque_async(
		torque.DevPtr(X), torque.DevPtr(Y), torque.DevPtr(Z),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0),
		j.DevPtr(X), j.Mul(X),
		j.DevPtr(Y), j.Mul(Y),
		j.DevPtr(Z), j.Mul(Z),
		n.DevPtr(X), n.Mul(X),
		n.DevPtr(Y), n.Mul(Y),
		n.DevPtr(Z), n.Mul(Z),
		alpha.DevPtr(0), alpha.Mul(0),
		thetaSH.DevPtr(0), thetaSH.Mul(0),
		λ.DevPtr(0), λ.Mul(0),
		ε_prime.DevPtr(0), ε_prime.Mul(0),
		thickness.DevPtr(0), thickness.Mul(0),
		float32(meshThickness),
		N, cfg)
}

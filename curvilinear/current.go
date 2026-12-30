package curvilinear

import (
	"math"
	"sort"
)

// Electric currents that flow along a curved film.
//
// A current injected along a fixed direction u cannot follow a curved film:
// it has to turn with the surface. Locally it flows along the projection of u
// onto the tangent plane,
//
//	t = [u - (u·n) n] / |u - (u·n) n|,
//
// with n the surface normal. On a surface of revolution around the z axis
// with u = z this is the meridian direction, and charge conservation fixes
// the magnitude: the same total current I passes every cross-section, so the
// density grows where the tube is thin (necks) and drops where it is wide.

// Tangent returns the unit projection of u onto the plane normal to n.
// ok is false when n is zero (no surface) or u is (nearly) parallel to n,
// i.e. when |u - (u·n) n| < 1e-6 |u|.
func Tangent(u, n [3]float64) (t [3]float64, ok bool) {
	nn := n[0]*n[0] + n[1]*n[1] + n[2]*n[2]
	uu := u[0]*u[0] + u[1]*u[1] + u[2]*u[2]
	if nn == 0 || uu == 0 {
		return t, false
	}
	un := (u[0]*n[0] + u[1]*n[1] + u[2]*n[2]) / nn
	for c := range t {
		t[c] = u[c] - un*n[c]
	}
	if t[0]*t[0]+t[1]*t[1]+t[2]*t[2] < 1e-12*uu {
		return [3]float64{}, false
	}
	normalize(&t)
	return t, true
}

// Coord returns the position (SI units) of the center of cell (ix, iy, iz).
type Coord func(ix, iy, iz int) [3]float64

// TubeCurrent returns, for a shell around the z axis with per-cell normal
// (nx, ny, nz) (zero outside the magnet), the current density per ampere of
// total current along +z (unit 1/m²):
//
//	j = w(ρ, z) t / t_z,   t = Tangent(z, n),   w ∝ 1/ρ,
//
// with w normalized in every layer iz such that the discrete axial flux
// Σ j_z cx cy equals 1. In the continuum limit, for a shell between
// R(z)-d and R(z) with normals of the offset surfaces ρ = R(z)+const, this is
//
//	j = I/(2π ρ d) (z + R'(z) ρ̂),
//
// which is tangent to both surfaces, carries the current I through every
// plane z = const and is exactly divergence free. For a thin shell
// (d ≪ R) it coincides with the uniform (ohmic) density I/(2π R d) up to
// O(d/R). Cells where the surface is nearly perpendicular to z (t_z < tzMin)
// carry no current and are counted in skipped.
func TubeCurrent(N [3]int, cell [3]float64, coord Coord, nx, ny, nz []float32, tzMin float64) (jx, jy, jz []float32, skipped int) {
	n := N[0] * N[1] * N[2]
	jx, jy, jz = make([]float32, n), make([]float32, n), make([]float32, n)
	dA := cell[0] * cell[1]
	for iz := 0; iz < N[2]; iz++ {
		flux := 0.0
		for iy := 0; iy < N[1]; iy++ {
			for ix := 0; ix < N[0]; ix++ {
				i := (iz*N[1]+iy)*N[0] + ix
				nrm := [3]float64{float64(nx[i]), float64(ny[i]), float64(nz[i])}
				if nrm == [3]float64{} {
					continue
				}
				t, ok := Tangent([3]float64{0, 0, 1}, nrm)
				r := coord(ix, iy, iz)
				rho := math.Hypot(r[0], r[1])
				if !ok || t[2] < tzMin || rho == 0 {
					skipped++
					continue
				}
				w := 1 / rho
				jx[i] = float32(w * t[0] / t[2])
				jy[i] = float32(w * t[1] / t[2])
				jz[i] = float32(w)
				flux += w * dA
			}
		}
		if flux == 0 {
			continue
		}
		for i := iz * N[0] * N[1]; i < (iz+1)*N[0]*N[1]; i++ {
			jx[i] = float32(float64(jx[i]) / flux)
			jy[i] = float32(float64(jy[i]) / flux)
			jz[i] = float32(float64(jz[i]) / flux)
		}
	}
	return
}

// TubeOersted returns the Oersted field (T per ampere, i.e. multiply by the
// current I) of the axial current density jz (as returned by TubeCurrent),
// assuming axial symmetry and a slowly varying radius: in every layer iz,
//
//	B = μ0 I_enc(ρ) / (2π ρ) φ̂,   φ̂ = (-y, x)/ρ,
//
// with I_enc(ρ) the current of the cells of that layer closer to the axis,
// plus half the current of the cell itself. The field is computed only in
// cells that carry current.
func TubeOersted(N [3]int, cell [3]float64, coord Coord, jz []float32) (bx, by, bz []float32) {
	const mu0 = 4 * math.Pi * 1e-7
	n := N[0] * N[1] * N[2]
	bx, by, bz = make([]float32, n), make([]float32, n), make([]float32, n)
	dA := cell[0] * cell[1]
	type cellRho struct {
		i      int
		x, y   float64
		rho, I float64
	}
	for iz := 0; iz < N[2]; iz++ {
		var cs []cellRho
		for iy := 0; iy < N[1]; iy++ {
			for ix := 0; ix < N[0]; ix++ {
				i := (iz*N[1]+iy)*N[0] + ix
				if jz[i] == 0 {
					continue
				}
				r := coord(ix, iy, iz)
				cs = append(cs, cellRho{i, r[0], r[1], math.Hypot(r[0], r[1]), float64(jz[i]) * dA})
			}
		}
		sort.Slice(cs, func(a, b int) bool { return cs[a].rho < cs[b].rho })
		enc := 0.0
		for _, c := range cs {
			Ienc := enc + 0.5*c.I
			enc += c.I
			if c.rho == 0 {
				continue
			}
			b := mu0 * Ienc / (2 * math.Pi * c.rho)
			bx[c.i] = float32(-b * c.y / c.rho)
			by[c.i] = float32(b * c.x / c.rho)
		}
	}
	return
}

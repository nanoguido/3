package curvilinear

import (
	"math"
	"testing"
)

func TestTangent(t *testing.T) {
	tt, ok := Tangent([3]float64{0, 0, 1}, [3]float64{1, 0, 0})
	if !ok || tt != [3]float64{0, 0, 1} {
		t.Errorf("tangent of z on a cylinder: %v %v", tt, ok)
	}
	s := 1 / math.Sqrt(2)
	tt, ok = Tangent([3]float64{0, 0, 1}, [3]float64{s, 0, -s})
	if !ok || math.Abs(tt[0]-s) > 1e-12 || math.Abs(tt[2]-s) > 1e-12 {
		t.Errorf("tangent on a cone: %v", tt)
	}
	if _, ok := Tangent([3]float64{0, 0, 1}, [3]float64{0, 0, 2}); ok {
		t.Error("u parallel to n should not have a tangent")
	}
	if _, ok := Tangent([3]float64{1, 0, 0}, [3]float64{}); ok {
		t.Error("no normal should not have a tangent")
	}
}

// Shell R(z)-d <= ρ <= R(z) on a grid, with normals from the profile.
func tubeGrid(p *Profile, d float64, N [3]int, c float64) (Coord, []float32, []float32, []float32) {
	coord := func(ix, iy, iz int) [3]float64 {
		return [3]float64{c * (float64(ix) - 0.5*float64(N[0]-1)), c * (float64(iy) - 0.5*float64(N[1]-1)), c * (float64(iz) - 0.5*float64(N[2]-1))}
	}
	n := N[0] * N[1] * N[2]
	nx, ny, nz := make([]float32, n), make([]float32, n), make([]float32, n)
	for iz := 0; iz < N[2]; iz++ {
		for iy := 0; iy < N[1]; iy++ {
			for ix := 0; ix < N[0]; ix++ {
				r := coord(ix, iy, iz)
				if !p.InShell(r[0], r[1], r[2], d) {
					continue
				}
				if v, ok := p.Normal(r[0], r[1], r[2]); ok {
					i := (iz*N[1]+iy)*N[0] + ix
					nx[i], ny[i], nz[i] = float32(v[0]), float32(v[1]), float32(v[2])
				}
			}
		}
	}
	return coord, nx, ny, nz
}

func TestTubeCurrentCylinder(t *testing.T) {
	const R, d, c = 30e-9, 4e-9, 1e-9
	N := [3]int{68, 68, 8}
	p := sampledTanh(50, -10e-9, 10e-9, 0, 1e-9, 1, R)
	coord, nx, ny, nz := tubeGrid(p, d, N, c)
	jx, jy, jz, skipped := TubeCurrent(N, [3]float64{c, c, c}, coord, nx, ny, nz, 0.05)
	if skipped != 0 {
		t.Errorf("skipped %d cells", skipped)
	}
	jAvg := 1 / (math.Pi * (R*R - (R-d)*(R-d))) // uniform density for 1 A
	for i := range jz {
		if math.Abs(float64(jx[i])) > 1e-6*jAvg || math.Abs(float64(jy[i])) > 1e-6*jAvg {
			t.Fatalf("cylinder: radial current %v %v", jx[i], jy[i])
		}
		if jz[i] != 0 && math.Abs(float64(jz[i])/jAvg-1) > 0.1 {
			t.Fatalf("cylinder: jz=%v, uniform density %v", jz[i], jAvg)
		}
	}
	bx, by, _ := TubeOersted(N, [3]float64{c, c, c}, coord, jz)
	// B = μ0 I_enc(ρ)/(2πρ), with I_enc = (ρ-R+d)/d for the 1/ρ density
	bmax := 2e-7 / R
	for iz := 0; iz < N[2]; iz++ {
		for iy := 0; iy < N[1]; iy++ {
			for ix := 0; ix < N[0]; ix++ {
				i := (iz*N[1]+iy)*N[0] + ix
				if jz[i] == 0 {
					continue
				}
				r := coord(ix, iy, iz)
				rho := math.Hypot(r[0], r[1])
				want := 2e-7 * (rho - R + d) / d / rho
				got := math.Hypot(float64(bx[i]), float64(by[i]))
				if math.Abs(got-want) > 0.1*bmax {
					t.Fatalf("Oersted field at ρ=%v: %v, want %v", rho, got, want)
				}
			}
		}
	}
}

func TestTubeCurrentConserved(t *testing.T) {
	// hourglass: radius 30 nm, 21 nm at z=0, |R'| <~ 0.5
	const d, c = 4e-9, 1e-9
	N := [3]int{68, 68, 60}
	p := sampledTanh(200, -40e-9, 40e-9, -6e-9, 1, 1e8, 30e-9)
	coord, nx, ny, nz := tubeGrid(p, d, N, c)
	jx, jy, jz, _ := TubeCurrent(N, [3]float64{c, c, c}, coord, nx, ny, nz, 0.05)
	// j is tangent: j·n = 0, and the radial component is R'(z) j_z
	for iz := 0; iz < N[2]; iz++ {
		flux := 0.0
		for iy := 0; iy < N[1]; iy++ {
			for ix := 0; ix < N[0]; ix++ {
				i := (iz*N[1]+iy)*N[0] + ix
				flux += float64(jz[i]) * c * c
				dot := float64(jx[i]*nx[i] + jy[i]*ny[i] + jz[i]*nz[i])
				if math.Abs(dot) > 1e-5*math.Abs(float64(jz[i])) {
					t.Fatalf("j·n = %v", dot)
				}
				if jz[i] != 0 {
					r := coord(ix, iy, iz)
					rho := math.Hypot(r[0], r[1])
					jr := float64(jx[i])*r[0]/rho + float64(jy[i])*r[1]/rho
					_, dR := p.Eval(r[2])
					if math.Abs(jr-dR*float64(jz[i])) > 1e-4*float64(jz[i]) {
						t.Fatalf("j_ρ=%v, R' j_z=%v", jr, dR*float64(jz[i]))
					}
				}
			}
		}
		if math.Abs(flux-1) > 1e-5 {
			t.Fatalf("layer %d: flux %v", iz, flux)
		}
	}
}

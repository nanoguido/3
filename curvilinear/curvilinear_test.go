package curvilinear

import (
	"math"
	"sort"
	"strings"
	"testing"
)

// hourglass profile used in the "jarron" project: R(z) = amp*(tanh(δz+a)-tanh(δz-a)) + r0
func tanhProfile(z, amp, a, delta, r0 float64) (R, dR float64) {
	s1 := 1 / math.Cosh(delta*z+a)
	s2 := 1 / math.Cosh(delta*z-a)
	return amp*(math.Tanh(delta*z+a)-math.Tanh(delta*z-a)) + r0, amp * delta * (s1*s1 - s2*s2)
}

func sampledTanh(n int, zmin, zmax, amp, a, delta, r0 float64) *Profile {
	z := make([]float64, n)
	r := make([]float64, n)
	for i := range z {
		z[i] = zmin + (zmax-zmin)*float64(i)/float64(n-1)
		r[i], _ = tanhProfile(z[i], amp, a, delta, r0)
	}
	p, err := NewProfile(z, r)
	if err != nil {
		panic(err)
	}
	return p
}

func TestReadProfile(t *testing.T) {
	src := "# z R\n\n-1e-9, 5e-9\n0 6e-9\n// comment\n1e-9\t5e-9\n"
	p, err := ReadProfile(strings.NewReader(src))
	if err != nil {
		t.Fatal(err)
	}
	if lo, hi := p.ZRange(); lo != -1e-9 || hi != 1e-9 {
		t.Fatalf("range %g %g", lo, hi)
	}
	if R, _ := p.Eval(0); math.Abs(R-6e-9) > 1e-18 {
		t.Fatalf("R(0)=%g", R)
	}
	for _, bad := range []string{"1 2\n0 3\n", "1\n2\n", "0 1\nx 2\n", "0 -1\n1 1\n"} {
		if _, err := ReadProfile(strings.NewReader(bad)); err == nil {
			t.Errorf("expected error for %q", bad)
		}
	}
}

func TestSplineMatchesAnalytic(t *testing.T) {
	nm := 1e-9
	amp, a, delta, r0 := -5*nm/(2*math.Tanh(-1)), -1.0, 1/(60*nm), 50*nm
	p := sampledTanh(601, -300*nm, 300*nm, amp, a, delta, r0)
	var maxErrR, maxErrD float64
	for z := -290 * nm; z <= 290*nm; z += 0.37 * nm {
		R, dR := p.Eval(z)
		Re, dRe := tanhProfile(z, amp, a, delta, r0)
		maxErrR = math.Max(maxErrR, math.Abs(R-Re))
		maxErrD = math.Max(maxErrD, math.Abs(dR-dRe))
	}
	if maxErrR > 1e-4*nm || maxErrD > 1e-4 {
		t.Fatalf("spline error too large: R %g nm, dR/dz %g", maxErrR/nm, maxErrD)
	}
}

func TestProfileNormal(t *testing.T) {
	// cone R = 10 - z: normal must be (cosφ, sinφ, 1)/√2
	p, _ := NewProfile([]float64{-5, 5}, []float64{15, 5})
	n, ok := p.Normal(0, 3, 0)
	s := 1 / math.Sqrt2
	if !ok || math.Abs(n[0]) > 1e-12 || math.Abs(n[1]-s) > 1e-12 || math.Abs(n[2]-s) > 1e-12 {
		t.Fatalf("cone normal %v", n)
	}
	if _, ok := p.Normal(0, 0, 0); ok {
		t.Fatal("normal on axis must be undefined")
	}
	if !p.InShell(10, 0, 0, 2) || p.InShell(7, 0, 0, 2) || p.InShell(10, 0, 6, 2) {
		t.Fatal("InShell")
	}
}

func TestPrincipalEigenvector(t *testing.T) {
	// n n^T + 0.1 I for a known n
	n := [3]float64{1, 2, 2}
	normalize(&n)
	tt := [6]float64{n[0]*n[0] + .1, n[1]*n[1] + .1, n[2]*n[2] + .1, n[0] * n[1], n[0] * n[2], n[1] * n[2]}
	v := principalEigenvector(tt)
	if d := math.Abs(v[0]*n[0] + v[1]*n[1] + v[2]*n[2]); d < 1-1e-9 {
		t.Fatalf("eigenvector %v, want ±%v", v, n)
	}
}

// voxelize a shell and compare the structure-tensor normal with the analytic one.
func shellAngles(t *testing.T, p *Profile, thick float64, N [3]int, c float64, sigG, sigT float64) (mean, p95, max float64, ncell, und int) {
	grid := &Grid{N: N, Cell: [3]float64{c, c, c}, Data: make([]float32, N[0]*N[1]*N[2])}
	coord := func(i, n int) float64 { return c * (float64(i) - 0.5*float64(n-1)) }
	for iz := 0; iz < N[2]; iz++ {
		for iy := 0; iy < N[1]; iy++ {
			for ix := 0; ix < N[0]; ix++ {
				if p.InShell(coord(ix, N[0]), coord(iy, N[1]), coord(iz, N[2]), thick) {
					grid.Data[grid.idx(ix, iy, iz)] = 1
				}
			}
		}
	}
	nx, ny, nz, und := NormalsFromGeometry(grid, sigG, sigT)
	var angles []float64
	for iz := 0; iz < N[2]; iz++ {
		for iy := 0; iy < N[1]; iy++ {
			for ix := 0; ix < N[0]; ix++ {
				i := grid.idx(ix, iy, iz)
				if grid.Data[i] == 0 || (nx[i] == 0 && ny[i] == 0 && nz[i] == 0) {
					continue
				}
				ne, ok := p.Normal(coord(ix, N[0]), coord(iy, N[1]), coord(iz, N[2]))
				if !ok {
					continue
				}
				d := math.Abs(float64(nx[i])*ne[0] + float64(ny[i])*ne[1] + float64(nz[i])*ne[2])
				angles = append(angles, math.Acos(math.Min(1, d))*180/math.Pi)
			}
		}
	}
	if len(angles) == 0 {
		t.Fatal("no cells")
	}
	sort.Float64s(angles)
	for _, a := range angles {
		mean += a
	}
	mean /= float64(len(angles))
	return mean, angles[len(angles)*95/100], angles[len(angles)-1], len(angles), und
}

func TestStructureTensorCylinder(t *testing.T) {
	nm := 1e-9
	p, _ := NewProfile([]float64{-40 * nm, 40 * nm}, []float64{30 * nm, 30 * nm})
	mean, p95, max, n, und := shellAngles(t, p, 8*nm, [3]int{72, 72, 40}, 1*nm, 1*nm, 4*nm)
	t.Logf("cylinder R=30nm d=8nm: %d cells, mean %.2f°, p95 %.2f°, max %.2f°, undefined %d", n, mean, p95, max, und)
	if mean > 2 || p95 > 5 || und != 0 {
		t.Fatalf("cylinder normals too inaccurate")
	}
}

func TestStructureTensorHourglass(t *testing.T) {
	// geometry of the jarron simulations (a=-1, neck), on a smaller box
	nm := 1e-9
	a, h0, E, P := -1.0, -0.6, 150.0, 10.0
	delta := (2 / E) * math.Acosh((2*math.Sinh(2*a)-h0*math.Cosh(2*a))/h0) / nm
	amp := -P * nm / (2 * math.Tanh(a))
	p := sampledTanh(801, -100*nm, 100*nm, amp, a, delta, 50*nm)
	mean, p95, max, n, und := shellAngles(t, p, 10*nm, [3]int{104, 104, 200}, 1*nm, 1*nm, 5*nm)
	t.Logf("hourglass: %d cells, mean %.2f°, p95 %.2f°, max %.2f°, undefined %d", n, mean, p95, max, und)
	if mean > 3 || p95 > 8 {
		t.Fatalf("hourglass normals too inaccurate")
	}
}

package curvilinear

import (
	"math"
	"strconv"
	"strings"
	"testing"
)

func vecErr(a, b [3]float64) float64 {
	return math.Sqrt((a[0]-b[0])*(a[0]-b[0]) + (a[1]-b[1])*(a[1]-b[1]) + (a[2]-b[2])*(a[2]-b[2]))
}

func TestHeightPlane(t *testing.T) {
	// flat film: normal z, distance z - h0
	h := Plane(3, 0, 0)
	d, n, ok := h.Project(1, 2, 5)
	if !ok || math.Abs(d-2) > 1e-12 || vecErr(n, [3]float64{0, 0, 1}) > 1e-12 {
		t.Fatalf("flat: d=%g n=%v ok=%v", d, n, ok)
	}
	// tilted plane z = 0.5 x - 0.25 y: exact normal and point-plane distance
	sx, sy := 0.5, -0.25
	h = Plane(1, sx, sy)
	l := math.Sqrt(1 + sx*sx + sy*sy)
	want := [3]float64{-sx / l, -sy / l, 1 / l}
	x, y, z := 2.0, -1.0, 7.0
	d, n, ok = h.Project(x, y, z)
	dwant := (z - 1 - sx*x - sy*y) / l
	if !ok || math.Abs(d-dwant) > 1e-12 || vecErr(n, want) > 1e-12 || vecErr(h.Normal(x, y), want) > 1e-15 {
		t.Fatalf("tilted: d=%g want %g, n=%v want %v", d, dwant, n, want)
	}
	if !h.InFilm(x, y, 1+sx*x+sy*y+0.49*l, 1) || h.InFilm(x, y, 1+sx*x+sy*y+0.51*l, 1) {
		t.Fatal("tilted InFilm: thickness must be measured along the normal")
	}
}

func TestHeightSphereCap(t *testing.T) {
	// upper hemisphere of radius Rs around the origin as a height field:
	// normal is radial and the distance is |r| - Rs.
	Rs := 10.0
	sph := Height(func(x, y float64) (float64, float64, float64) {
		h := math.Sqrt(Rs*Rs - x*x - y*y)
		return h, -x / h, -y / h
	})
	for _, p := range [][3]float64{{0, 0, 10.4}, {3, 1, 9}, {5, -4, 6}, {6, 5, 5.5}, {-2, 7, 6.6}} {
		r := math.Sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2])
		d, n, ok := sph.Project(p[0], p[1], p[2])
		want := [3]float64{p[0] / r, p[1] / r, p[2] / r}
		if !ok || math.Abs(d-(r-Rs)) > 1e-9 || vecErr(n, want) > 1e-9 {
			t.Errorf("sphere at %v: d=%g want %g, n=%v want %v, ok=%v", p, d, r-Rs, n, want, ok)
		}
	}
}

func TestHeightGaussianBump(t *testing.T) {
	h0, w := 2.0, 1.0
	h := Gaussian(h0, w, 0.3, -0.2)
	// gradient against finite differences
	for _, p := range [][2]float64{{0, 0}, {1, 0.5}, {-0.7, 1.2}, {2, -2}} {
		_, hx, hy := h(p[0], p[1])
		e := 1e-6
		a, _, _ := h(p[0]+e, p[1])
		b, _, _ := h(p[0]-e, p[1])
		c, _, _ := h(p[0], p[1]+e)
		dd, _, _ := h(p[0], p[1]-e)
		if math.Abs(hx-(a-b)/(2*e)) > 1e-7 || math.Abs(hy-(c-dd)/(2*e)) > 1e-7 {
			t.Errorf("gradient at %v", p)
		}
	}
	// top of the bump: normal z
	if n := h.Normal(0.3, -0.2); vecErr(n, [3]float64{0, 0, 1}) > 1e-15 {
		t.Errorf("top normal %v", n)
	}
	// projection is consistent: foot + d n = r, and n is the normal at the foot,
	// for points within the radius of curvature (κ_max = h0/w² = 2)
	for _, p := range [][3]float64{{0.3, -0.2, 2.3}, {1.2, 0.4, 1.0}, {-0.5, -0.2, 0.9}, {2, 1, 0.2}, {0.9, -0.2, 1.4}} {
		d, n, ok := h.Project(p[0], p[1], p[2])
		if !ok || math.Abs(d) > 0.45 {
			continue // outside the range tested here
		}
		fx, fy := p[0]-d*n[0], p[1]-d*n[1]
		fz, _, _ := h(fx, fy)
		if math.Abs(fz+d*n[2]-p[2]) > 1e-9 || vecErr(n, h.Normal(fx, fy)) > 1e-9 {
			t.Errorf("inconsistent projection of %v: d=%g n=%v", p, d, n)
		}
	}
}

func TestHeightSine(t *testing.T) {
	h := Sine(1, 8, 0, 3) // along y
	v, hx, hy := h(5, 2)
	if math.Abs(v-1) > 1e-12 || math.Abs(hx) > 1e-15 || math.Abs(hy) > 1e-12 {
		t.Fatalf("sine crest: %g %g %g", v, hx, hy)
	}
	_, hx, hy = h(0, 0)
	if math.Abs(hy-2*math.Pi/8) > 1e-12 || hx != 0 {
		t.Fatalf("sine slope: %g %g", hx, hy)
	}
	s := Plane(1, 0, 0).Add(Plane(2, 0.1, 0))
	if v, hx, _ := s(1, 0); math.Abs(v-3.1) > 1e-12 || hx != 0.1 {
		t.Fatal("Add")
	}
}

func TestHeightGrid(t *testing.T) {
	// sample a Gaussian bump and compare interpolated h and ∇h
	ref := Gaussian(2, 1, 0, 0)
	nx, ny, dx := 81, 61, 0.1
	x0, y0 := -4.0, -3.0
	var tab strings.Builder
	tab.WriteString("# x y h\n")
	for iy := ny - 1; iy >= 0; iy-- { // any row order
		for ix := 0; ix < nx; ix++ {
			x, y := x0+float64(ix)*dx, y0+float64(iy)*dx
			v, _, _ := ref(x, y)
			tab.WriteString(strings.Join([]string{ftoa(x), ftoa(y), ftoa(v)}, " ") + "\n")
		}
	}
	g, err := ReadHeightTable(strings.NewReader(tab.String()))
	if err != nil {
		t.Fatal(err)
	}
	if g.Nx != nx || g.Ny != ny {
		t.Fatalf("grid %dx%d", g.Nx, g.Ny)
	}
	h := g.Height()
	var eh, eg float64
	for x := -2.93; x < 2.9; x += 0.137 {
		for y := -2.41; y < 2.4; y += 0.113 {
			a, ax, ay := h(x, y)
			b, bx, by := ref(x, y)
			eh = math.Max(eh, math.Abs(a-b))
			eg = math.Max(eg, math.Max(math.Abs(ax-bx), math.Abs(ay-by)))
		}
	}
	if eh > 2e-3 || eg > 2e-2 {
		t.Fatalf("interpolation error: h %g, grad %g", eh, eg)
	}
	// exact at the samples
	if v, _, _ := h(x0+10*dx, y0+7*dx); math.Abs(v-g.H[7*nx+10]) > 1e-12 {
		t.Fatal("not exact at sample")
	}
	for _, bad := range []string{"0 0 1\n1 0 1\n0 1 1\n", "0 0\n", "0 0 1\n1 0 x\n", "0 0 1\n1 0 1\n3 0 1\n"} {
		if _, err := ReadHeightTable(strings.NewReader(bad)); err == nil {
			t.Errorf("expected error for %q", bad)
		}
	}
}

func ftoa(v float64) string { return strconv.FormatFloat(v, 'g', 17, 64) }

// A sphere described as a surface of revolution R(z) = √(Rs² - z²): the
// normal is radial away from the poles; at the poles R' diverges, the
// spline keeps it finite and the normal tends to ±z without NaN.
func TestProfileSphere(t *testing.T) {
	Rs := 50.0
	n := 401
	z := make([]float64, n)
	r := make([]float64, n)
	for i := range z {
		z[i] = -Rs + 2*Rs*float64(i)/float64(n-1)
		r[i] = math.Sqrt(math.Max(Rs*Rs-z[i]*z[i], 0))
	}
	p, err := NewProfile(z, r)
	if err != nil {
		t.Fatal(err)
	}
	var maxErr float64
	for th := 20.0; th <= 160; th += 0.7 {
		s, c := math.Sincos(th * math.Pi / 180)
		x, y, zz := Rs*s*math.Cos(1.1), Rs*s*math.Sin(1.1), Rs*c
		nn, ok := p.Normal(x, y, zz)
		if !ok {
			t.Fatalf("no normal at θ=%g", th)
		}
		maxErr = math.Max(maxErr, vecErr(nn, [3]float64{x / Rs, y / Rs, zz / Rs}))
	}
	if maxErr > 2e-3 {
		t.Errorf("sphere profile normal error %g for 20°<θ<160°", maxErr)
	}
	for _, zz := range []float64{Rs * 0.9999, -Rs * 0.9999} {
		nn, ok := p.Normal(0.1, 0, zz)
		if !ok || math.IsNaN(nn[2]) || nn[2]*zz < 0 {
			t.Errorf("normal near pole z=%g: %v", zz, nn)
		}
	}
}

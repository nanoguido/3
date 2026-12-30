package curvilinear

import (
	"bufio"
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"strings"
)

// Height is a height field z = h(x, y) describing a curved film
// (SI units). It returns h and its gradient (∂h/∂x, ∂h/∂y).
type Height func(x, y float64) (h, hx, hy float64)

// Normal returns the unit normal (-hx, -hy, 1)/√(1+|∇h|²) of the surface
// z = h(x, y) above the point (x, y). It always points to +z.
func (h Height) Normal(x, y float64) [3]float64 {
	_, hx, hy := h(x, y)
	l := math.Sqrt(1 + hx*hx + hy*hy)
	return [3]float64{-hx / l, -hy / l, 1 / l}
}

// Project returns the signed distance d from (x, y, z) to the surface
// z = h(x, y), measured along the surface normal (d > 0 above the surface),
// and the unit normal n at the foot point p, so that (x, y, z) = p + d n.
//
// The foot point is found by the fixed-point iteration
//
//	u ← (x, y) - d (nx, ny),  d = ((x, y, z) - (u, h(u))) · n(u)
//
// starting from u = (x, y). It converges for |d| < 1/|κ| (κ: largest
// principal curvature), i.e. wherever the parallel surfaces at distance d do
// not intersect each other. If the iteration does not converge, ok is false
// and the first-order estimate d = (z - h(x,y))/√(1+|∇h|²) with the normal
// above (x, y) is returned instead.
func (h Height) Project(x, y, z float64) (d float64, n [3]float64, ok bool) {
	ux, uy := x, y
	hv, hx, hy := h(ux, uy)
	l := math.Sqrt(1 + hx*hx + hy*hy)
	d0, n0 := (z-hv)/l, [3]float64{-hx / l, -hy / l, 1 / l}
	scale := math.Abs(d0) + 1e-12*(math.Abs(x)+math.Abs(y)+math.Abs(z)+math.Abs(hv)) + 1e-300
	for it := 0; it < 100; it++ {
		n = [3]float64{-hx / l, -hy / l, 1 / l}
		d = (x-ux)*n[0] + (y-uy)*n[1] + (z-hv)*n[2]
		vx, vy := x-d*n[0], y-d*n[1]
		step := math.Hypot(vx-ux, vy-uy)
		ux, uy = vx, vy
		hv, hx, hy = h(ux, uy)
		l = math.Sqrt(1 + hx*hx + hy*hy)
		if step <= 1e-10*scale {
			n = [3]float64{-hx / l, -hy / l, 1 / l}
			d = (x-ux)*n[0] + (y-uy)*n[1] + (z-hv)*n[2]
			return d, n, true
		}
		if math.IsNaN(step) || step > 1e3*scale {
			break
		}
	}
	return d0, n0, false
}

// InFilm reports whether (x, y, z) lies within thickness/2 of the surface
// z = h(x, y), the distance being measured along the normal (see Project).
func (h Height) InFilm(x, y, z, thickness float64) bool {
	hv, hx, hy := h(x, y)
	// quick reject: a point at normal distance ≤ t/2 has a vertical distance
	// ≤ (t/2)(√(1+g²)+…); points much farther away are never inside.
	if math.Abs(z-hv) > 0.5*thickness*(math.Sqrt(1+hx*hx+hy*hy)+1)+2*thickness {
		return false
	}
	d, _, _ := h.Project(x, y, z)
	return math.Abs(d) <= 0.5*thickness
}

// Add returns the sum of two height fields.
func (h Height) Add(g Height) Height {
	return func(x, y float64) (float64, float64, float64) {
		a, ax, ay := h(x, y)
		b, bx, by := g(x, y)
		return a + b, ax + bx, ay + by
	}
}

// Plane returns the tilted plane h = h0 + sx x + sy y.
func Plane(h0, sx, sy float64) Height {
	return func(x, y float64) (float64, float64, float64) {
		return h0 + sx*x + sy*y, sx, sy
	}
}

// Gaussian returns the bump h = h0 exp(-ρ²/(2w²)), ρ² = (x-x0)² + (y-y0)²
// (the convention of Kravchuk et al., PRB 97, 064403 (2018), with w = r0).
func Gaussian(h0, w, x0, y0 float64) Height {
	return func(x, y float64) (float64, float64, float64) {
		dx, dy := x-x0, y-y0
		g := h0 * math.Exp(-(dx*dx+dy*dy)/(2*w*w))
		return g, -g * dx / (w * w), -g * dy / (w * w)
	}
}

// Sine returns the corrugation h = h0 sin(2π (u·r)/λ) along the in-plane
// unit vector u = (ux, uy)/|(ux, uy)|.
func Sine(h0, lambda, ux, uy float64) Height {
	l := math.Hypot(ux, uy)
	ux, uy = ux/l, uy/l
	k := 2 * math.Pi / lambda
	return func(x, y float64) (float64, float64, float64) {
		ph := k * (ux*x + uy*y)
		c := h0 * k * math.Cos(ph)
		return h0 * math.Sin(ph), c * ux, c * uy
	}
}

// HeightGrid is a height field sampled on a regular grid, interpolated with
// cubic convolution (Catmull-Rom) so that h and ∇h are continuous.
// Outside the grid the edge values are continued (clamped coordinates).
type HeightGrid struct {
	X0, Y0, Dx, Dy float64   // position of sample [0][0] and grid spacing
	Nx, Ny         int       // number of samples
	H              []float64 // h[iy*Nx+ix]
}

// NewHeightGrid returns a grid height field. h is indexed [iy*nx+ix].
func NewHeightGrid(x0, y0, dx, dy float64, nx, ny int, h []float64) (*HeightGrid, error) {
	if nx < 1 || ny < 1 || len(h) != nx*ny {
		return nil, fmt.Errorf("height grid: need nx*ny=%d*%d values, got %d", nx, ny, len(h))
	}
	if (nx > 1 && !(dx > 0)) || (ny > 1 && !(dy > 0)) {
		return nil, fmt.Errorf("height grid: spacing must be positive (dx=%g, dy=%g)", dx, dy)
	}
	for i, v := range h {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("height grid: value %d is %g", i, v)
		}
	}
	if dx == 0 {
		dx = 1
	}
	if dy == 0 {
		dy = 1
	}
	return &HeightGrid{X0: x0, Y0: y0, Dx: dx, Dy: dy, Nx: nx, Ny: ny, H: append([]float64(nil), h...)}, nil
}

// ReadHeightTable parses a text table with three columns "x y h" (SI units)
// sampling h on a regular, complete grid (any row order). Blank lines and
// lines starting with '#' or '//' are ignored; columns may be separated by
// whitespace or commas.
func ReadHeightTable(in io.Reader) (*HeightGrid, error) {
	type pt struct{ x, y, h float64 }
	var pts []pt
	sc := bufio.NewScanner(in)
	line := 0
	for sc.Scan() {
		line++
		t := strings.TrimSpace(sc.Text())
		if t == "" || strings.HasPrefix(t, "#") || strings.HasPrefix(t, "//") {
			continue
		}
		f := strings.FieldsFunc(t, func(c rune) bool { return c == ' ' || c == '\t' || c == ',' })
		if len(f) < 3 {
			return nil, fmt.Errorf("height table line %d: expected 3 columns (x y h), got %q", line, t)
		}
		var v [3]float64
		for i := range v {
			var err error
			if v[i], err = strconv.ParseFloat(f[i], 64); err != nil {
				return nil, fmt.Errorf("height table line %d: cannot parse %q", line, t)
			}
		}
		pts = append(pts, pt{v[0], v[1], v[2]})
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(pts) == 0 {
		return nil, fmt.Errorf("height table: no data")
	}
	xs := uniqueSorted(len(pts), func(i int) float64 { return pts[i].x })
	ys := uniqueSorted(len(pts), func(i int) float64 { return pts[i].y })
	nx, ny := len(xs), len(ys)
	if nx*ny != len(pts) {
		return nil, fmt.Errorf("height table: %d points do not form a complete %dx%d grid", len(pts), nx, ny)
	}
	dx, dy := 0., 0.
	if nx > 1 {
		dx = (xs[nx-1] - xs[0]) / float64(nx-1)
	}
	if ny > 1 {
		dy = (ys[ny-1] - ys[0]) / float64(ny-1)
	}
	for i := range xs {
		if math.Abs(xs[i]-(xs[0]+float64(i)*dx)) > 1e-6*dx {
			return nil, fmt.Errorf("height table: x values are not equally spaced")
		}
	}
	for i := range ys {
		if math.Abs(ys[i]-(ys[0]+float64(i)*dy)) > 1e-6*dy {
			return nil, fmt.Errorf("height table: y values are not equally spaced")
		}
	}
	h := make([]float64, nx*ny)
	seen := make([]bool, nx*ny)
	for _, p := range pts {
		ix, iy := 0, 0
		if nx > 1 {
			ix = int(math.Round((p.x - xs[0]) / dx))
		}
		if ny > 1 {
			iy = int(math.Round((p.y - ys[0]) / dy))
		}
		if seen[iy*nx+ix] {
			return nil, fmt.Errorf("height table: duplicate point (%g, %g)", p.x, p.y)
		}
		seen[iy*nx+ix] = true
		h[iy*nx+ix] = p.h
	}
	return NewHeightGrid(xs[0], ys[0], dx, dy, nx, ny, h)
}

func uniqueSorted(n int, get func(int) float64) []float64 {
	v := make([]float64, n)
	for i := range v {
		v[i] = get(i)
	}
	sort.Float64s(v)
	tol := 1e-9 * (math.Abs(v[0]) + math.Abs(v[n-1]))
	out := v[:1]
	for _, x := range v[1:] {
		if x-out[len(out)-1] > tol {
			out = append(out, x)
		}
	}
	return out
}

// Catmull-Rom weights and their derivatives for fractional position t in [0,1)
// and samples at offsets -1, 0, 1, 2.
func cubicWeights(t float64) (w, dw [4]float64) {
	t2, t3 := t*t, t*t*t
	w = [4]float64{
		0.5 * (-t3 + 2*t2 - t),
		0.5 * (3*t3 - 5*t2 + 2),
		0.5 * (-3*t3 + 4*t2 + t),
		0.5 * (t3 - t2),
	}
	dw = [4]float64{
		0.5 * (-3*t2 + 4*t - 1),
		0.5 * (9*t2 - 10*t),
		0.5 * (-9*t2 + 8*t + 1),
		0.5 * (3*t2 - 2*t),
	}
	return
}

// position → base index and fraction; clamped to the grid, zero slope outside.
func gridPos(x, x0, dx float64, n int) (i int, t float64, inside bool) {
	u := (x - x0) / dx
	if n == 1 || u <= 0 {
		return 0, 0, false
	}
	if u >= float64(n-1) {
		return n - 1, 0, false
	}
	i = int(math.Floor(u))
	return i, u - float64(i), true
}

// Eval returns h and ∇h at (x, y).
func (g *HeightGrid) Eval(x, y float64) (h, hx, hy float64) {
	ix, tx, inx := gridPos(x, g.X0, g.Dx, g.Nx)
	iy, ty, iny := gridPos(y, g.Y0, g.Dy, g.Ny)
	wx, dwx := cubicWeights(tx)
	wy, dwy := cubicWeights(ty)
	clamp := func(i, n int) int {
		if i < 0 {
			return 0
		}
		if i > n-1 {
			return n - 1
		}
		return i
	}
	for b := 0; b < 4; b++ {
		jy := clamp(iy+b-1, g.Ny)
		for a := 0; a < 4; a++ {
			jx := clamp(ix+a-1, g.Nx)
			v := g.H[jy*g.Nx+jx]
			h += wx[a] * wy[b] * v
			hx += dwx[a] * wy[b] * v
			hy += wx[a] * dwy[b] * v
		}
	}
	hx /= g.Dx
	hy /= g.Dy
	if !inx {
		hx = 0
	}
	if !iny {
		hy = 0
	}
	return h, hx, hy
}

// Height returns the grid as a Height function.
func (g *HeightGrid) Height() Height { return g.Eval }

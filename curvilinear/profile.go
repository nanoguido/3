// Package curvilinear provides pure-Go geometry helpers for curved magnetic
// samples: surfaces of revolution defined by a radius profile R(z), and
// surface normals estimated from a voxelized geometry. It has no CUDA
// dependency so that it can be unit-tested anywhere.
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

// Profile is a radius profile R(z) of a surface of revolution around the
// z axis, interpolated with a natural cubic spline so that R and dR/dz are
// continuous.
type Profile struct {
	z, r, m []float64 // knots, values, spline second derivatives
}

// ReadProfile parses a two-column text table "z R" (SI units). Blank lines
// and lines starting with '#' or '//' are ignored; columns may be separated
// by whitespace or commas. Knots must be strictly increasing in z.
func ReadProfile(in io.Reader) (*Profile, error) {
	var z, r []float64
	sc := bufio.NewScanner(in)
	line := 0
	for sc.Scan() {
		line++
		t := strings.TrimSpace(sc.Text())
		if t == "" || strings.HasPrefix(t, "#") || strings.HasPrefix(t, "//") {
			continue
		}
		f := strings.FieldsFunc(t, func(c rune) bool { return c == ' ' || c == '\t' || c == ',' })
		if len(f) < 2 {
			return nil, fmt.Errorf("profile line %d: expected 2 columns (z R), got %q", line, t)
		}
		zi, err1 := strconv.ParseFloat(f[0], 64)
		ri, err2 := strconv.ParseFloat(f[1], 64)
		if err1 != nil || err2 != nil {
			return nil, fmt.Errorf("profile line %d: cannot parse %q", line, t)
		}
		z = append(z, zi)
		r = append(r, ri)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return NewProfile(z, r)
}

// NewProfile builds a profile from knots z (strictly increasing) and radii r.
func NewProfile(z, r []float64) (*Profile, error) {
	n := len(z)
	if n < 2 || len(r) != n {
		return nil, fmt.Errorf("profile needs at least 2 points with matching z and R, got %d and %d", len(z), len(r))
	}
	for i := 1; i < n; i++ {
		if !(z[i] > z[i-1]) {
			return nil, fmt.Errorf("profile z must be strictly increasing (z[%d]=%g, z[%d]=%g)", i-1, z[i-1], i, z[i])
		}
	}
	for i, ri := range r {
		if ri < 0 || math.IsNaN(ri) || math.IsInf(ri, 0) {
			return nil, fmt.Errorf("profile R[%d]=%g is not a valid radius", i, ri)
		}
	}
	p := &Profile{z: append([]float64(nil), z...), r: append([]float64(nil), r...), m: make([]float64, n)}
	p.solveSpline()
	return p, nil
}

// natural cubic spline: second derivative zero at both ends (Thomas algorithm).
func (p *Profile) solveSpline() {
	n := len(p.z)
	if n < 3 {
		return // linear: m stays zero
	}
	a := make([]float64, n) // sub-diagonal
	b := make([]float64, n) // diagonal
	c := make([]float64, n) // super-diagonal
	d := make([]float64, n)
	b[0], b[n-1] = 1, 1
	for i := 1; i < n-1; i++ {
		h0 := p.z[i] - p.z[i-1]
		h1 := p.z[i+1] - p.z[i]
		a[i] = h0 / 6
		b[i] = (h0 + h1) / 3
		c[i] = h1 / 6
		d[i] = (p.r[i+1]-p.r[i])/h1 - (p.r[i]-p.r[i-1])/h0
	}
	for i := 1; i < n; i++ {
		w := a[i] / b[i-1]
		b[i] -= w * c[i-1]
		d[i] -= w * d[i-1]
	}
	p.m[n-1] = d[n-1] / b[n-1]
	for i := n - 2; i >= 0; i-- {
		p.m[i] = (d[i] - c[i]*p.m[i+1]) / b[i]
	}
}

// ZRange returns the z interval covered by the profile.
func (p *Profile) ZRange() (zmin, zmax float64) { return p.z[0], p.z[len(p.z)-1] }

// Contains reports whether z lies inside the profile's z range.
func (p *Profile) Contains(z float64) bool { return z >= p.z[0] && z <= p.z[len(p.z)-1] }

// Eval returns R(z) and dR/dz. Outside the z range the end radius is
// continued with zero slope.
func (p *Profile) Eval(z float64) (R, dRdz float64) {
	n := len(p.z)
	if z <= p.z[0] {
		return p.r[0], 0
	}
	if z >= p.z[n-1] {
		return p.r[n-1], 0
	}
	i := sort.SearchFloat64s(p.z, z) - 1 // p.z[i] < z <= p.z[i+1]
	if i < 0 {
		i = 0
	}
	h := p.z[i+1] - p.z[i]
	A := p.z[i+1] - z
	B := z - p.z[i]
	ci := p.r[i]/h - p.m[i]*h/6
	cj := p.r[i+1]/h - p.m[i+1]*h/6
	R = p.m[i]*A*A*A/(6*h) + p.m[i+1]*B*B*B/(6*h) + ci*A + cj*B
	dRdz = -p.m[i]*A*A/(2*h) + p.m[i+1]*B*B/(2*h) - ci + cj
	return R, dRdz
}

// InShell reports whether (x, y, z) lies in the shell R(z)-thickness <= rho <= R(z),
// with rho the distance to the z axis and z inside the profile range.
// The thickness is measured radially (perpendicular to the z axis).
func (p *Profile) InShell(x, y, z, thickness float64) bool {
	if !p.Contains(z) {
		return false
	}
	R, _ := p.Eval(z)
	rho := math.Hypot(x, y)
	return rho <= R && rho >= R-thickness
}

// Normal returns the unit normal at (x, y, z) to the surface of revolution
// rho = R(z) + const passing through that point: (cos φ, sin φ, -R'(z))/norm.
// On the axis (rho = 0) the normal is undefined and ok is false.
func (p *Profile) Normal(x, y, z float64) (n [3]float64, ok bool) {
	rho := math.Hypot(x, y)
	if rho == 0 {
		return [3]float64{}, false
	}
	_, dR := p.Eval(z)
	v := [3]float64{x / rho, y / rho, -dR}
	l := math.Sqrt(1 + dR*dR)
	return [3]float64{v[0] / l, v[1] / l, v[2] / l}, true
}

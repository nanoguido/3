package engine

// Curved films described by a height field z = h(x, y): bumps, dimples,
// corrugations, tilted planes, or any surface sampled on a grid.
//
//	h := ext_HeightGaussian(20e-9, 10e-9, 0, 0)
//	SetGeom(ext_ProfileHeight(h, 2e-9))
//	ext_NormalFromHeight(h)
//	ext_AnisUAlongNormal = true
//	ext_DindAlongNormal = true
//
// The film contains the points within thickness/2 of the surface, the
// distance being measured along the local normal (closest point on the
// surface), so the thickness stays constant on steep slopes. The normal of a
// cell is the surface normal at its closest point, n = (-∂h/∂x, -∂h/∂y, 1)/
// √(1+|∇h|²), i.e. the normal of the parallel surface through the cell.
// This is well defined as long as thickness/2 < 1/|κ|, κ being the largest
// principal curvature of the surface.
//
// Spherical shells: Ellipsoid(2*R, 2*R, 2*R).Sub(Ellipsoid(2*r, 2*r, 2*r))
// with ext_NormalFromSphere(0, 0, 0).

import (
	"math"
	"path"
	"strings"

	"github.com/mumax/3/curvilinear"
	"github.com/mumax/3/data"
	"github.com/mumax/3/httpfs"
	"github.com/mumax/3/oommf"
	"github.com/mumax/3/util"
)

// HeightField is a height field z = h(x, y) returning h and its gradient (SI units).
type HeightField func(x, y float64) (h, hx, hy float64)

func init() {
	DeclFunc("ext_ProfileHeight", ext_ProfileHeight, "Film of constant thickness following the surface z = h(x, y): "+
		"all points within thickness/2 of the surface, measured along the local normal")
	DeclFunc("ext_NormalFromHeight", ext_NormalFromHeight, "Sets ext_normal to the normal (-∂h/∂x, -∂h/∂y, 1)/√(1+|∇h|²) "+
		"of the surface z = h(x, y) at the closest surface point of each cell (inside the geometry, if set)")
	DeclFunc("ext_HeightPlane", ext_HeightPlane, "Height field of the plane h = h0 + sx*x + sy*y (meter, slopes dimensionless)")
	DeclFunc("ext_HeightGaussian", ext_HeightGaussian, "Height field of the Gaussian bump h = h0 exp(-ρ²/(2w²)), "+
		"ρ² = (x-x0)²+(y-y0)² (meter; h0 < 0 for a dimple)")
	DeclFunc("ext_HeightSine", ext_HeightSine, "Height field of the corrugation h = h0 sin(2π u·r/λ) along the in-plane direction u (vector)")
	DeclFunc("ext_HeightFromFile", ext_HeightFromFile, "Height field from a text table with columns x y h (meter, regular grid) "+
		"or from a 1-component OVF file (grid centered on the origin, like mumax's own), interpolated with cubic convolution")
	DeclFunc("ext_NormalFromSphere", ext_NormalFromSphere, "Sets ext_normal to the radial direction from the center (x0, y0, z0), "+
		"for spherical shells and caps")
}

func (h HeightField) c() curvilinear.Height { return curvilinear.Height(h) }

// Add returns the sum of two height fields, e.g. a bump on a tilted plane.
func (h HeightField) Add(g HeightField) HeightField { return HeightField(h.c().Add(g.c())) }

func ext_HeightPlane(h0, sx, sy float64) HeightField {
	return HeightField(curvilinear.Plane(h0, sx, sy))
}

func ext_HeightGaussian(h0, w, x0, y0 float64) HeightField {
	util.Argument(w > 0)
	return HeightField(curvilinear.Gaussian(h0, w, x0, y0))
}

func ext_HeightSine(h0, lambda float64, dir data.Vector) HeightField {
	util.Argument(lambda > 0)
	if dir[X] == 0 && dir[Y] == 0 {
		util.Fatal("ext_HeightSine: direction must have an in-plane component")
	}
	return HeightField(curvilinear.Sine(h0, lambda, dir[X], dir[Y]))
}

func ext_HeightFromFile(fname string) HeightField {
	if strings.EqualFold(path.Ext(fname), ".ovf") {
		in, err := httpfs.Open(fname)
		util.FatalErr(err)
		defer in.Close()
		s, meta, err := oommf.Read(in)
		util.FatalErr(err)
		if s.NComp() != 1 || s.Size()[Z] != 1 {
			util.Fatal("ext_HeightFromFile: ", fname, " must have 1 component and 1 layer, has ", s.NComp(), " and ", s.Size()[Z])
		}
		n := s.Size()
		c := meta.CellSize
		v := s.Host()[0]
		h := make([]float64, len(v))
		for i := range v {
			h[i] = float64(v[i])
		}
		x0 := -0.5 * c[X] * float64(n[X]-1)
		y0 := -0.5 * c[Y] * float64(n[Y]-1)
		g, err := curvilinear.NewHeightGrid(x0, y0, c[X], c[Y], n[X], n[Y], h)
		util.FatalErr(err)
		return HeightField(g.Height())
	}
	in, err := httpfs.Open(fname)
	util.FatalErr(err)
	defer in.Close()
	g, err := curvilinear.ReadHeightTable(in)
	util.FatalErr(err)
	return HeightField(g.Height())
}

func ext_ProfileHeight(h HeightField, thickness float64) Shape {
	util.Argument(thickness > 0)
	return func(x, y, z float64) bool {
		return h.c().InFilm(x, y, z, thickness)
	}
}

// inside reports, per cell, whether the geometry is set and the cell is (partly) magnetic.
func geomMask() func(ix, iy, iz int) bool {
	if geometry.Gpu().IsNil() {
		return func(ix, iy, iz int) bool { return true }
	}
	g := geometry.Gpu().HostCopy().Scalars()
	return func(ix, iy, iz int) bool { return g[iz][iy][ix] != 0 }
}

func ext_NormalFromHeight(h HeightField) {
	SetBusy(true)
	defer SetBusy(false)

	inside := geomMask()
	N := Mesh().Size()
	n := data.NewSlice(3, N)
	v := n.Vectors()
	var failed, cells int
	for iz := 0; iz < N[Z]; iz++ {
		for iy := 0; iy < N[Y]; iy++ {
			for ix := 0; ix < N[X]; ix++ {
				if !inside(ix, iy, iz) {
					continue
				}
				r := Index2Coord(ix, iy, iz)
				_, nrm, ok := h.c().Project(r[X], r[Y], r[Z])
				if !ok {
					failed++
				}
				cells++
				v[X][iz][iy][ix] = float32(nrm[X])
				v[Y][iz][iy][ix] = float32(nrm[Y])
				v[Z][iz][iy][ix] = float32(nrm[Z])
			}
		}
	}
	if failed > 0 {
		LogErr("ext_NormalFromHeight: closest surface point not found for", failed, "of", cells,
			"cells (farther from the surface than its radius of curvature), using the normal above them")
	}
	setNormal(n, "normal to height field")
}

func ext_NormalFromSphere(x0, y0, z0 float64) {
	inside := geomMask()
	N := Mesh().Size()
	n := data.NewSlice(3, N)
	v := n.Vectors()
	for iz := 0; iz < N[Z]; iz++ {
		for iy := 0; iy < N[Y]; iy++ {
			for ix := 0; ix < N[X]; ix++ {
				r := Index2Coord(ix, iy, iz)
				dx, dy, dz := r[X]-x0, r[Y]-y0, r[Z]-z0
				l := math.Sqrt(dx*dx + dy*dy + dz*dz)
				if l == 0 || !inside(ix, iy, iz) {
					continue // undefined at the center
				}
				v[X][iz][iy][ix] = float32(dx / l)
				v[Y][iz][iy][ix] = float32(dy / l)
				v[Z][iz][iy][ix] = float32(dz / l)
			}
		}
	}
	setNormal(n, sprint("radial from (", x0, ",", y0, ",", z0, ")"))
}

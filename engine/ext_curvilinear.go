package engine

// Curved magnetic films: a per-cell surface normal n(r) for the uniaxial
// anisotropy axis.
//
// Region-wise parameters (max. 256 regions) cannot describe an anisotropy
// axis that follows a curved film. ext_normal holds one unit vector per cell,
// set from a radius profile R(z), from the geometry or from a file. With
// ext_AnisUAlongNormal the uniaxial anisotropy axis follows n, and with
// ext_DindAlongNormal the interfacial DMI uses n instead of the z axis:
//
//	E_DMI = Dind [ m_n (∇·m) - (m·∇) m_n ],  m_n = m·n
//
// See Kravchuk et al., PRB 94, 144402 (2016).

import (
	"math"
	"path"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/curvilinear"
	"github.com/mumax/3/data"
	"github.com/mumax/3/httpfs"
	"github.com/mumax/3/util"
)

var (
	normal           *data.Slice // per-cell unit normal on GPU, nil if not set
	normalDesc       string
	AnisUAlongNormal = false
	DindAlongNormal  = false
	Ext_Normal       = NewVectorField("ext_normal", "", "Surface normal per cell (ext_Normal...)", GetNormal)
)

func init() {
	DeclFunc("ext_ProfileTube", ext_ProfileTube, "Tube around the z axis with radius profile R(z) read from a text file "+
		"with two columns z, R (meter, z increasing), interpolated with a natural cubic spline: "+
		"R(z)-thickness <= sqrt(x²+y²) <= R(z) for z inside the profile range. The thickness is measured radially, "+
		"so where the surface is steep (|R'(z)| >> 1, e.g. near the poles of a sphere) the film is thinner along the normal: "+
		"use ext_ProfileHeight or Ellipsoid shells with ext_NormalFromSphere there.")
	DeclFunc("ext_NormalFromProfile", ext_NormalFromProfile, "Sets ext_normal normal to the surfaces "+
		"sqrt(x²+y²) = R(z)+const, with R(z) read from a text file as in ext_ProfileTube")
	DeclFunc("ext_NormalFromGeom", ext_NormalFromGeom, "Sets ext_normal normal to the surface of the current "+
		"geometry (structure tensor smoothed over the given length in meter, ~half the film thickness). Call after SetGeom.")
	DeclFunc("ext_NormalFromFile", ext_NormalFromFile, "Sets ext_normal from an OVF vector file")
	DeclFunc("ext_NormalConfig", ext_NormalConfig, "Magnetization along ext_normal, e.g. m = ext_NormalConfig()")
	DeclVar("ext_AnisUAlongNormal", &AnisUAlongNormal, "Uniaxial anisotropy axis along ext_normal instead of anisU (default=false)")
	DeclVar("ext_DindAlongNormal", &DindAlongNormal, "Interfacial DMI (Dind) with respect to ext_normal instead of the z axis (default=false)")
}

// Normal on GPU, fatal if not set.
func normalGpu(user string) *data.Slice {
	if normal == nil {
		util.Fatal(user, " needs ext_normal: call ext_NormalFromProfile, ext_NormalFromGeom or ext_NormalFromFile first")
	}
	return normal
}

// Axis for the uniaxial anisotropy kernel. Recycle only if recycle is true.
func uniaxialAnisAxis(u *RegionwiseVector) (axis cuda.MSlice, recycle bool) {
	if u == AnisU && AnisUAlongNormal {
		return cuda.ToMSlice(normalGpu("ext_AnisUAlongNormal")), false
	}
	return u.MSlice(), true
}

func GetNormal(dst *data.Slice) {
	data.Copy(dst, normalGpu("ext_normal"))
}

func setNormal(n *data.Slice, desc string) {
	util.Argument(n.NComp() == 3 && n.Size() == Mesh().Size())
	checkNaN(n, desc)
	if normal == nil {
		normal = cuda.NewSlice(3, Mesh().Size())
	}
	data.Copy(normal, n)
	cuda.Normalize(normal, nil)
	invalidateStaircase()
	normalDesc = desc
	LogOut("ext_normal:", desc)
}

// After resizing the mesh the normal does not fit the grid anymore.
func removeNormal() {
	if normal != nil {
		LogErr("mesh changed, removing ext_normal (", normalDesc, "), set it again")
		normal.Free()
		normal = nil
		invalidateStaircase()
	}
}

func loadProfile(fname string) *curvilinear.Profile {
	in, err := httpfs.Open(fname)
	util.FatalErr(err)
	defer in.Close()
	p, err := curvilinear.ReadProfile(in)
	util.FatalErr(err)
	return p
}

func ext_ProfileTube(fname string, thickness float64) Shape {
	util.Argument(thickness > 0)
	p := loadProfile(fname)
	return func(x, y, z float64) bool {
		return p.InShell(x, y, z, thickness)
	}
}

func ext_NormalFromProfile(fname string) {
	SetBusy(true)
	defer SetBusy(false)

	p := loadProfile(fname)
	N := Mesh().Size()
	n := data.NewSlice(3, N)
	v := n.Vectors()
	for iz := 0; iz < N[Z]; iz++ {
		for iy := 0; iy < N[Y]; iy++ {
			for ix := 0; ix < N[X]; ix++ {
				r := Index2Coord(ix, iy, iz)
				if nrm, ok := p.Normal(r[X], r[Y], r[Z]); ok { // undefined on the z axis: left zero
					v[X][iz][iy][ix] = float32(nrm[X])
					v[Y][iz][iy][ix] = float32(nrm[Y])
					v[Z][iz][iy][ix] = float32(nrm[Z])
				}
			}
		}
	}

	zmin, zmax := p.ZRange()
	if Index2Coord(0, 0, 0)[Z] < zmin || Index2Coord(0, 0, N[Z]-1)[Z] > zmax {
		LogErr("ext_NormalFromProfile: profile does not cover the mesh along z, using R'(z)=0 outside [", zmin, ",", zmax, "]")
	}
	setNormal(n, "normal to profile "+path.Base(fname))
}

func ext_NormalFromGeom(smoothing float64) {
	util.Argument(smoothing >= 0)
	if geometry.Gpu().IsNil() {
		util.Fatal("ext_NormalFromGeom: no geometry set, call SetGeom first")
	}
	SetBusy(true)
	defer SetBusy(false)

	c := Mesh().CellSize()
	geom := &curvilinear.Grid{N: Mesh().Size(), Cell: c, Data: geometry.Gpu().HostCopy().Host()[0]}
	cmin := math.Min(c[X], math.Min(c[Y], c[Z])) // remove the staircase over ~1 cell
	nx, ny, nz, undefined := curvilinear.NormalsFromGeometry(geom, cmin, smoothing)
	if undefined > 0 {
		LogErr("ext_NormalFromGeom:", undefined, "cells too far from the surface have no normal, increase the smoothing length")
	}
	n := data.SliceFromArray([][]float32{nx, ny, nz}, Mesh().Size())
	setNormal(n, sprint("normal to geometry, smoothing ", smoothing, " m"))
}

func ext_NormalFromFile(fname string) {
	n := LoadFile(fname)
	if n.NComp() != 3 {
		util.Fatal("ext_NormalFromFile: ", fname, " has ", n.NComp(), " components, need 3")
	}
	setNormal(data.Resample(n, Mesh().Size()), "from file "+path.Base(fname))
}

// Config with m along the normal of the cell containing (x, y, z).
func ext_NormalConfig() Config {
	n := normalGpu("ext_NormalConfig").HostCopy().Vectors()
	N := Mesh().Size()
	c := Mesh().CellSize()
	index := func(x, c float64, n int, shift float64) int {
		i := int(math.Floor((x+shift)/c + 0.5*float64(n-1) + 0.5))
		if i < 0 {
			i = 0
		}
		if i > n-1 {
			i = n - 1
		}
		return i
	}
	return func(x, y, z float64) data.Vector {
		ix := index(x, c[X], N[X], TotalShift)
		iy := index(y, c[Y], N[Y], TotalYShift)
		iz := index(z, c[Z], N[Z], 0)
		return data.Vector{float64(n[X][iz][iy][ix]), float64(n[Y][iz][iy][ix]), float64(n[Z][iz][iy][ix])}
	}
}

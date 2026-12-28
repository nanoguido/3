package engine

// Per-cell uniaxial anisotropy axis, e.g. normal to a curved surface.
//
// anisU is defined per region (max. 256 regions), which cannot describe an
// axis that follows a curved film. The uniaxial anisotropy kernel already
// reads the axis per cell, so these extensions provide that array directly.
// While set, it replaces anisU in the uniaxial anisotropy (Ku1 and Ku2 stay
// region-wise).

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
	anisUCell      *data.Slice // per-cell anisotropy axis on GPU, nil: use anisU
	anisUCellDesc  string
	Ext_AnisU_cell = NewVectorField("ext_anisU_cell", "", "Uniaxial anisotropy axis in use (per cell)", GetAnisUCell)
)

func init() {
	DeclFunc("ext_ProfileTube", ext_ProfileTube, "Tube around the z axis with radius profile R(z) read from a text file "+
		"with two columns z, R (meter, z increasing), interpolated with a natural cubic spline: "+
		"R(z)-thickness <= sqrt(x²+y²) <= R(z) for z inside the profile range. The thickness is measured radially.")
	DeclFunc("ext_AnisUNormalToProfile", ext_AnisUNormalToProfile, "Sets a per-cell uniaxial anisotropy axis normal "+
		"to the surfaces sqrt(x²+y²) = R(z)+const, with R(z) read from a text file as in ext_ProfileTube. "+
		"Replaces anisU until ext_AnisUCellClear() is called.")
	DeclFunc("ext_AnisUNormalToGeom", ext_AnisUNormalToGeom, "Sets a per-cell uniaxial anisotropy axis normal to the "+
		"surface of the current geometry (structure tensor smoothed over the given length in meter, ~half the film "+
		"thickness). Call after SetGeom. Replaces anisU until ext_AnisUCellClear() is called.")
	DeclFunc("ext_AnisUFromFile", ext_AnisUFromFile, "Sets a per-cell uniaxial anisotropy axis from an OVF vector "+
		"file. Replaces anisU until ext_AnisUCellClear() is called.")
	DeclFunc("ext_AnisUCellClear", ext_AnisUCellClear, "Removes the per-cell uniaxial anisotropy axis, anisU is used again")
}

// Axis for the uniaxial anisotropy kernel. Recycle only if recycle is true.
func uniaxialAnisAxis(u *RegionwiseVector) (axis cuda.MSlice, recycle bool) {
	if u == AnisU && anisUCell != nil {
		return cuda.ToMSlice(anisUCell), false
	}
	return u.MSlice(), true
}

func GetAnisUCell(dst *data.Slice) {
	if anisUCell != nil {
		data.Copy(dst, anisUCell)
		return
	}
	u, r := AnisU.Slice()
	if r {
		defer cuda.Recycle(u)
	}
	data.Copy(dst, u)
}

func setAnisUCell(u *data.Slice, desc string) {
	util.Argument(u.NComp() == 3 && u.Size() == Mesh().Size())
	checkNaN(u, desc)
	if anisUCell == nil {
		anisUCell = cuda.NewSlice(3, Mesh().Size())
	}
	data.Copy(anisUCell, u)
	anisUCellDesc = desc
	LogOut("anisotropy axis per cell:", desc)
}

func ext_AnisUCellClear() {
	if anisUCell != nil {
		anisUCell.Free()
		anisUCell = nil
		LogOut("anisotropy axis per cell removed:", anisUCellDesc)
	}
}

// After resizing the mesh the per-cell axis does not fit the grid anymore.
func removeAnisUCell() {
	if anisUCell != nil {
		LogErr("mesh changed, removing per-cell anisotropy axis (", anisUCellDesc, "), set it again")
		ext_AnisUCellClear()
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

func ext_AnisUNormalToProfile(fname string) {
	SetBusy(true)
	defer SetBusy(false)

	p := loadProfile(fname)
	n := Mesh().Size()
	u := data.NewSlice(3, n)
	v := u.Vectors()
	for iz := 0; iz < n[Z]; iz++ {
		for iy := 0; iy < n[Y]; iy++ {
			for ix := 0; ix < n[X]; ix++ {
				r := Index2Coord(ix, iy, iz)
				if nrm, ok := p.Normal(r[X], r[Y], r[Z]); ok { // undefined on the z axis: no anisotropy there
					v[X][iz][iy][ix] = float32(nrm[X])
					v[Y][iz][iy][ix] = float32(nrm[Y])
					v[Z][iz][iy][ix] = float32(nrm[Z])
				}
			}
		}
	}

	zmin, zmax := p.ZRange()
	if Index2Coord(0, 0, 0)[Z] < zmin || Index2Coord(0, 0, n[Z]-1)[Z] > zmax {
		LogErr("ext_AnisUNormalToProfile: profile does not cover the mesh along z, using R'(z)=0 outside [", zmin, ",", zmax, "]")
	}
	setAnisUCell(u, "normal to profile "+path.Base(fname))
}

func ext_AnisUNormalToGeom(smoothing float64) {
	util.Argument(smoothing >= 0)
	if geometry.Gpu().IsNil() {
		util.Fatal("ext_AnisUNormalToGeom: no geometry set, call SetGeom first")
	}
	SetBusy(true)
	defer SetBusy(false)

	c := Mesh().CellSize()
	geom := &curvilinear.Grid{N: Mesh().Size(), Cell: c, Data: geometry.Gpu().HostCopy().Host()[0]}
	cmin := math.Min(c[X], math.Min(c[Y], c[Z])) // remove the staircase over ~1 cell
	nx, ny, nz, undefined := curvilinear.NormalsFromGeometry(geom, cmin, smoothing)
	if undefined > 0 {
		LogErr("ext_AnisUNormalToGeom:", undefined, "cells too far from the surface get no anisotropy, increase the smoothing length")
	}
	u := data.SliceFromArray([][]float32{nx, ny, nz}, Mesh().Size())
	setAnisUCell(u, sprint("normal to geometry, smoothing ", smoothing, " m"))
}

func ext_AnisUFromFile(fname string) {
	u := LoadFile(fname)
	if u.NComp() != 3 {
		util.Fatal("ext_AnisUFromFile: ", fname, " has ", u.NComp(), " components, need 3")
	}
	setAnisUCell(data.Resample(u, Mesh().Size()), "from file "+path.Base(fname))
}

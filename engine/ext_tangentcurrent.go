package engine

// Electric currents along curved films and curvilinear spin-orbit torque.
//
// A current injected along a fixed direction u follows a curved film along
// the projection of u onto the tangent plane,
//
//	t = [u - (u·n) n] / |u - (u·n) n|,
//
// with n = ext_normal. The functions below return such current density maps
// as masks for the J (Zhang-Li) and ext_Jhm (spin-orbit) excitations, e.g.
//
//	J.Add(ext_TangentDir(vector(0, 0, 1)), 1e12)  // |j| = 1e12 A/m² along the film
//	J.Add(ext_TubeCurrentMask(), 2e-3)            // 2 mA along a tube, |j| ∝ 1/R(z)
//
// Spin-orbit torque: ext_Jhm is the charge current density in a heavy-metal
// layer under the film (on the side opposite to n, i.e. inside a tube with
// outward normals). The spin Hall effect injects a spin current along n with
// polarization σ = n × j / |n × j|, which exerts the Slonczewski torque with
// J = |n × j| (the current tangent to the film), Pol = ext_ThetaSH, Lambda
// and EpsilonPrime as for FixedLayer, and FreeLayerThickness (or the mesh
// thickness if zero) as the film thickness. With Lambda = 1 the damping-like
// torque is
//
//	τ_DL = γ ħ θ_SH |j| / (2 e Ms d) m × (σ × m),
//
// and EpsilonPrime = r θ_SH/2 adds a field-like torque r τ_DL (σ × m form).
// Without ext_normal, n = z: on a flat film ext_Jhm = vector(jx, jy, 0)
// gives exactly the usual mumax3 recipe J = vector(0, 0, |j|),
// FixedLayer = z × j/|j|, Pol = θ_SH (FixedLayerPosition = FIXEDLAYER_TOP),
// without touching J, Pol and FixedLayer, so it can be combined with
// Zhang-Li torque from J. The sign of ext_ThetaSH carries the material
// (Pt > 0, Ta and W < 0 in the convention σ = n × j for θ_SH > 0).

import (
	"github.com/mumax/3/cuda"
	"github.com/mumax/3/curvilinear"
	"github.com/mumax/3/data"
	"github.com/mumax/3/script"
	"github.com/mumax/3/util"
)

var (
	Jhm             = NewExcitation("ext_Jhm", "A/m2", "Charge current density in the heavy-metal layer under the film, drives the spin-orbit torque (see ext_ThetaSH)")
	ThetaSH         = NewScalarParam("ext_ThetaSH", "", "Spin Hall angle of the heavy-metal layer for ext_Jhm")
	ZhangLiOneSided = false
	tangentMinTz    = 0.05 // ext_TubeCurrentMask: no current where the film is nearly perpendicular to z
)

func init() {
	DeclFunc("ext_TangentDir", ext_TangentDir, "Unit vector field along the projection of the given direction onto the "+
		"tangent plane of ext_normal (zero outside the magnet and where the direction is normal to the film). "+
		"Use as mask: J.Add(ext_TangentDir(vector(0,0,1)), j)")
	DeclFunc("ext_TangentCurrent", ext_TangentCurrent, "Adds to J a current density of magnitude j (A/m², may depend on t) "+
		"flowing along the film, along the projection of the given direction: J.Add(ext_TangentDir(u), j)")
	DeclFunc("ext_TubeCurrentMask", ext_TubeCurrentMask, "Current density per ampere (1/m²) of a total current along +z "+
		"flowing along a tube around the z axis (ext_normal), with |j| ∝ 1/ρ so that the axial current through every "+
		"z plane is 1 A and the current is tangent and divergence free: j = I/(2πρd)(z + R'(z)ρ̂) for a shell of radial "+
		"thickness d. Use as mask: J.Add(ext_TubeCurrentMask(), I)")
	DeclFunc("ext_TubeCurrent", ext_TubeCurrent, "Adds to J a total current I (ampere, may depend on t) along a tube "+
		"around the z axis: J.Add(ext_TubeCurrentMask(), I)")
	DeclFunc("ext_TubeOerstedMask", ext_TubeOerstedMask, "Oersted field per ampere (T/A) of the current ext_TubeCurrentMask(), "+
		"B = μ0 I_enc(ρ)/(2πρ) φ̂ in every z layer (axial symmetry, slowly varying radius). Use as mask: B_ext.Add(ext_TubeOerstedMask(), I)")
	DeclVar("ext_ZhangLiOneSided", &ZhangLiOneSided, "Zhang-Li torque with one-sided differences next to non-magnetic "+
		"cells (default=false), for currents that cross the staircase of a curved film")
}

// Host copy of ext_normal, set to zero outside the geometry (ext_NormalFromProfile
// defines the normal in every cell): currents flow only in the magnet.
func tangentSetup(user string) (N [3]int, n [3][]float32) {
	N = Mesh().Size()
	h := normalGpu(user).HostCopy().Host()
	if g := geometry.Gpu(); !g.IsNil() {
		geom := g.HostCopy().Host()[0]
		for i, v := range geom {
			if v == 0 {
				h[X][i], h[Y][i], h[Z][i] = 0, 0, 0
			}
		}
	}
	return N, [3][]float32{h[X], h[Y], h[Z]}
}

func index2coord(ix, iy, iz int) [3]float64 {
	r := Index2Coord(ix, iy, iz)
	return [3]float64{r[X], r[Y], r[Z]}
}

func ext_TangentDir(u data.Vector) *data.Slice {
	util.Argument(u.Len() > 0)
	N, n := tangentSetup("ext_TangentDir")
	t := data.NewSlice(3, N)
	tv := t.Host()
	undefined := 0
	for i := range n[X] {
		nrm := [3]float64{float64(n[X][i]), float64(n[Y][i]), float64(n[Z][i])}
		if nrm == [3]float64{} {
			continue
		}
		v, ok := curvilinear.Tangent([3]float64{u[X], u[Y], u[Z]}, nrm)
		if !ok {
			undefined++
			continue
		}
		tv[X][i], tv[Y][i], tv[Z][i] = float32(v[X]), float32(v[Y]), float32(v[Z])
	}
	if undefined > 0 {
		LogErr("ext_TangentDir:", undefined, "cells where the direction is normal to the film carry no current")
	}
	return t
}

func ext_TangentCurrent(u data.Vector, j script.ScalarFunction) {
	J.Add(ext_TangentDir(u), j)
}

func ext_TubeCurrentMask() *data.Slice {
	N, n := tangentSetup("ext_TubeCurrentMask")
	c := Mesh().CellSize()
	jx, jy, jz, skipped := curvilinear.TubeCurrent(N, c, index2coord, n[X], n[Y], n[Z], tangentMinTz)
	if skipped > 0 {
		LogErr("ext_TubeCurrentMask:", skipped, "cells where the film is nearly perpendicular to z carry no current")
	}
	return data.SliceFromArray([][]float32{jx, jy, jz}, N)
}

func ext_TubeCurrent(I script.ScalarFunction) {
	J.Add(ext_TubeCurrentMask(), I)
}

func ext_TubeOerstedMask() *data.Slice {
	N := Mesh().Size()
	c := Mesh().CellSize()
	jz := ext_TubeCurrentMask().Host()[Z]
	bx, by, bz := curvilinear.TubeOersted(N, c, index2coord, jz)
	return data.SliceFromArray([][]float32{bx, by, bz}, N)
}

// Adds the spin-orbit torque of the heavy-metal current ext_Jhm to dst.
func addSpinOrbitTorque(dst *data.Slice) {
	if Jhm.isZero() {
		return
	}
	util.AssertMsg(!ThetaSH.isZero(), "ext_Jhm needs a nonzero spin Hall angle ext_ThetaSH")

	var n cuda.MSlice
	if normal != nil {
		n = cuda.ToMSlice(normal) // not recycled
	} else {
		n = cuda.MakeMSlice(data.NilSlice(3, Mesh().Size()), []float64{0, 0, 1})
	}
	j := Jhm.MSlice()
	defer j.Recycle()
	msat := Msat.MSlice()
	defer msat.Recycle()
	alpha := Alpha.MSlice()
	defer alpha.Recycle()
	theta := ThetaSH.MSlice()
	defer theta.Recycle()
	lambda := Lambda.MSlice()
	defer lambda.Recycle()
	epsPrime := EpsilonPrime.MSlice()
	defer epsPrime.Recycle()
	thickness := FreeLayerThickness.MSlice()
	defer thickness.Recycle()
	cuda.AddSpinOrbitTorque(dst, M.Buffer(), msat, j, n, alpha, theta, lambda, epsPrime, thickness, Mesh())
}

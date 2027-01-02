package engine

// Staircase correction of the exchange (and curvilinear DMI) on voxelized
// curved or oblique films.
//
// On a film whose normal n is not a grid axis, the chains of cells along a
// grid axis c cross the film and end at its top and bottom surfaces. A chain
// of L cells has only L-1 bonds, so the end cells miss half a bond each. For
// the thin-film magnetization (uniform along n) the gradient along c does not
// vanish at these surfaces (only ∂m/∂n does), and the energy of every
// gradient term (exchange and DMI alike) is low by ~1/L. Summed over the
// three axes this is the deficit of ~0.3–0.5/N_t (N_t cells through the
// film) seen in the benchmarks G1–G3; because exchange and DMI are both
// reduced, d = D/√(AK) and ℓ = √(A/K) are both reduced, and skyrmion radii
// come out several 10 % too small.
//
// With ext_StaircaseCorrection = true every bond ending at such a surface
// gets the missing half bond: the weight of the bond between cells i and
// i+e_c is
//
//	w = 1 + ½ τ_i S_i + ½ τ_j S_j,
//
// where S = 1 if the cell is the end of its chain along c at a film surface
// (the neighbor beyond it is empty, but moving one or two cells along the
// tangential projection of e_c stays in the film), S = 0 otherwise (chain
// continues, grid boundary, or lateral film edge, where the natural boundary
// condition ∂m/∂ν = 0 of the discrete chain is the right one). The taper
// τ = min(1, (1-n_c²)/sin²15°) switches the correction off where the chain
// runs along the normal (flat film, chains through the thickness carry only
// ∂m/∂n), so that grid-aligned films are unchanged. The weights are one per
// bond (symmetric), hence the field stays the exact gradient of the energy.
// Demag and all local terms are not affected.

import (
	"fmt"
	"math"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

var (
	StaircaseCorrection = false
	staircaseW          *data.Slice // bond weights on GPU, nil if not computed
	staircaseWarned     bool
	StaircaseWeights    = NewVectorField("ext_StaircaseWeights", "", "Bond weights of ext_StaircaseCorrection "+
		"(bond to the +x, +y, +z neighbor)", func(dst *data.Slice) { data.Copy(dst, staircaseWeights()) })
)

func init() {
	DeclVar("ext_StaircaseCorrection", &StaircaseCorrection, "Half-bond correction of exchange and curvilinear DMI "+
		"at the staircase surfaces of oblique/curved films, from ext_normal (default=false; implies open DMI boundaries)")
}

// staircaseTaperAngle: below this angle between a chain and the normal the correction fades out.
const staircaseTaperAngle = 15 * math.Pi / 180

// invalidateStaircase must be called when the geometry, the normal or the mesh change.
func invalidateStaircase() {
	if staircaseW != nil {
		staircaseW.Free()
		staircaseW = nil
	}
}

// staircaseWeights returns the bond weights on GPU, computing them if needed.
func staircaseWeights() *data.Slice {
	if staircaseW == nil {
		w := computeStaircaseWeights()
		staircaseW = cuda.NewSlice(3, Mesh().Size())
		data.Copy(staircaseW, w)
	}
	return staircaseW
}

func computeStaircaseWeights() *data.Slice {
	nrm := normalGpu("ext_StaircaseCorrection").HostCopy().Vectors()
	N := Mesh().Size()
	c := Mesh().CellSize()
	pbc := Mesh().PBC()
	inside := geomMask()

	// magnetic cell at (possibly out-of-grid) index, wrapping with PBC
	mag := func(i [3]int) bool {
		for k := 0; k < 3; k++ {
			if i[k] < 0 || i[k] >= N[k] {
				if pbc[k] == 0 {
					return false
				}
				i[k] = ((i[k] % N[k]) + N[k]) % N[k]
			}
		}
		return inside(i[X], i[Y], i[Z])
	}
	inGrid := func(i [3]int, k int) bool { return pbc[k] != 0 || (i[k] >= 0 && i[k] < N[k]) }

	sin2 := math.Pow(math.Sin(staircaseTaperAngle), 2)

	// end(i, k, s): ½ τ if cell i is the end of its chain along axis k on side s
	// at a film surface, else 0.
	end := func(i [3]int, k, s int) float64 {
		j := i
		j[k] += s
		if !inGrid(j, k) || mag(j) {
			return 0 // grid boundary or chain continues
		}
		n := [3]float64{float64(nrm[X][i[Z]][i[Y]][i[X]]), float64(nrm[Y][i[Z]][i[Y]][i[X]]), float64(nrm[Z][i[Z]][i[Y]][i[X]])}
		nk := n[k]
		tau := math.Min(1, (1-nk*nk)/sin2)
		if tau <= 0 {
			return 0
		}
		// tangential projection of s e_k
		t := [3]float64{-nk * n[X], -nk * n[Y], -nk * n[Z]}
		t[k] += 1
		tl := math.Sqrt(t[X]*t[X] + t[Y]*t[Y] + t[Z]*t[Z])
		if tl < 1e-6 {
			return 0
		}
		// Surface end if the film continues along the tangential projection t of s e_k:
		// test the cells one and two steps along s t (steps of the cell size along k),
		// also displaced by one step along the normal towards the film interior
		// (which lies on the side -s n_k n of the end cell) against rounding on the
		// staircase. At a lateral edge the film ends along t as well.
		sig := -math.Copysign(1, float64(s)*nk)
		for _, step := range []float64{1, 2} {
			for _, dn := range []float64{0, 1} {
				if dn == 1 && math.Abs(nk) < 1e-3 {
					continue // chain parallel to the film: it can only end at a lateral edge
				}
				var p [3]int
				for q := 0; q < 3; q++ {
					p[q] = i[q] + int(math.Round((float64(s)*step*t[q]/tl+dn*sig*n[q])*c[k]/c[q]))
				}
				if p != i && p != j && mag(p) {
					return 0.5 * tau
				}
			}
		}
		return 0
	}

	w := data.NewSlice(3, N)
	wv := w.Vectors()
	var nEnd, nBond [3]int
	var sumW [3]float64
	for iz := 0; iz < N[Z]; iz++ {
		for iy := 0; iy < N[Y]; iy++ {
			for ix := 0; ix < N[X]; ix++ {
				i := [3]int{ix, iy, iz}
				for k := 0; k < 3; k++ {
					wv[k][iz][iy][ix] = 1
				}
				if !inside(ix, iy, iz) {
					continue
				}
				for k := 0; k < 3; k++ {
					j := i
					j[k]++
					if !inGrid(j, k) || !mag(j) {
						continue
					}
					if j[k] >= N[k] {
						j[k] -= N[k]
					}
					ei, ej := end(i, k, -1), end(j, k, +1)
					if ei > 0 {
						nEnd[k]++
					}
					if ej > 0 {
						nEnd[k]++
					}
					wv[k][iz][iy][ix] = float32(1 + ei + ej)
					nBond[k]++
					sumW[k] += 1 + ei + ej
				}
			}
		}
	}
	for k := 0; k < 3; k++ {
		mean := 1.0
		if nBond[k] > 0 {
			mean = sumW[k] / float64(nBond[k])
		}
		LogOut(fmt.Sprintf("ext_StaircaseCorrection: axis %c: %d bonds, %d surface ends, mean bond weight %.4f", 'x'+k, nBond[k], nEnd[k], mean))
	}
	return w
}

// staircaseCheck reports unsupported combinations.
func staircaseCheck(dmi, bulk bool) {
	if bulk {
		util.Fatal("ext_StaircaseCorrection is not implemented for bulk DMI (Dbulk)")
	}
	if dmi && !DindAlongNormal {
		util.Fatal("ext_StaircaseCorrection with interfacial DMI needs ext_DindAlongNormal = true")
	}
	if dmi && !OpenBC && !staircaseWarned {
		LogErr("ext_StaircaseCorrection: missing neighbors are treated as open boundaries (as with OpenBC = true)")
		staircaseWarned = true
	}
}

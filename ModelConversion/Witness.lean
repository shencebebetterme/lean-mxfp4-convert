import ModelConversion.Audit

/-!
# Small replayable rejection proofs

A mismatching live byte can be witnessed using only two observations.
A padding mismatch needs only the target byte. The kernel computes the
physical addresses from the given dimensions.
-/

namespace ModelConversion

namespace Shape
variable (s : Shape)

abbrev srcSize : Field → Nat
  | .blocks => s.sourceBlocks
  | .scales => s.sourceScales
  | .bias => s.sourceBiases

abbrev dstSize : Field → Nat
  | .blocks => s.targetBlocks
  | .scales => s.targetScales
  | .bias => s.targetBiases

def route (f : Field) : Fin (s.dstSize f) → Option (Fin (s.srcSize f)) :=
  match f with
  | .blocks => fun i =>
    let p := s.targetBlockLayout.point i
    (s.sourceOf p.1).map fun x => s.sourceBlockLayout.slot (x,p.2)
  | .scales => fun i =>
    let p := s.targetScaleLayout.point i
    (s.sourceOf p).map fun x => s.sourceScaleLayout.slot x
  | .bias => fun i =>
    let p := s.targetBiasLayout.point i
    (s.biasOf p.1).map fun x => s.sourceBiasLayout.slot (x,p.2)

end Shape

def Field.fill : Field → UInt8
  | .scales => 127
  | _ => 0

variable {s : Shape}

def Source.field (a : Source s) (f : Field) : Buffer (s.srcSize f) :=
  match f with
  | .blocks => a.blocks
  | .scales => a.scales
  | .bias => a.bias

def Target.field (t : Target s) (f : Field) : Buffer (s.dstSize f) :=
  match f with
  | .blocks => t.blocks
  | .scales => t.scales
  | .bias => t.bias

theorem accepted_byte {a : Source s} {t : Target s} (h : audit a t = none)
    (f : Field) (i : Fin (s.dstSize f)) :
    (t.field f).get i = ((s.route f i).map (a.field f).get).getD f.fill := by
  rw [(a.canonical t).mp ((audit_iff _ _).mp h).2]
  cases f with
  | blocks =>
    simp only [Source.pack, Target.field, Source.field, Layout.write, Buffer.get_build,
      Source.expectedBlock, Shape.route]
    cases s.sourceOf (s.targetBlockLayout.point i).1 <;> rfl
  | scales =>
    simp only [Source.pack, Target.field, Source.field, Layout.write, Buffer.get_build,
      Source.expectedScale, Shape.route]
    cases s.sourceOf (s.targetScaleLayout.point i) <;> rfl
  | bias =>
    simp only [Source.pack, Target.field, Source.field, Layout.write, Buffer.get_build,
      Source.expectedBias, Shape.route]
    cases s.biasOf (s.targetBiasLayout.point i).1 <;> rfl

theorem reject_at (f : Field) (i : Fin (s.dstSize f)) (j : Option (Fin (s.srcSize f)))
    (wanted got : UInt8) (route : s.route f i = j) (ne : got ≠ wanted)
    (a : Source s) (t : Target s)
    (src : (j.map (a.field f).get).getD f.fill = wanted)
    (dst : (t.field f).get i = got) :
    audit a t ≠ none := by
  intro h
  have eq := accepted_byte h f i
  rw [route, src, dst] at eq
  exact ne eq

end ModelConversion

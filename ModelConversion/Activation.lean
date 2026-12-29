import ModelConversion.Meaning

/-!
# Exact affine outputs on finite BF16 activations

Each argument to a multiplication is a multiple of 2⁻¹³³. Expressing the
accumulator in steps of 2⁻²⁶⁶ also accommodates the unrounded products.
-/

namespace ModelConversion

/-- A little-endian BF16 input with 32 lanes per group. -/
structure Activation (groups : Nat) where
  data : Buffer (groups * 32 * 2)

namespace Activation
variable {n : Nat} (x : Activation n)

def atByte (i : Fin (n * 32)) (b : Fin 2) := x.data.get (Layout.join i b)

def Valid : Prop := ∀ i, exponent (x.atByte i 0) (x.atByte i 1) ≠ 255

def invalid := Scan.first fun i => exponent (x.atByte i 0) (x.atByte i 1) == 255

theorem valid_iff : x.invalid = none ↔ x.Valid := by
  simp [invalid, Valid, Scan.none_iff]

def ticks : Vector := fun g j =>
  if hg : g < n then
    let i := Layout.join (⟨g,hg⟩ : Fin n) j
    bias (x.atByte i 0) (x.atByte i 1)
  else 0

end Activation

variable {s : Shape}

/-- Both dots use the same input. The source consumes only its live prefix. -/
def Source.affineBF16 (a : Source s) (r : s.SrcBias) (x : Activation s.cols) : Int :=
  ModelConversion.bias (a.offset (r,0)) (a.offset (r,1)) * 2^133 +
    dot s.groups (a.weights r) x.ticks

def Target.affineBF16 (t : Target s) (r : s.DstBias) (x : Activation s.cols) : Int :=
  ModelConversion.bias (t.offset (r,0)) (t.offset (r,1)) * 2^133 +
    dot s.cols (t.weights r) x.ticks

/-- Finite activations include both signs of zero and BF16 subnormals.
All live outputs agree and every padded row is zero. -/
theorem accepted_bf16 {a : Source s} {t : Target s} (h : audit a t = none)
    (x : Activation s.cols) (hx : x.invalid = none) :
    x.Valid ∧
      (∀ r, t.affineBF16 (s.liveBias r) x = a.affineBF16 r x) ∧
      (∀ r, s.biasOf r = none → t.affineBF16 r x = 0) := by
  have p := ((audit_iff _ _).mp h).2
  refine ⟨(x.valid_iff).mp hx, ?_, ?_⟩
  · intro r
    have eq := p.affine r x.ticks
    rw [Target.affine, Source.affine, p.bias, p.bias] at eq
    rw [Target.affineBF16, Source.affineBF16, p.bias, p.bias, Int.add_left_cancel eq]
  · intro r hr
    have eq := p.pad r hr x.ticks
    have zero : bias 0 0 = 0 := by decide
    rw [Target.affine, p.biasPad r hr, p.biasPad r hr, zero, Int.zero_add] at eq
    rw [Target.affineBF16, p.biasPad r hr, p.biasPad r hr, zero, Int.zero_mul, Int.zero_add]
    exact eq

end ModelConversion

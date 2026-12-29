import ModelConversion.Audit

/-!
# Mathematical meaning of an accepted projection

Use integer multiples of 2⁻¹³³, the smallest positive BF16 subnormal.
All finite FP4 × E8M0 coefficients lie on this grid, including values
outside the finite BF16 range. The semantics has exact accumulation.
-/

namespace ModelConversion

abbrev Lane := Fin 32

def byteOf (k : Lane) : Fin 16 := ⟨k.val / 2, by omega⟩

/-- Even lanes use the low nibble, odd lanes the high nibble. -/
def nibble (b : UInt8) (k : Lane) : Fin 16 :=
  ⟨if k.val % 2 = 0 then b.toNat % 16 else b.toNat / 16,
    by have hb := b.toNat_lt; split <;> omega⟩

theorem nibble_pair (b : UInt8) (j : Fin 16) :
    (nibble b ⟨j.val * 2, by omega⟩).val +
      16 * (nibble b ⟨j.val * 2 + 1, by omega⟩).val = b.toNat := by
  simp only [nibble]
  split <;> split <;> omega

/-- Twice the E2M1 magnitude. The signed zero distinctions survive in
the serialized theorem even though both zeros have the same value here. -/
def twice (q : Fin 16) : Int :=
  let m : Int := match q.val % 8 with
    | 0 => 0 | 1 => 1 | 2 => 2 | 3 => 3 | 4 => 4 | 5 => 6 | 6 => 8 | _ => 12
  if q.val < 8 then m else -m

/-- FP4 × 2^(scale−127) in ticks of 2⁻¹³³. Only finite scales are interpreted. -/
def weight (data scale : UInt8) (l : Lane) : Int :=
  twice (nibble data l) * 2 ^ (scale.toNat + 5)

/-- The two bytes of the addend are little-endian BF16. -/
def bias (lo hi : UInt8) : Int :=
  let e := exponent lo hi
  let f : Int := (lo.toNat % 128 : Nat)
  let v := if e = 0 then f else (128 + f) * 2 ^ (e - 1)
  if hi.toNat < 128 then v else -v

@[simp] theorem weight_zero (l : Lane) : weight 0 127 l = 0 := by
  have h : nibble 0 l = 0 := by
    apply Fin.ext
    simp [nibble]
  simp only [weight, h]
  rfl

/-- A vector and a row are zero-based streams of 32-lane blocks.
Input outside the active row may be arbitrary. -/
abbrev Vector := Nat → Lane → Int

def dot (n : Nat) (w x : Vector) : Int :=
  ((List.range n).map fun i => (List.ofFn (fun j => w i j * x i j)).sum).sum

theorem dot_pad {m n : Nat} (le : m ≤ n)
    (w x : Vector) (h : ∀ i, m ≤ i → ∀ j, w i j = 0) :
    dot n w x = dot m w x := by
  induction le with
  | refl => rfl
  | @step i hi ih =>
    unfold dot at *
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp [h i hi]

variable {s : Shape}

namespace Source
variable (a : Source s)

def weights (r : s.SrcBias) : Vector := fun g j =>
  if h : g < s.groups then
    let p : s.SrcBlock := (r.1,r.2,⟨g,h⟩)
    weight (a.payload (p,byteOf j)) (a.scale p) j
  else 0

def affine (r : s.SrcBias) (x : Vector) : Int :=
  ModelConversion.bias (a.offset (r,0)) (a.offset (r,1)) + dot s.groups (a.weights r) x

end Source

namespace Target
variable (t : Target s)

def weights (r : s.DstBias) : Vector := fun g j =>
  if h : g < s.cols then
    let p : s.DstBlock := (r.1,r.2,⟨g,h⟩)
    weight (t.payload (p,byteOf j)) (t.scale p) j
  else 0

def affine (r : s.DstBias) (x : Vector) : Int :=
  ModelConversion.bias (t.offset (r,0)) (t.offset (r,1)) + dot s.cols (t.weights r) x

variable {t} {a : Source s}

theorem Preserves.weights (h : t.Preserves a) (r : s.SrcBias) :
    t.weights (s.liveBias r) = a.weights r := by
  funext g j
  unfold Target.weights Source.weights
  by_cases hg : g < s.groups
  · have hc : g < s.cols := Nat.lt_of_lt_of_le hg s.groups_le
    rw [dite_eq_left hc, dite_eq_left hg]
    let b : s.SrcBlock := (r.1,r.2,⟨g,hg⟩)
    change weight (t.payload (s.live b, byteOf j)) (t.scale (s.live b)) j = _
    rw [h.block, h.scale]
  · rw [dite_eq_right hg]
    split
    · rename_i hc
      let b : s.DstBlock := ((s.liveBias r).1,(s.liveBias r).2,⟨g,hc⟩)
      have hb : s.sourceOf b = none := by simp [Shape.sourceOf, Shape.srcGroup, b, hg]
      change weight (t.payload (b,byteOf j)) (t.scale b) j = 0
      rw [h.blockPad b hb, h.scalePad b hb, weight_zero]
    · rfl

theorem Preserves.affine (h : t.Preserves a) (r : s.SrcBias) (x : Vector) :
    t.affine (s.liveBias r) x = a.affine r x := by
  unfold Target.affine Source.affine
  rw [h.bias, h.bias, h.weights r, dot_pad s.groups_le]
  intro i hi j
  simp [Source.weights, Nat.not_lt.mpr hi]

theorem Preserves.pad (h : t.Preserves a) (r : s.DstBias)
    (hr : s.biasOf r = none) (x : Vector) : t.affine r x = 0 := by
  have hw : ∀ i, 0 ≤ i → ∀ j, t.weights r i j = 0 := by
    intro i _ j
    unfold Target.weights
    split
    · rename_i hi
      let b : s.DstBlock := (r.1,r.2,⟨i,hi⟩)
      have hb : s.sourceOf b = none := by
        cases e : s.srcRow r.2
        · simp [Shape.sourceOf, b, e]
        · simp [Shape.biasOf, e] at hr
      change weight (t.payload (b,byteOf j)) (t.scale b) j = 0
      rw [h.blockPad b hb, h.scalePad b hb, weight_zero]
    · rfl
  rw [Target.affine, h.biasPad r hr, h.biasPad r hr, dot_pad (Nat.zero_le _) _ x hw]
  rfl

end Target

/-- All experts, both branches, all input vectors. The target dot runs over
every padded group. The result is expressed in the original row order. -/
theorem accepted_mlp1 {a : Source s} {t : Target s} (h : audit a t = none)
    (e : s.Expert) (r : Fin s.width) (x : Vector) :
    t.affine (e, ⟨r.val, by have := s.width_le; rw [s.rows_eq]; omega⟩) x =
      a.affine (e, ⟨2 * r.val, by omega⟩) x ∧
    t.affine (e, ⟨s.half + r.val, by have := s.width_le; rw [s.rows_eq]; omega⟩) x =
      a.affine (e, ⟨2 * r.val + 1, by omega⟩) x := by
  have p := ((audit_iff _ _).mp h).2
  have gate := p.affine (e, ⟨2 * r.val, by omega⟩) x
  have up := p.affine (e, ⟨2 * r.val + 1, by omega⟩) x
  have ge : (2 * r.val) % 2 = 0 := by omega
  have go : (2 * r.val + 1) % 2 ≠ 0 := by omega
  have dg : (2 * r.val) / 2 = r.val := by omega
  have du : (2 * r.val + 1) / 2 = r.val := by omega
  simp only [Shape.liveBias, Shape.dstRow, ge, go, ↓reduceIte, dg, du] at gate up
  exact ⟨gate,up⟩

end ModelConversion

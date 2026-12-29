import ModelConversion.Image

/-!
# Acceptance from physical row and scale tile checks

Compare full FP4 rows as packed words and each four consecutive E8M0
codes as one 32-bit word. The bit proofs below cover all bytes of the
selected fields, including high zero bytes and both kinds of padding.
-/

namespace ModelConversion.Image

open Literal (byte word)

private theorem byte_bit (x i k : Nat) (h : k < 8) :
    (byte x i).toNat.testBit k = x.testBit (8 * i + k) := by
  rw [byte, UInt8.toNat_ofNat', show 256 = (2 : Nat)^8 by decide, Nat.mod_mod,
      Nat.testBit_mod_two_pow, decide_eq_true h, Bool.true_and, Nat.testBit_shiftRight]

private theorem byte_ext (x y i j : Nat)
    (h : ∀ k, k < 8 → x.testBit (8*i + k) = y.testBit (8*j + k)) :
    byte x i = byte y j := by
  apply UInt8.toNat_inj.mp
  apply Nat.eq_of_testBit_eq
  intro k
  by_cases hk : k < 8
  · rw [byte_bit _ _ _ hk, byte_bit _ _ _ hk, h _ hk]
  · have bound : (256 : Nat) ≤ 2^k := Nat.pow_le_pow_right (show 0 < 2 by decide) (show 8 ≤ k by omega)
    rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (byte x i).toNat_lt bound),
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (byte y j).toNat_lt bound)]

private def appendBytes (lo width hi : Nat) :=
  lo % (2 ^ (8 * width)) ||| (hi <<< (8 * width))

private theorem low (lo width hi i : Nat) (lt : i < width) :
    byte (appendBytes lo width hi) i = byte lo i := by
  apply byte_ext
  intro k hk
  have h : 8*i + k < 8*width := by omega
  simp only [appendBytes, Nat.testBit_or, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft,
    decide_eq_true h, decide_eq_false (Nat.not_le_of_gt h), Bool.true_and, Bool.false_and,
    Bool.or_false]

private theorem high (lo width hi i : Nat) (ge : width ≤ i) :
    byte (appendBytes lo width hi) i = byte hi (i - width) := by
  apply byte_ext
  intro k _
  have h : 8*width ≤ 8*i + k := by omega
  simp only [appendBytes, Nat.testBit_or, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft,
    decide_eq_false (Nat.not_lt_of_ge h), decide_eq_true h, Bool.true_and, Bool.false_and,
    Bool.false_or, show 8*i + k - 8*width = 8*(i-width)+k by omega]

private def fill (b : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => appendBytes b 1 (fill b n)

private theorem filled (b n i : Nat) (lt : i < n) : byte (fill b n) i = UInt8.ofNat b := by
  induction n generalizing i with
  | zero => omega
  | succ n ih =>
    rw [fill]
    cases i with
    | zero =>
      rw [low _ _ _ _ (by decide), UInt8.toNat_inj.symm]
      simp [byte, UInt8.toNat_ofNat']
    | succ i => rw [high _ _ _ _ (by omega), ih _ (by omega)]

/-- One selected bit at the beginning of each all-ones byte. -/
private def invalid (x n : Nat) : Nat :=
  x &&& (x >>> 1) &&& (x >>> 2) &&& (x >>> 3) &&& (x >>> 4) &&& (x >>> 5) &&&
    (x >>> 6) &&& (x >>> 7) &&& fill 1 n

private theorem finite (x n i : Nat) (lt : i < n) (h : invalid x n = 0) :
    byte x i ≠ 255 := by
  intro bad
  have full (k : Nat) (hk : k < 8) : x.testBit (8*i + k) = true := by
    rw [← byte_bit x i k hk, bad]
    change ((2:Nat)^8-1).testBit k = true
    rw [Nat.testBit_two_pow_sub_one, decide_eq_true hk]
  have shifted (k : Nat) (hk : k < 8) : (x >>> k).testBit (8*i) = true := by
    rw [Nat.testBit_shiftRight, Nat.add_comm, full k hk]
  have marker : (fill 1 n).testBit (8*i) = true := by
    rw [← Nat.add_zero (8*i), ← byte_bit _ _ _ (by decide), filled _ n i lt]
    decide
  have first : x.testBit (8*i) = true := full 0 (by decide)
  have contradiction : (invalid x n).testBit (8*i) = true := by
    simp only [invalid, Nat.testBit_and, marker, first, shifted 1 (by decide),
      shifted 2 (by decide), shifted 3 (by decide), shifted 4 (by decide), shifted 5 (by decide),
      shifted 6 (by decide), shifted 7 (by decide), Bool.and_self]
  rw [h, Nat.zero_testBit] at contradiction
  contradiction

private theorem zero_above (x width i : Nat) (h : x >>> (8 * width) = 0) (ge : width ≤ i) :
    byte x i = 0 := by
  rw [byte, show 8 * i = 8 * width + 8 * (i-width) by omega, Nat.shiftRight_add, h]
  simp

private structure Values where
  blocks : Nat
  scales : Nat
  bias : Nat

variable (s : Shape) (a t : Image)

private def fromSource (x : s.SrcBias) : Values :=
  let i := srcIndex s x
  ⟨a.blocks i, appendBytes (a.scales i) s.groups (fill 127 (s.cols - s.groups)), a.bias i⟩

private def expected (y : s.DstBias) : Values :=
  match s.biasOf y with
  | some x => fromSource s a x
  | none => ⟨0, fill 127 s.cols, 0⟩

private def column (y : s.DstBias) (packed c : Nat) :=
  decide (word (t.scales (tileBase s y + c)) 4 (tileWord s y) = word packed 4 c)

private def check (y : s.DstBias) : Bool :=
  let i := dstIndex s y
  let v := expected s a y
  decide (t.blocks i = v.blocks ∧ v.blocks >>> (8 * (s.groups * 16)) = 0 ∧
    t.bias i = v.bias ∧ exponent (byte v.bias 0) (byte v.bias 1) ≠ 255 ∧
    invalid v.scales s.cols = 0) &&
  scan (column s t y v.scales) 0 s.colTiles

private def targetRows := (Layout.linear s.experts).axes (Layout.linear s.rows)

/-- Verify one physical target row. All columns and both bias bytes are covered. -/
def rowAt (i : Nat) : Bool :=
  if h : i < s.experts * s.rows then check s a t ((targetRows s).point ⟨i,h⟩) else false

private structure Matches (y : s.DstBias) (v : Values) : Prop where
  blocks : t.blocks (dstIndex s y) = v.blocks
  zero : v.blocks >>> (8 * (s.groups * 16)) = 0
  bias : t.bias (dstIndex s y) = v.bias
  validBias : exponent (byte v.bias 0) (byte v.bias 1) ≠ 255
  validScale (g : Fin s.cols) : byte v.scales g.val ≠ 255
  scales (g : Fin s.cols) :
    (t.target s).scale (y.1,y.2,g) = byte v.scales g.val

private theorem scales_match (y : s.DstBias) (packed : Nat)
    (h : scan (column s t y packed) 0 s.colTiles) (g : Fin s.cols) :
    (t.target s).scale (y.1,y.2,g) = byte packed g.val := by
  have glt : g.val < s.colTiles * 4 := g.isLt
  have hw := checked _ _ _ h (g.val / 4) (Nat.zero_le _) (by omega)
  simp only [column, decide_eq_true_eq] at hw
  let j : Fin 4 := ⟨g.val % 4, by omega⟩
  have b := Literal.byte_word packed (g.val / 4) j
  rw [show g.val / 4 * 4 + j.val = g.val by dsimp [j]; omega] at b
  rw [targetScale, b, ← hw]
  exact Literal.byte_word _ _ j

private theorem covered (h : OnRange (rowAt s a t) 0 (s.experts * s.rows))
    (y : s.DstBias) : Matches s t y (expected s a y) := by
  let i := (targetRows s).slot y
  have hv := h i.val (Nat.zero_le _) (by simp)
  rw [rowAt, dite_eq_left i.isLt] at hv
  change check s a t ((targetRows s).point ((targetRows s).slot y)) = true at hv
  rw [(targetRows s).point_slot] at hv
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at hv
  obtain ⟨⟨blocks, zero, bias, validBias, validScales⟩, cols⟩ := hv
  exact ⟨blocks, zero, bias, validBias, fun g => finite _ _ g.val g.isLt validScales,
    scales_match s t y _ cols⟩

private theorem padding (y : s.DstBlock) (h : s.sourceOf y = none) :
    s.biasOf (y.1,y.2.1) = none ∨ s.groups ≤ y.2.2.val := by
  by_cases lt : y.2.2.val < s.groups
  · left
    cases hr : s.srcRow y.2.1 with
    | none => simp [Shape.biasOf, hr]
    | some i => simp [Shape.sourceOf, hr, Shape.srcGroup, lt] at h
  · exact Or.inr (by omega)

theorem accepted (h : OnRange (rowAt s a t) 0 (s.experts * s.rows)) :
    audit (a.source s) (t.target s) = none := by
  have all := covered s a t h
  have live (x : s.SrcBias) : Matches s t (s.liveBias x) (fromSource s a x) := by
    simpa only [expected, Shape.bias_live] using all (s.liveBias x)
  have scale (x : s.SrcBlock) :
      byte (fromSource s a (x.1,x.2.1)).scales (s.dstGroup x.2.2).val =
        (a.source s).scale x := by
    rw [sourceScale]
    exact low _ _ _ _ x.2.2.isLt
  apply (audit_iff _ _).mpr
  constructor
  · constructor
    · intro x
      rw [← scale x]
      exact (live (x.1,x.2.1)).validScale _
    · intro x
      rw [Source.biasExp, sourceBias, sourceBias]
      exact (live x).validBias
  · constructor
    · intro x j
      rw [targetBlock, sourceBlock]
      exact congrArg (fun n => byte n (x.2.2.val * 16 + j.val)) (live (x.1,x.2.1)).blocks
    · intro x
      exact ((live (x.1,x.2.1)).scales (s.dstGroup x.2.2)).trans (scale x)
    · intro x j
      rw [targetBias, sourceBias]
      exact congrArg (fun n => byte n j.val) (live x).bias
    · intro y pad j
      rw [targetBlock, (all (y.1,y.2.1)).blocks]
      rcases padding s y pad with row | col
      · simp [expected, row, byte]
      · exact zero_above _ _ _ (all (y.1,y.2.1)).zero (by omega)
    · intro y pad
      refine ((all (y.1,y.2.1)).scales y.2.2).trans ?_
      cases hr : s.biasOf (y.1,y.2.1) with
      | none =>
        simp only [expected, hr]
        exact filled _ _ _ y.2.2.isLt
      | some x =>
        have ge := (padding s y pad).resolve_left (by simp [hr])
        simp only [expected, hr, fromSource]
        rw [high _ _ _ _ ge, filled _ _ _ (by omega)]
        rfl
    · intro y pad j
      rw [targetBias, (all y).bias]
      simp [expected, pad, byte]

end ModelConversion.Image

import ModelConversion.Deploy

/-!
# Byte preservation across changes of tensor parallelism

Given the same MXFP4 source, two accepted partitions have identical BF16
weight rows after gathering in K order. The partitions can have different
numbers of workers and unrelated boundaries. Equality of exact affine
maps alone would leave the two zero signs ambiguous.
-/

namespace ModelConversion.Deploy

private def magnitude (e f : Nat) :=
  if e = 0 then f else (128 + f) * 2^(e - 1)

private theorem separate {e e' f f' : Nat} (he : e < e') (hf : f < 128) :
    magnitude e f < magnitude e' f' := by
  unfold magnitude
  rw [ite_eq_right (show e' ≠ 0 by omega)]
  by_cases hz : e = 0
  · rw [ite_eq_left hz]
    exact Nat.lt_of_lt_of_le (show f < 128 + f' by omega)
      (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by decide)))
  rw [ite_eq_right hz]
  have carry : 256 * 2^(e - 1) = 128 * 2^e := by
    calc
      _ = 128 * (2^(e - 1) * 2) := by omega
      _ = _ := by rw [← Nat.pow_succ, show (e - 1).succ = e by omega]
  apply Nat.lt_of_lt_of_le
    (Nat.mul_lt_mul_of_pos_right (show 128 + f < 256 by omega)
      (Nat.pow_pos (by decide) : 0 < 2^(e - 1)))
  rw [carry]
  exact Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by decide) (by omega))

private theorem sign_magnitude (lo hi : UInt8) :
    bias lo hi =
      let m : Int := magnitude (exponent lo hi) (lo.toNat % 128)
      if hi.toNat < 128 then m else -m := by
  unfold magnitude bias
  by_cases z : exponent lo hi = 0 <;> simp [z]

private def interpret (b : UInt8 × UInt8) :=
  (bias b.1 b.2, decide (b.2.toNat < 128))

private theorem unique_word (x y : UInt8 × UInt8) (eq : interpret x = interpret y) : x = y := by
  obtain ⟨a, b⟩ := x
  obtain ⟨c, d⟩ := y
  have sign : b.toNat < 128 ↔ d.toNat < 128 := by
    have hs : decide (b.toNat < 128) = decide (d.toNat < 128) := congrArg Prod.snd eq
    exact decide_eq_decide.mp hs
  have val : bias a b = bias c d := congrArg Prod.fst eq
  rw [sign_magnitude, sign_magnitude] at val
  have same : magnitude (exponent a b) (a.toNat % 128) =
      magnitude (exponent c d) (c.toNat % 128) := by
    by_cases s : b.toNat < 128 <;> simpa only [← sign, s, ↓reduceIte, Int.neg_inj, Int.ofNat_inj] using val
  have e : exponent a b = exponent c d := by
    rcases Nat.lt_trichotomy (exponent a b) (exponent c d) with h | h | h
    · exact (Nat.ne_of_lt (separate h (by omega)) same).elim
    · exact h
    · exact (Nat.ne_of_lt (separate h (by omega)) same.symm).elim
  have f : a.toNat % 128 = c.toNat % 128 := by
    rw [e] at same
    unfold magnitude at same
    split at same
    · exact same
    · exact Nat.add_left_cancel (Nat.mul_right_cancel (Nat.pow_pos (by decide)) same)
  have := a.toNat_lt
  have := b.toNat_lt
  have := c.toNat_lt
  have := d.toNat_lt
  unfold exponent at e
  apply Prod.ext <;> apply UInt8.toNat_inj.mp <;> simp only <;> omega

def rowBytes {s : Shape} (r : s.SrcBias) (ps : List Shard) : List (UInt8 × UInt8) :=
  ps.flatMap fun p => (List.range p.width).map fun i =>
    let pos := position p r i * 2
    (Literal.byte p.weights pos, Literal.byte p.weights (pos + 1))

private def expected {s : Shape} (a : Literal) (r : s.SrcBias) (k : Nat) :=
  (packed a r k, decide ((nibble (payload a r k) (laneOf k)).val < 8))

private theorem gathered {s : Shape} (a : Literal) (r : s.SrcBias) (ps : List Shard)
    (start : Nat) (ok : checkParts s a start ps) :
    (rowBytes r ps).map interpret = (assignments start ps).map (expected a r) := by
  induction ps generalizing start with
  | nil => rfl
  | cons p ps ih =>
    rw [checkParts, Bool.and_eq_true] at ok
    rw [rowBytes, List.flatMap_cons, List.map_append, assignments, List.map_append]
    congr 1
    · rw [List.range'_eq_map_range, List.map_map, List.map_map]
      apply List.map_congr_left
      intro i hi
      have cell := checkedLane ok.1 r i (List.mem_range.mp hi)
      exact Prod.ext cell.2.2 (decide_eq_decide.mpr cell.2.1.symm)
    · exact ih _ ok.2

private theorem decoded {t : Trace} (h : matrix t) (r : t.shape.SrcBias) :
    (rowBytes r t.shards).map interpret =
      (List.range (t.shape.groups * 32)).map (expected t.source r) := by
  rw [gathered t.source r t.shards 0 (Bool.and_eq_true _ _ |>.mp h).2, coverage h]

/-- Repartitioning a common source preserves every BF16 encoding, including ±0. -/
theorem repartition {t u : Trace} (h : matrix t) (h' : matrix u)
    (shape : u.shape = t.shape) (src : u.source = t.source) (r : t.shape.SrcBias) :
    rowBytes r t.shards = rowBytes r u.shards := by
  have ok : matrix { t with shards := u.shards } := by
    rw [matrix, shape, src] at h'
    exact h'
  apply (List.map_inj_right unique_word).mp
  exact (decoded h r).trans (decoded ok r).symm

end ModelConversion.Deploy

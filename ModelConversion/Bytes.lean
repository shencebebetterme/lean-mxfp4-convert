import ModelConversion.Layout

/-!
A verified packed byte writer and first-failure search. The executable loops
run in forward order with no construction of lists of offsets.
-/

namespace ModelConversion

structure Buffer (n : Nat) where
  bytes : ByteArray
  size : bytes.size = n

namespace Buffer

variable {n : Nat}

def get (a : Buffer n) (k : Fin n) : UInt8 :=
  a.bytes[k.val]'(by rw [a.size]; exact k.isLt)

@[ext] theorem ext {a b : Buffer n} (h : ∀ k, a.get k = b.get k) : a = b := by
  have e : a.bytes = b.bytes := by
    apply ByteArray.ext_getElem (a.size.trans b.size.symm)
    intro i hi _
    exact h ⟨i, by rwa [← a.size]⟩
  cases a; cases b
  simp only at e
  cases e
  rfl

private def fill (f : Fin n → UInt8) (dst : ByteArray) : ByteArray :=
  if h : dst.size < n then fill f (dst.push (f ⟨dst.size,h⟩)) else dst
termination_by n - dst.size
decreasing_by simp; omega

private theorem fill_spec (f : Fin n → UInt8) (dst : ByteArray)
    (bound : dst.size ≤ n)
    (seen : ∀ k : Fin n, k.val < dst.size → dst[k.val]! = f k) :
    (fill f dst).size = n ∧ ∀ k : Fin n, (fill f dst)[k.val]! = f k := by
  rw [fill]
  split
  · apply fill_spec
    · simp; omega
    · intro k h
      simp only [ByteArray.size_push] at h
      rw [ByteArray.getElem!_push]
      split
      · exact congrArg f (Fin.ext (by dsimp; omega))
      · exact seen k (by omega)
  · exact ⟨by omega, fun k => seen k (by omega)⟩
termination_by n - dst.size
decreasing_by simp; omega

def build (f : Fin n → UInt8) : Buffer n :=
  ⟨fill f (.emptyWithCapacity n),
    (fill_spec f (.emptyWithCapacity n) (Nat.zero_le n)
      (fun _ h => (Nat.not_lt_zero _ h).elim)).1⟩

@[simp] theorem get_build (f : Fin n → UInt8) (k : Fin n) : (build f).get k = f k := by
  unfold get
  rw [← getElem!_pos]
  exact (fill_spec f (.emptyWithCapacity n) (Nat.zero_le n)
    (fun _ h => (Nat.not_lt_zero _ h).elim)).2 k

end Buffer

namespace Layout
variable {α : Type} {n : Nat} (l : Layout α n)

def read (b : Buffer n) (x : α) := b.get (l.slot x)
def write (f : α → UInt8) := Buffer.build (fun i => f (l.point i))

@[simp] theorem read_write (f : α → UInt8) (x : α) : l.read (l.write f) x = f x := by
  simp [read, write, l.point_slot]

theorem ext {a b : Buffer n} (h : ∀ x, l.read a x = l.read b x) : a = b := by
  apply Buffer.ext
  intro i
  simpa only [read, l.slot_point] using h (l.point i)

theorem write_read (b : Buffer n) : l.write (l.read b) = b :=
  l.ext fun x => l.read_write _ x

end Layout

namespace Scan
variable {n : Nat}

def fromSlot (bad : Fin n → Bool) (start : Nat) : Option (Fin n) :=
  if h : start < n then
    if bad ⟨start,h⟩ then some ⟨start,h⟩ else fromSlot bad (start + 1)
  else none
termination_by n - start

theorem spec (bad : Fin n → Bool) (start : Nat) :
    match fromSlot bad start with
    | none => ∀ i : Fin n, start ≤ i.val → bad i = false
    | some j => start ≤ j.val ∧ bad j = true ∧
        ∀ i : Fin n, start ≤ i.val → i.val < j.val → bad i = false := by
  rw [fromSlot]
  by_cases h : start < n
  · rw [dite_eq_left h]
    by_cases h0 : bad ⟨start,h⟩ = true
    · rw [ite_eq_left h0]
      exact ⟨Nat.le_refl _, h0, fun _ le lt => (Nat.not_lt_of_ge le lt).elim⟩
    · rw [ite_eq_right h0]
      have ih := spec bad (start + 1)
      have first : ∀ i : Fin n, i.val = start → bad i = false := by
        intro i hi; cases i; simp only at hi; subst start; simp_all
      cases he : fromSlot bad (start + 1) with
      | none =>
        rw [he] at ih
        intro i h
        by_cases hi : i.val = start
        · exact first _ hi
        · exact ih _ (by omega)
      | some j =>
        rw [he] at ih
        obtain ⟨le, hj, prev⟩ := ih
        refine ⟨by omega, hj, fun i h lt => ?_⟩
        by_cases hi : i.val = start
        · exact first _ hi
        · exact prev _ (by omega) lt
  · rw [dite_eq_right h]
    intro i h; omega
termination_by n - start

def first (bad : Fin n → Bool) := fromSlot bad 0

theorem none_iff (bad : Fin n → Bool) : first bad = none ↔ ∀ i, bad i = false := by
  have hs := spec bad 0
  unfold first
  cases h : fromSlot bad 0 with
  | none =>
    rw [h] at hs
    exact ⟨fun _ i => hs i (Nat.zero_le _), fun _ => rfl⟩
  | some j =>
    rw [h] at hs
    constructor
    · intro hn; cases hn
    · intro f; have := f j; rw [hs.2.1] at this; contradiction

theorem earliest (bad : Fin n → Bool) {j : Fin n} (h : first bad = some j) :
    bad j = true ∧ ∀ i : Fin n, i.val < j.val → bad i = false := by
  have hs := spec bad 0
  unfold first at h
  rw [h] at hs
  exact ⟨hs.2.1, fun i => hs.2.2 i (Nat.zero_le _)⟩

end Scan
end ModelConversion

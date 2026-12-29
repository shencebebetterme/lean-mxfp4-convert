import Std

/-!
# Index arithmetic for serialized MXFP4 expert parameters

Source rows interleave the two projections. Target rows have two separate,
equally padded halves. Only the scale field is in 128 × 4 tiles.
-/

namespace ModelConversion

/-- A finite set of coordinates has exactly one coordinate per storage slot. -/
structure Layout (α : Type) (n : Nat) where
  slot : α → Fin n
  point : Fin n → α
  point_slot (x : α) : point (slot x) = x
  slot_point (i : Fin n) : slot (point i) = i

namespace Layout

variable {α β : Type} {m n : Nat}

theorem injective (l : Layout α n) {x y : α} (h : l.slot x = l.slot y) : x = y := by
  simpa only [l.point_slot] using congrArg l.point h

def join (i : Fin m) (j : Fin n) : Fin (m * n) :=
  ⟨i.val * n + j.val, by
    have h := Nat.mul_le_mul_right n i.isLt
    rw [Nat.succ_mul] at h
    omega⟩

def split (k : Fin (m * n)) : Fin m × Fin n :=
  have hn : 0 < n := by
    exact (Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) k.isLt))
  (⟨k.val / n, (Nat.div_lt_iff_lt_mul hn).mpr k.isLt⟩,
    ⟨k.val % n, Nat.mod_lt _ hn⟩)

@[simp] theorem split_join (i : Fin m) (j : Fin n) : split (join i j) = (i, j) := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) j.isLt
  apply Prod.ext <;> apply Fin.ext <;> simp only [join, split]
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt j.isLt, Nat.zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt j.isLt]

@[simp] theorem join_split (i : Fin (m * n)) : join (split i).1 (split i).2 = i := by
  apply Fin.ext
  simp only [join, split, Nat.mul_comm _ n, Nat.div_add_mod]

def axes (a : Layout α m) (b : Layout β n) : Layout (α × β) (m * n) where
  slot p := join (a.slot p.1) (b.slot p.2)
  point j := (a.point (split j).1, b.point (split j).2)
  point_slot p := by simp [a.point_slot, b.point_slot]
  slot_point j := by simp [a.slot_point, b.slot_point]

def linear (n : Nat) : Layout (Fin n) n where
  slot i := i
  point i := i
  point_slot _ := rfl
  slot_point _ := rfl

end Layout

/-- Within a tile, quotient and remainder select rows in groups of 32.
The same mapping is documented in NVIDIA's 128×4 scale layout guide. -/
def tile : Layout (Fin 128 × Fin 4) (128 * 4) where
  slot x := ⟨x.1.val % 32 * 16 + x.1.val / 32 * 4 + x.2.val, by omega⟩
  point i := (⟨i.val % 16 / 4 * 32 + i.val / 16, by omega⟩, ⟨i.val % 4, by omega⟩)
  point_slot _ := by apply Prod.ext <;> apply Fin.ext <;> dsimp only <;> omega
  slot_point _ := by apply Fin.ext; dsimp only; omega

/-- [tile row, tile column, row % 32, row / 32 mod 4, column % 4]. -/
def tiled (m n : Nat) : Layout (Fin (m * 128) × Fin (n * 4)) (m * n * (128 * 4)) where
  slot x :=
    let (a, i) := Layout.split x.1
    let (b, j) := Layout.split x.2
    Layout.join (Layout.join a b) (tile.slot (i, j))
  point k :=
    let (t, u) := Layout.split k
    let (a, b) := Layout.split t
    let (i, j) := tile.point u
    (Layout.join a i, Layout.join b j)
  point_slot x := by simp [tile.point_slot]
  slot_point k := by simp [tile.slot_point]

/-- Dimensions are experts, live rows in **one** branch and groups of 32. -/
structure Shape where
  experts : Nat
  width : Nat
  groups : Nat
  deriving Repr, DecidableEq

namespace Shape
variable (s : Shape)

def rowTiles := (s.width + 63) / 64
def colTiles := (s.groups + 3) / 4
def half := s.rowTiles * 64
def rows := s.rowTiles * 128
def cols := s.colTiles * 4

theorem rows_eq : s.rows = s.half * 2 := by unfold rows half; omega
theorem width_le : s.width ≤ s.half := by unfold half rowTiles; omega
theorem groups_le : s.groups ≤ s.cols := by unfold cols colTiles; omega

/-- An even row is a gate. An odd row is its matching up projection. -/
def dstRow (i : Fin (s.width * 2)) : Fin s.rows :=
  ⟨if i.val % 2 = 0 then i.val / 2 else s.half + i.val / 2, by
    have := s.rows_eq
    have := s.width_le
    split <;> omega⟩

def srcRow (r : Fin s.rows) : Option (Fin (s.width * 2)) :=
  if hg : r.val < s.width then some ⟨r.val * 2, by omega⟩
  else if hu : s.half ≤ r.val ∧ r.val < s.half + s.width then
    some ⟨(r.val - s.half) * 2 + 1, by omega⟩
  else none

@[simp] theorem read_row (i : Fin (s.width * 2)) : s.srcRow (s.dstRow i) = some i := by
  have := s.width_le
  simp only [dstRow, srcRow]
  (repeat' split) <;> simp only [Option.some.injEq, Fin.ext_iff, reduceCtorEq] <;> omega

theorem row_iff (r : Fin s.rows) (i : Fin (s.width * 2)) :
    s.srcRow r = some i ↔ s.dstRow i = r := by
  refine ⟨fun h => ?_, fun h => h ▸ s.read_row i⟩
  apply Fin.ext
  simp only [srcRow] at h
  simp only [dstRow]
  (repeat' split at h) <;> split <;> simp only [Option.some.injEq, Fin.ext_iff, reduceCtorEq] at h <;> omega

theorem pad_iff (r : Fin s.rows) : s.srcRow r = none ↔
    (s.width ≤ r.val ∧ r.val < s.half) ∨ s.half + s.width ≤ r.val := by
  have := s.width_le
  unfold srcRow
  (repeat' split) <;> simp <;> omega

def dstGroup (j : Fin s.groups) : Fin s.cols :=
  ⟨j.val, Nat.lt_of_lt_of_le j.isLt s.groups_le⟩

def srcGroup (j : Fin s.cols) : Option (Fin s.groups) :=
  if h : j.val < s.groups then some ⟨j.val, h⟩ else none

@[simp] theorem read_group (j : Fin s.groups) :
    s.srcGroup (s.dstGroup j) = some j := by simp [srcGroup, dstGroup]

theorem group_iff (j : Fin s.cols) (i : Fin s.groups) :
    s.srcGroup j = some i ↔ s.dstGroup i = j := by
  have hi := i.isLt
  simp only [srcGroup, dstGroup, Fin.ext_iff]
  split
  · simp [Fin.ext_iff, eq_comm]
  · simp; omega

end Shape
end ModelConversion

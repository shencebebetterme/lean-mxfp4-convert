import ModelConversion.Literal

/-!
# Uneven tensor-parallel loading into transposed BF16 weights

A source projection has E experts, 2H interleaved rows and G groups of 32.
Each rank stores its own contiguous [E,Kᵢ,2H] tensor. Boundaries may split a
group or even a byte. The ordered widths determine the activation slices.
The first rank owns the bias. All other ranks store positive zeros.

The checker examines the physical fields and two observed CPU probes.
The proof of equality for arbitrary inputs uses the physical fields alone.
-/

namespace ModelConversion.Deploy

structure Shard where
  width : Nat
  weights : Nat
  bias : Nat

/-- Flattened [E,2H] outputs, measured in multiples of 2⁻¹³³. -/
structure Probes where
  fullOnes : List Int
  localOnes : List Int
  fullBasis : List Int
  localBasis : List Int
  partialOnes : List (List Int)
  partialBasis : List (List Int)
  deriving DecidableEq

structure Trace where
  shape : Shape
  source : Literal
  shards : List Shard
  lane : Nat
  probes : Probes

open Literal

variable {s : Shape}

/-- BF16 word `i` in a little-endian tensor. -/
def bf (data i : Nat) := bias (byte data (i * 2)) (byte data (i * 2 + 1))

def finite (data i : Nat) := exponent (byte data (i * 2)) (byte data (i * 2 + 1)) ≠ 255

instance (data i : Nat) : Decidable (finite data i) := by unfold finite; infer_instance

def laneOf (k : Nat) : Lane := ⟨k % 32, by omega⟩

def groupOf (r : s.SrcBias) (k : Nat) :=
  r.1.val * (s.width * 2 * s.groups) + (r.2.val * s.groups + k / 32)

def payload (a : Literal) (r : s.SrcBias) (k : Nat) :=
  byte a.blocks (groupOf r k * 16 + (byteOf (laneOf k)).val)

def packed (a : Literal) (r : s.SrcBias) (k : Nat) :=
  weight (payload a r k) (byte a.scales (groupOf r k)) (laneOf k)

def position (p : Shard) (r : s.SrcBias) (i : Nat) :=
  (r.1.val * p.width + i) * (s.width * 2) + r.2.val

def rowOf (r : s.SrcBias) := (Source.biasRows s |>.slot r).val

def localValue (p : Shard) (r : s.SrcBias) (i : Nat) := bf p.weights (position p r i)

/-- Equality of signed magnitudes alone cannot distinguish the two zeros. -/
def sameSign (a : Literal) (p : Shard) (r : s.SrcBias) (k i : Nat) : Prop :=
  ((nibble (payload a r k) (laneOf k)).val < 8 ↔
    (byte p.weights (position p r i * 2 + 1)).toNat < 128)

instance (a : Literal) (p : Shard) (r : s.SrcBias) (k i : Nat) :
    Decidable (sameSign a p r k i) := by unfold sameSign; infer_instance

/-- Activation entries are integers in a common unit. The bias is scaled by
`unit` (one for integer activations, 2¹³³ for BF16 ticks). -/
def reference (t : Trace) (r : t.shape.SrcBias) (unit : Int) (x : Nat → Int) :=
  bf t.source.bias (rowOf r) * unit +
    ((List.range (t.shape.groups * 32)).map fun k => packed t.source r k * x k).sum

def partialSum (p : Shard) (r : s.SrcBias) (unit : Int) (x : Nat → Int) (start : Nat) :=
  bf p.bias (rowOf r) * unit +
    ((List.range p.width).map fun i => localValue p r i * x (start + i)).sum

def reduce (r : s.SrcBias) (unit : Int) (x : Nat → Int) : Nat → List Shard → Int
  | _, [] => 0
  | start, p :: ps => partialSum p r unit x start + reduce r unit x (start + p.width) ps

def combined (t : Trace) (r : t.shape.SrcBias) (unit : Int) (x : Nat → Int) :=
  reduce r unit x 0 t.shards

def basis (lane k : Nat) : Int := if k = lane then 1 else 0

def rows (s : Shape) : List s.SrcBias :=
  (List.finRange (s.experts * (s.width * 2))).map (Source.biasRows s).point

theorem mem_rows (r : s.SrcBias) : r ∈ rows s := by
  exact List.mem_map.mpr ⟨_, List.mem_finRange ((Source.biasRows s).slot r),
    (Source.biasRows s).point_slot _⟩

def partials (s : Shape) (x : Nat → Int) : Nat → List Shard → List (List Int)
  | _, [] => []
  | start, p :: ps =>
      ((rows s).map fun r => partialSum p r 1 x start) :: partials s x (start + p.width) ps

def replay (t : Trace) : Probes :=
  ⟨(rows t.shape).map fun r => reference t r 1 (fun _ => 1),
   (rows t.shape).map fun r => combined t r 1 (fun _ => 1),
   (rows t.shape).map fun r => reference t r 1 (basis t.lane),
   (rows t.shape).map fun r => combined t r 1 (basis t.lane),
   partials t.shape (fun _ => 1) 0 t.shards,
   partials t.shape (basis t.lane) 0 t.shards⟩

def read (r : s.SrcBias) (v : List Int) : Int := v[rowOf r]?.getD 0

private theorem read_rows (r : s.SrcBias) (f : s.SrcBias → Int) :
    read r ((rows s).map f) = f r := by
  have bound : rowOf r < s.experts * (s.width * 2) := (Source.biasRows s |>.slot r).isLt
  unfold read rows
  rw [List.map_map, List.getElem?_eq_getElem (by simpa using bound),
    List.getElem_map, List.getElem_finRange]
  exact congrArg f ((Source.biasRows s).point_slot r)

private theorem read_partials (r : s.SrcBias) (x : Nat → Int) (start : Nat) (ps : List Shard) :
    ((partials s x start ps).map (read r)).sum = reduce r 1 x start ps := by
  induction ps generalizing start with
  | nil => rfl
  | cons p ps ih =>
    rw [partials, List.map_cons, List.sum_cons, read_rows, ih, reduce]

/-- For the actual pre-reduction measurements, both observed reductions agree
with exact sums over ranks. This holds independently of weight correctness. -/
theorem reduction (t : Trace) (h : t.probes = replay t) (r : t.shape.SrcBias) :
    (t.probes.partialOnes.map (read r)).sum = read r t.probes.localOnes ∧
    (t.probes.partialBasis.map (read r)).sum = read r t.probes.localBasis := by
  rw [h]
  simp only [replay, read_partials, read_rows, combined, and_self]


def sourceOK (s : Shape) (a : Literal) : Bool :=
  decide (a.fits s.srcSize) &&
  (List.range s.sourceScales).all (fun i => byte a.scales i != 255) &&
  (rows s).all (fun r => decide (finite a.bias (rowOf r)))

/-- Check finiteness even for a rejected deployment before interpreting probes.
These range scans cover every physical source scale, bias and local BF16 word. -/
def finiteFields (t : Trace) : Bool :=
  sourceOK t.shape t.source &&
  t.shards.all fun p =>
    (List.range (t.shape.experts * (t.shape.width * 2))).all (fun i => decide (finite p.bias i)) &&
    (List.range (t.shape.experts * p.width * (t.shape.width * 2))).all
      (fun i => decide (finite p.weights i))

/-- Diagnostic counts follow the same physical reads as the audit. The first
count includes zero sign changes, the second counts changed mathematical values.
Use on matching extents with finite inputs and destinations. -/
def differences (s : Shape) (a : Literal) : Nat → List Shard → Nat × Nat
  | _, [] => (0, 0)
  | start, p :: ps =>
      (rows s).foldl (fun total r =>
        (List.range p.width).foldl (fun d i =>
          if localValue p r i ≠ packed a r (start + i) then (d.1 + 1, d.2 + 1)
          else if sameSign a p r (start + i) i then d
          else (d.1 + 1, d.2)) total)
        (differences s a (start + p.width) ps)

def checkPart (s : Shape) (a : Literal) (start : Nat) (p : Shard) : Bool :=
  decide (0 < p.width ∧ p.weights >>> (16 * (s.experts * p.width * (s.width * 2))) = 0 ∧
    p.bias = if start = 0 then a.bias else 0) &&
  (rows s).all fun r =>
    (List.range p.width).all fun i =>
      decide (finite p.weights (position p r i) ∧ sameSign a p r (start + i) i ∧
        localValue p r i = packed a r (start + i))

def checkParts (s : Shape) (a : Literal) : Nat → List Shard → Bool
  | _, [] => true
  | start, p :: ps => checkPart s a start p && checkParts s a (start + p.width) ps

def size (ps : List Shard) := (ps.map Shard.width).sum

def matrix (t : Trace) : Bool :=
  decide (0 < t.shape.experts ∧ 0 < t.shape.width ∧ 0 < t.shape.groups ∧
    size t.shards = t.shape.groups * 32) &&
  sourceOK t.shape t.source && checkParts t.shape t.source 0 t.shards

def check (t : Trace) : Bool :=
  matrix t && decide (t.lane < t.shape.groups * 32 ∧ t.probes = replay t)

variable {t : Trace}

theorem fields (h : check t) : matrix t := (Bool.and_eq_true _ _ |>.mp h).1

theorem observations (h : check t) : t.probes = replay t :=
  (of_decide_eq_true (Bool.and_eq_true _ _ |>.mp h).2).2

/-- The original finite-source invariant from the packed conversion. -/
theorem valid (h : matrix t) : (t.source.source t.shape).Valid := by
  have hc := (Bool.and_eq_true _ _ |>.mp (Bool.and_eq_true _ _ |>.mp h).1).2
  simp only [sourceOK, Bool.and_eq_true, List.all_eq_true, List.mem_range,
    bne_iff_ne, decide_eq_true_eq] at hc
  constructor
  · intro x
    simpa only [Source.scale, source, Layout.read, Buffer.get_build] using
      hc.1.2 _ (t.shape.sourceScaleLayout.slot x).isLt
  · intro r
    simp only [Source.biasExp, Source.offset, source, Layout.read, Buffer.get_build]
    exact hc.2 _ (mem_rows r)

def assignments : Nat → List Shard → List Nat
  | _, [] => []
  | start, p :: ps =>
      List.range' start p.width ++ assignments (start + p.width) ps

private theorem assigned (start : Nat) (ps : List Shard) :
    assignments start ps = List.range' start (size ps) := by
  induction ps generalizing start with
  | nil => simp [assignments, size]
  | cons p ps ih =>
    rw [assignments, ih, show size (p :: ps) = p.width + size ps by simp [size]]
    simpa only [Nat.one_mul] using
      (List.range'_append (s := start) (m := p.width) (n := size ps) (step := 1))

private theorem dimensions (h : matrix t) :
    0 < t.shape.experts ∧ 0 < t.shape.width ∧ 0 < t.shape.groups ∧
    size t.shards = t.shape.groups * 32 := by
  simp only [matrix, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1

/-- Rank-local activation intervals cover the original K axis once, in order. -/
theorem coverage (h : matrix t) :
    assignments 0 t.shards = List.range (t.shape.groups * 32) := by
  rw [assigned, (dimensions h).2.2.2, List.range'_eq_map_range]
  simp

private theorem part (h : matrix t) (pre : List Shard) (p : Shard) (post : List Shard)
    (cut : t.shards = pre ++ p :: post) :
    checkPart t.shape t.source (size pre) p := by
  have all := (Bool.and_eq_true _ _ |>.mp h).2
  rw [cut] at all
  suffices ∀ start, checkParts t.shape t.source start (pre ++ p :: post) →
      checkPart t.shape t.source (start + size pre) p by
    simpa only [Nat.zero_add] using this 0 all
  clear all cut
  induction pre with
  | nil =>
    intro start ok
    simpa only [size, List.map_nil, List.sum_nil, Nat.add_zero] using
      (Bool.and_eq_true _ _ |>.mp ok).1
  | cons q pre ih =>
    intro start ok
    simpa only [size, List.map_cons, List.sum_cons, Nat.add_assoc] using
      ih _ (Bool.and_eq_true _ _ |>.mp ok).2

theorem checkedLane {a : Literal} {p : Shard} {start : Nat}
    (ok : checkPart s a start p) (r : s.SrcBias) (i : Nat) (hi : i < p.width) :
    finite p.weights (position p r i) ∧ sameSign a p r (start + i) i ∧
    localValue p r i = packed a r (start + i) := by
  simp only [checkPart, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at ok
  exact ok.2 _ (mem_rows r) _ hi

/-- Every local BF16 word is finite and exact, including its zero sign. -/
theorem lane (h : matrix t) (pre : List Shard) (p : Shard) (post : List Shard)
    (cut : t.shards = pre ++ p :: post) (r : t.shape.SrcBias) (i : Nat) (hi : i < p.width) :
    finite p.weights (position p r i) ∧ sameSign t.source p r (size pre + i) i ∧
    localValue p r i = packed t.source r (size pre + i) :=
  checkedLane (part h pre p post cut) r i hi

private theorem collapse (a : Literal) (r : s.SrcBias) (unit : Int) (x : Nat → Int)
    (start : Nat) (ps : List Shard) (ok : checkParts s a start ps) :
    reduce r unit x start ps =
      (if start = 0 ∧ ps ≠ [] then bf a.bias (rowOf r) * unit else 0) +
      ((assignments start ps).map fun k => packed a r k * x k).sum := by
  induction ps generalizing start with
  | nil => simp [reduce, assignments]
  | cons p ps ih =>
    rw [checkParts, Bool.and_eq_true] at ok
    have hp := of_decide_eq_true (Bool.and_eq_true _ _ |>.mp ok.1).1
    have tail : start + p.width ≠ 0 := by have := hp.1; omega
    have eq : ((List.range p.width).map fun i => localValue p r i * x (start + i)) =
        (List.range' start p.width).map fun k => packed a r k * x k := by
      rw [List.range'_eq_map_range, List.map_map]
      exact List.map_congr_left fun i hi =>
        congrArg (· * x (start + i)) (checkedLane ok.1 r i (List.mem_range.mp hi)).2.2
    rw [reduce, partialSum, eq, ih _ ok.2, assignments, List.map_append, List.sum_append, hp.2.2]
    have zero : bf 0 (rowOf r) = 0 := by
      simp [bf, byte, bias, exponent]
    rw [ite_eq_right (show ¬(start + p.width = 0 ∧ ps ≠ []) from fun h => tail h.1)]
    by_cases hs : start = 0 <;> simp [hs, zero, Int.add_assoc]

/-- No rounding is performed. The checker never calls either side of this
equality on arbitrary inputs. It suffices to check the physical tensors. -/
theorem matrix_sound (h : matrix t) (r : t.shape.SrcBias) (unit : Int) (x : Nat → Int) :
    combined t r unit x = reference t r unit x := by
  have nonempty : t.shards ≠ [] := by
    obtain ⟨_, _, pos, eq⟩ := dimensions h
    intro empty
    simp [empty, size] at eq
    omega
  unfold combined reference
  rw [collapse t.source r unit x 0 t.shards (Bool.and_eq_true _ _ |>.mp h).2,
    coverage h, ite_eq_left ⟨rfl, nonempty⟩]

theorem sound (h : check t) (r : t.shape.SrcBias) (unit : Int) (x : Nat → Int) :
    combined t r unit x = reference t r unit x :=
  matrix_sound (fields h) r unit x

/-- Read the physical source at a global K coordinate using the original
buffer-level `Source.weights` API. -/
theorem packed_at (a : Literal) (r : s.SrcBias) (k : Nat) (hk : k < s.groups * 32) :
    packed a r k = (a.source s).weights r (k / 32) (laneOf k) := by
  rw [Source.weights, dite_eq_left (show k / 32 < s.groups by omega)]
  simp only [Source.payload, Source.scale, source, Layout.read, Buffer.get_build]
  rfl

/-- Reindex an exact sum from a flat K dimension into groups of 32. -/
theorem flatten_dot (n : Nat) (w x : Vector) :
    ((List.range (n * 32)).map fun k => w (k / 32) (laneOf k) * x (k / 32) (laneOf k)).sum =
      dot n w x := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.succ_mul, List.range_add, List.map_append, List.sum_append, ih]
    unfold dot
    rw [List.range_succ (n := n), List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, List.map_map]
    congr 2
    apply List.ext_getElem (by simp)
    intro i h _
    have hi : i < 32 := by simpa using h
    rw [List.getElem_map, List.getElem_range, List.getElem_ofFn]
    simp only [Function.comp_apply, laneOf, show (n * 32 + i) / 32 = n by omega,
      show (n * 32 + i) % 32 = i by omega]

def flatten (x : Vector) (k : Nat) := x (k / 32) (laneOf k)

theorem reference_eq (t : Trace) (r : t.shape.SrcBias) (unit : Int) (x : Vector) :
    reference t r unit (flatten x) =
      bias ((t.source.source t.shape).offset (r, 0)) ((t.source.source t.shape).offset (r, 1)) * unit +
      dot t.shape.groups ((t.source.source t.shape).weights r) x := by
  rw [reference, ← flatten_dot]
  congr 1
  · simp only [Source.offset, source, Layout.read, Buffer.get_build]
    rfl
  · apply congrArg List.sum
    apply List.map_congr_left
    intro k hk
    rw [packed_at _ _ _ (List.mem_range.mp hk)]
    rfl

/-- Exact sharded inference agrees with the original interleaved projection.
This specializes the arbitrary-integer result to activations in BF16 ticks. -/
theorem bf16 (h : matrix t) (r : t.shape.SrcBias) (x : Activation t.shape.cols)
    (hx : x.invalid = none) :
    x.Valid ∧ combined t r (2^133) (flatten x.ticks) = (t.source.source t.shape).affineBF16 r x := by
  refine ⟨(x.valid_iff).mp hx, ?_⟩
  rw [matrix_sound h, reference_eq]
  rfl

/-- The BF16 rank sum and an independently audited packed tile agree over
every live row and finite BF16 input. -/
theorem agrees_tiled (h : matrix t) (dest : Target t.shape)
    (tileOK : audit (t.source.source t.shape) dest = none)
    (r : t.shape.SrcBias) (x : Activation t.shape.cols) (hx : x.invalid = none) :
    combined t r (2^133) (flatten x.ticks) = dest.affineBF16 (t.shape.liveBias r) x :=
  (bf16 h r x hx).2.trans ((accepted_bf16 tileOK x hx).2.1 r).symm

/-- A single observed basis discrepancy disproves universal equivalence. -/
theorem separates (t : Trace) (h : t.probes = replay t)
    (ne : t.probes.localBasis ≠ t.probes.fullBasis) :
    ¬∀ (r : t.shape.SrcBias) (u : Int) (x : Nat → Int), combined t r u x = reference t r u x := by
  intro all
  rw [h] at ne
  exact ne (List.map_congr_left fun r _ => all r 1 (basis t.lane))

/-- Even exact agreement on an all-ones input need not identify a partition. -/
theorem ones (t : Trace) (h : t.probes = replay t)
    (eq : t.probes.localOnes = t.probes.fullOnes) (r : t.shape.SrcBias) :
    combined t r 1 (fun _ => 1) = reference t r 1 (fun _ => 1) := by
  rw [h] at eq
  exact List.map_inj_left.mp eq r (mem_rows r)

end ModelConversion.Deploy

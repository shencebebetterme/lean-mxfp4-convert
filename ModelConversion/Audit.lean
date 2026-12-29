import ModelConversion.Convert

/-!
# Acceptance, completeness and rejection

The checker inspects each actual buffer in physical byte order, comparing
against the expected byte on demand. No second target is materialized.
-/

namespace ModelConversion

private theorem fallback {α : Type} (a b : Option α) :
    (a <|> b) = none ↔ a = none ∧ b = none := by
  cases a <;> simp

namespace Layout
variable {α : Type} {n : Nat} (l : Layout α n)

def find (bad : α → Bool) := Scan.first fun i => bad (l.point i)

theorem find_none (bad : α → Bool) :
    l.find bad = none ↔ ∀ x, bad x = false := by
  rw [find, Scan.none_iff]
  exact ⟨fun h x => by simpa only [l.point_slot] using h (l.slot x), fun h _ => h _⟩

def mismatch (actual : Buffer n) (expected : α → UInt8) :=
  Scan.first fun i => actual.get i != expected (l.point i)

theorem mismatch_none (a : Buffer n) (f : α → UInt8) :
    l.mismatch a f = none ↔ a = l.write f := by
  rw [mismatch, Scan.none_iff]
  simp only [bne_eq_false_iff_eq]
  constructor
  · intro h
    apply Buffer.ext
    intro i
    rw [write, Buffer.get_build, h]
  · intro h i
    rw [h, write, Buffer.get_build]

theorem first_error {actual : Buffer n} {expected : α → UInt8} {i : Fin n}
    (h : l.mismatch actual expected = some i) :
    actual.get i ≠ expected (l.point i) ∧
    ∀ j : Fin n, j.val < i.val → actual.get j = expected (l.point j) := by
  have e := Scan.earliest _ h
  simpa only [bne_iff_ne, bne_eq_false_iff_eq] using e

end Layout

/-- BF16 exponent bits occupy the high bit of the first little-endian byte
and the low seven bits of the next byte. All ones denotes a nonfinite value. -/
def exponent (lo hi : UInt8) : Nat := hi.toNat % 128 * 2 + lo.toNat / 128

inductive Invalid
  | scale (byte : Nat)
  | bias (byte : Nat)
  deriving Repr

variable {s : Shape}

namespace Source
variable (a : Source s)

def biasExp (x : s.SrcBias) := exponent (a.offset (x,0)) (a.offset (x,1))

/-- Require finite E8M0 and BF16 inputs. FP4 E2M1 has no reserved codes. -/
def Valid : Prop :=
  (∀ x, a.scale x ≠ 255) ∧ (∀ x, a.biasExp x ≠ 255)

def biasRows (s : Shape) : Layout s.SrcBias (s.experts * (s.width * 2)) :=
  (Layout.linear s.experts).axes (Layout.linear (s.width * 2))

def invalid : Option Invalid :=
  (s.sourceScaleLayout.find fun x => a.scale x == 255).map
    (fun i => .scale i.val) <|>
  ((biasRows s).find fun x => a.biasExp x == 255).map
    (fun i => .bias (i.val * 2))

theorem valid_iff : a.invalid = none ↔ a.Valid := by
  unfold invalid Valid
  rw [fallback]
  simp [Layout.find_none]

end Source

inductive Field
  | blocks
  | scales
  | bias
  deriving Repr

structure Difference where
  field : Field
  byte : Nat
  actual : UInt8
  expected : UInt8
  expert : Nat
  row : Nat
  group : Option Nat
  sourceByte : Option Nat
  deriving Repr

namespace Target
variable (t : Target s) (a : Source s)

def blockDiff (i : Fin s.targetBlocks) : Difference :=
  let p := s.targetBlockLayout.point i
  ⟨.blocks, i.val, t.blocks.get i, a.expectedBlock p,
    p.1.1.val, p.1.2.1.val, some p.1.2.2.val,
    (s.sourceOf p.1).map fun x => (s.sourceBlockLayout.slot (x,p.2)).val⟩

def scaleDiff (i : Fin s.targetScales) : Difference :=
  let p := s.targetScaleLayout.point i
  ⟨.scales, i.val, t.scales.get i, a.expectedScale p,
    p.1.val, p.2.1.val, some p.2.2.val,
    (s.sourceOf p).map fun x => (s.sourceScaleLayout.slot x).val⟩

def biasDiff (i : Fin s.targetBiases) : Difference :=
  let p := s.targetBiasLayout.point i
  ⟨.bias, i.val, t.bias.get i, a.expectedBias p,
    p.1.1.val, p.1.2.val, none,
    (s.biasOf p.1).map fun x => (s.sourceBiasLayout.slot (x,p.2)).val⟩

def difference : Option Difference :=
  (s.targetBlockLayout.mismatch t.blocks a.expectedBlock).map (t.blockDiff a) <|>
  (s.targetScaleLayout.mismatch t.scales a.expectedScale).map (t.scaleDiff a) <|>
  (s.targetBiasLayout.mismatch t.bias a.expectedBias).map (t.biasDiff a)

theorem exact_iff : t.difference a = none ↔ t.Preserves a := by
  rw [Source.canonical]
  simp only [difference, fallback, Option.map_eq_none_iff, Layout.mismatch_none]
  constructor
  · intro h; exact Target.ext h.1 h.2.1 h.2.2
  · intro h; rw [h]; exact ⟨rfl,rfl,rfl⟩

/-- Any rejection identifies a true differing byte. Within each field,
`Layout.first_error` also supplies the equal physical prefix. -/
theorem genuine {d : Difference} (h : t.difference a = some d) :
    d.actual ≠ d.expected := by
  unfold difference at h
  cases hb : s.targetBlockLayout.mismatch t.blocks a.expectedBlock with
  | some i =>
    rw [hb] at h
    have he : t.blockDiff a i = d := Option.some.inj h
    rw [← he]
    exact (s.targetBlockLayout.first_error hb).1
  | none =>
    rw [hb] at h
    cases hs : s.targetScaleLayout.mismatch t.scales a.expectedScale with
    | some i =>
      rw [hs] at h
      have he : t.scaleDiff a i = d := Option.some.inj h
      rw [← he]
      exact (s.targetScaleLayout.first_error hs).1
    | none =>
      rw [hs] at h
      cases hi : s.targetBiasLayout.mismatch t.bias a.expectedBias with
      | none => rw [hi] at h; contradiction
      | some i =>
        rw [hi] at h
        have he : t.biasDiff a i = d := Option.some.inj h
        rw [← he]
        exact (s.targetBiasLayout.first_error hi).1

end Target

inductive Rejection
  | invalid (i : Invalid)
  | mismatch (d : Difference)
  deriving Repr

def audit (a : Source s) (t : Target s) : Option Rejection :=
  a.invalid.map Rejection.invalid <|> (t.difference a).map Rejection.mismatch

theorem audit_iff (a : Source s) (t : Target s) :
    audit a t = none ↔ a.Valid ∧ t.Preserves a := by
  simp only [audit, fallback, Option.map_eq_none_iff, Source.valid_iff, Target.exact_iff]

theorem accepted_recovers {a : Source s} {t : Target s} (h : audit a t = none) :
    t.unpack = a := t.recovered ((audit_iff _ _).mp h).2

theorem pack_accepted (a : Source s) : audit a a.pack = none ↔ a.Valid := by
  rw [audit_iff]
  exact ⟨And.left, fun h => ⟨h,a.preserves⟩⟩

end ModelConversion

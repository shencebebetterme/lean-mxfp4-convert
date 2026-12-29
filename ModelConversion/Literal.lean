import ModelConversion.Activation
import ModelConversion.Witness

/-!
# Closed certificates for small projections

Both physical images are independent little-endian literals. Compare packed
groups as 128-bit words and biases as 16-bit words to keep kernel replay
small. Prove that these comparisons entail the byte-level audit.
-/

namespace ModelConversion

structure Literal where
  blocks : Nat
  scales : Nat
  bias : Nat

namespace Literal

def byte (data i : Nat) := UInt8.ofNat ((data >>> (8 * i)) % 256)
def word (data width i : Nat) := (data >>> (8 * (i * width))) % 2 ^ (8 * width)

theorem byte_word (data i : Nat) {width : Nat} (j : Fin width) :
    byte data (i * width + j.val) = byte (word data width i) j.val := by
  apply congrArg UInt8.ofNat
  unfold word
  rw [Nat.mul_add, Nat.shiftRight_add]
  simp only [Nat.shiftRight_eq_div_pow]
  have power : 2 ^ (8 * width) = (2 : Nat) ^ (8 * j.val) * 2 ^ (8 * (width - j.val)) := by
    rw [← Nat.pow_add, show 8 * j.val + 8 * (width - j.val) = 8 * width by omega]
  have dvd : 256 ∣ 2 ^ (8 * (width - j.val)) :=
    Nat.pow_dvd_pow 2 (show 8 ≤ 8 * (width - j.val) by omega)
  rw [power, Nat.mod_mul_right_div_self, Nat.mod_mod_of_dvd _ dvd]

def data (p : Literal) : Field → Nat
  | .blocks => p.blocks
  | .scales => p.scales
  | .bias => p.bias

/-- No nonzero bytes beyond the lengths assigned by the projection shape.
Within each field, high zero bytes are restored by the fixed length. -/
def fits (p : Literal) (size : Field → Nat) : Prop :=
  p.blocks >>> (8 * size .blocks) = 0 ∧
  p.scales >>> (8 * size .scales) = 0 ∧
  p.bias >>> (8 * size .bias) = 0

instance (p : Literal) (size : Field → Nat) : Decidable (p.fits size) := by
  unfold fits
  infer_instance

def source (p : Literal) (s : Shape) : Source s :=
  ⟨Buffer.build (fun i => byte p.blocks i.val),
   Buffer.build (fun i => byte p.scales i.val),
   Buffer.build (fun i => byte p.bias i.val)⟩

def target (p : Literal) (s : Shape) : Target s :=
  ⟨Buffer.build (fun i => byte p.blocks i.val),
   Buffer.build (fun i => byte p.scales i.val),
   Buffer.build (fun i => byte p.bias i.val)⟩

theorem source_read (p : Literal) (s : Shape) (f : Field) (i : Fin (s.srcSize f)) :
    ((p.source s).field f).get i = byte (p.data f) i.val := by
  cases f <;> simp [source, Source.field, data]

theorem target_read (p : Literal) (s : Shape) (f : Field) (i : Fin (s.dstSize f)) :
    ((p.target s).field f).get i = byte (p.data f) i.val := by
  cases f <;> simp [target, Target.field, data]

private def groups (s : Shape) :=
  (Layout.linear s.experts).axes ((Layout.linear s.rows).axes (Layout.linear s.cols))

private def rows (s : Shape) :=
  (Layout.linear s.experts).axes (Layout.linear s.rows)

variable (s : Shape) (a t : Literal)

def checkGroup (y : s.DstBlock) : Bool :=
  let packed := word t.blocks 16 ((groups s).slot y).val
  let scale := byte t.scales (s.targetScaleLayout.slot y).val
  match s.sourceOf y with
  | none => decide (packed = 0 ∧ scale = 127)
  | some x =>
    let idx := (s.sourceScaleLayout.slot x).val
    decide (packed = word a.blocks 16 idx ∧ scale = byte a.scales idx ∧ byte a.scales idx ≠ 255)

def checkBias (y : s.DstBias) : Bool :=
  let packed := word t.bias 2 ((rows s).slot y).val
  match s.biasOf y with
  | none => decide (packed = 0)
  | some x =>
    let src := word a.bias 2 ((Source.biasRows s).slot x).val
    decide (packed = src ∧ exponent (byte src 0) (byte src 1) ≠ 255)

private def allSlots {α : Type} {n : Nat} (layout : Layout α n) (p : α → Bool) :=
  (List.finRange n).all fun i => p (layout.point i)

private theorem allSlots_iff {α : Type} {n : Nat} (layout : Layout α n) (p : α → Bool) :
    allSlots layout p ↔ ∀ x, p x := by
  rw [allSlots, List.all_eq_true]
  constructor
  · intro h x
    simpa only [layout.point_slot] using h (layout.slot x) (List.mem_finRange _)
  · exact fun h i _ => h _

def check := allSlots (groups s) (checkGroup s a t) && allSlots (rows s) (checkBias s a t)

private theorem sourceBlock (x : s.SrcBlock) (j : Fin 16) :
    (a.source s).payload (x,j) =
    byte (word a.blocks 16 (s.sourceScaleLayout.slot x).val) j.val := by
  simp only [Source.payload, Layout.read, source, Buffer.get_build]
  exact byte_word _ _ j

private theorem targetBlock (y : s.DstBlock) (j : Fin 16) :
    (t.target s).payload (y,j) =
    byte (word t.blocks 16 ((groups s).slot y).val) j.val := by
  simp only [Target.payload, Layout.read, target, Buffer.get_build]
  exact byte_word _ _ j

private theorem sourceBias (x : s.SrcBias) (j : Fin 2) :
    (a.source s).offset (x,j) =
    byte (word a.bias 2 ((Source.biasRows s).slot x).val) j.val := by
  simp only [Source.offset, Layout.read, source, Buffer.get_build]
  exact byte_word _ _ j

private theorem targetBias (y : s.DstBias) (j : Fin 2) :
    (t.target s).offset (y,j) =
    byte (word t.bias 2 ((rows s).slot y).val) j.val := by
  simp only [Target.offset, Layout.read, target, Buffer.get_build]
  exact byte_word _ _ j

theorem accepted (h : check s a t) : audit (a.source s) (t.target s) = none := by
  rw [check, Bool.and_eq_true, allSlots_iff, allSlots_iff] at h
  obtain ⟨validGroup, validBias⟩ := h
  have live (x : s.SrcBlock) := validGroup (s.live x)
  have offset (x : s.SrcBias) := validBias (s.liveBias x)
  simp only [checkGroup, Shape.source_live, decide_eq_true_eq] at live
  simp only [checkBias, Shape.bias_live, decide_eq_true_eq] at offset
  apply (audit_iff _ _).mpr
  constructor
  · constructor
    · intro x
      simpa only [Source.scale, source, Layout.read, Buffer.get_build] using (live x).2.2
    · intro x
      rw [Source.biasExp, sourceBias, sourceBias]
      exact (offset x).2
  · constructor
    · intro x j
      rw [targetBlock, sourceBlock, (live x).1]
    · intro x
      simpa only [Target.scale, Source.scale, source, target, Layout.read, Buffer.get_build]
        using (live x).2.1
    · intro x j
      rw [targetBias, sourceBias, (offset x).1]
    · intro y pad j
      have g := validGroup y
      simp only [checkGroup, pad, decide_eq_true_eq] at g
      rw [targetBlock, g.1]
      simp [byte]
    · intro y pad
      have g := validGroup y
      simp only [checkGroup, pad, decide_eq_true_eq] at g
      simpa only [Target.scale, target, Layout.read, Buffer.get_build] using g.2
    · intro y pad j
      have b := validBias y
      simp only [checkBias, pad, decide_eq_true_eq] at b
      rw [targetBias, b]
      simp [byte]

/-- A concrete disagreement. The numeric byte equations here can be reduced
by the kernel without evaluating the byte-array writer. -/
theorem rejected (f : Field) (i : Fin (s.dstSize f)) (j : Option (Fin (s.srcSize f)))
    (wanted got : UInt8) (route : s.route f i = j) (ne : got ≠ wanted)
    (src : (j.map fun k => byte (a.data f) k.val).getD f.fill = wanted)
    (dst : byte (t.data f) i.val = got) :
    audit (a.source s) (t.target s) ≠ none := by
  apply reject_at f i j wanted got route ne
  · cases j <;> simp only [Option.map, source_read] at src ⊢ <;> exact src
  · rw [target_read, dst]

/-- The group has identical 16-byte payloads, and the new scale is the
next finite E8M0 code. All three conditions are reduced on the literals. -/
def doubles (x : s.SrcBlock) : Bool :=
  let i := (s.sourceScaleLayout.slot x).val
  let y := s.live x
  let dst := byte t.scales (s.targetScaleLayout.slot y).val
  decide (word t.blocks 16 ((groups s).slot y).val = word a.blocks 16 i ∧
    dst.toNat = (byte a.scales i).toNat + 1 ∧ dst ≠ 255)

theorem doubled (x : s.SrcBlock) (h : doubles s a t x) (j : Lane) :
    weight ((t.target s).payload (s.live x, byteOf j)) ((t.target s).scale (s.live x)) j =
      weight ((a.source s).payload (x, byteOf j)) ((a.source s).scale x) j * 2 := by
  simp only [doubles, decide_eq_true_eq] at h
  rw [targetBlock, sourceBlock, h.1]
  simp only [weight, Target.scale, Source.scale, Layout.read, source, target,
             Buffer.get_build, h.2.1]
  rw [Nat.add_right_comm _ 1 5, Int.pow_succ, Int.mul_assoc]

end Literal
end ModelConversion

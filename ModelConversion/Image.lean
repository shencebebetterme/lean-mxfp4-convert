import ModelConversion.Literal

/-!
# Full projection images in physical order

A table holds little-endian words cut at fixed physical boundaries. Blocks
and bias use a word per row. Scales use a word per source row or per 512-byte
target tile. No row exchange or untile operation occurs during ingestion.
-/

namespace ModelConversion

structure Image where
  blocks : Nat → Nat
  scales : Nat → Nat
  bias : Nat → Nat

namespace Image

open Literal (byte word)

/-- A field is built in physical order. Kernel type checking checks every
concatenation length against its children and the total against the shape. -/
abbrev Table (n : Nat) := Fin n → Nat

def one (x : Nat) : Table 1 := fun _ => x

def join (m n : Nat) (a : Table m) (b : Table n) : Table (m + n) :=
  fun i => if h : i.val < m then a ⟨i.val, h⟩ else b ⟨i.val - m, by omega⟩

theorem left (m n : Nat) (a : Table m) (b : Table n) (i : Fin m) :
    join m n a b ⟨i.val, by omega⟩ = a i := by
  simp [join, i.isLt]

theorem right (m n : Nat) (a : Table m) (b : Table n) (i : Fin n) :
    join m n a b ⟨m + i.val, by omega⟩ = b i := by
  simp [join, show ¬m + i.val < m by omega]

private def lookup {n : Nat} (p : Table n) (i : Nat) := if h : i < n then p ⟨i,h⟩ else 0

def sourceTables (s : Shape) (blocks scales bias : Table (s.experts * (s.width * 2))) :
    Image := ⟨lookup blocks, lookup scales, lookup bias⟩

def targetTables (s : Shape) (blocks : Table (s.experts * s.rows))
    (scales : Table (s.experts * (s.rowTiles * s.colTiles))) (bias : Table (s.experts * s.rows)) :
    Image := ⟨lookup blocks, lookup scales, lookup bias⟩

def read (table : Nat → Nat) (width i : Nat) : UInt8 :=
  byte (table (i / width)) (i % width)

private theorem read_at (table : Nat → Nat) (width row pos : Nat) (lt : pos < width) :
    read table width (row * width + pos) = byte (table row) pos := by
  have hp : 0 < width := by omega
  rw [read, Nat.add_comm, Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt lt, Nat.zero_add,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt lt]

def srcByte (p : Image) (s : Shape) : Field → Nat → UInt8
  | .blocks => read p.blocks (s.groups * 16)
  | .scales => read p.scales s.groups
  | .bias => read p.bias 2

def dstByte (p : Image) (s : Shape) : Field → Nat → UInt8
  | .blocks => read p.blocks (s.cols * 16)
  | .scales => read p.scales 512
  | .bias => read p.bias 2

def source (p : Image) (s : Shape) : Source s :=
  ⟨Buffer.build (fun i => p.srcByte s .blocks i.val),
   Buffer.build (fun i => p.srcByte s .scales i.val),
   Buffer.build (fun i => p.srcByte s .bias i.val)⟩

def target (p : Image) (s : Shape) : Target s :=
  ⟨Buffer.build (fun i => p.dstByte s .blocks i.val),
   Buffer.build (fun i => p.dstByte s .scales i.val),
   Buffer.build (fun i => p.dstByte s .bias i.val)⟩

theorem source_read (p : Image) (s : Shape) (f : Field) (i : Fin (s.srcSize f)) :
    ((p.source s).field f).get i = p.srcByte s f i.val := by
  cases f <;> simp [source, Source.field]

theorem target_read (p : Image) (s : Shape) (f : Field) (i : Fin (s.dstSize f)) :
    ((p.target s).field f).get i = p.dstByte s f i.val := by
  cases f <;> simp [target, Target.field]

def srcIndex (s : Shape) (x : s.SrcBias) := x.1.val * (s.width * 2) + x.2.val
def dstIndex (s : Shape) (y : s.DstBias) := y.1.val * s.rows + y.2.val

def tileBase (s : Shape) (y : s.DstBias) :=
  (y.1.val * s.rowTiles + y.2.val / 128) * s.colTiles

def tileWord (s : Shape) (y : s.DstBias) :=
  y.2.val % 128 % 32 * 4 + y.2.val % 128 / 32

variable (s : Shape) (a t : Image)

theorem sourceBlock (x : s.SrcBlock) (j : Fin 16) :
    (a.source s).payload (x,j) =
      byte (a.blocks (srcIndex s (x.1,x.2.1))) (x.2.2.val * 16 + j.val) := by
  simp only [source, Source.payload, Layout.read, Buffer.get_build, srcByte,
    Shape.sourceBlockLayout, Shape.sourceScaleLayout, Layout.axes, Layout.linear,
    Layout.join, srcIndex]
  rw [← read_at _ (s.groups * 16) _ _ (by omega)]
  simp only [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]

theorem targetBlock (y : s.DstBlock) (j : Fin 16) :
    (t.target s).payload (y,j) =
      byte (t.blocks (dstIndex s (y.1,y.2.1))) (y.2.2.val * 16 + j.val) := by
  simp only [target, Target.payload, Layout.read, Buffer.get_build, dstByte,
    Shape.targetBlockLayout, Layout.axes, Layout.linear, Layout.join, dstIndex]
  rw [← read_at _ (s.cols * 16) _ _ (by omega)]
  simp only [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]

theorem sourceScale (x : s.SrcBlock) :
    (a.source s).scale x =
      byte (a.scales (srcIndex s (x.1,x.2.1))) x.2.2.val := by
  simp only [source, Source.scale, Layout.read, Buffer.get_build, srcByte,
    Shape.sourceScaleLayout, Layout.axes, Layout.linear, Layout.join, srcIndex]
  rw [← Nat.add_assoc, ← Nat.mul_assoc, ← Nat.add_mul]
  apply read_at
  exact x.2.2.isLt

theorem targetScale (y : s.DstBlock) :
    (t.target s).scale y =
      byte (t.scales (tileBase s (y.1,y.2.1) + y.2.2.val / 4))
        (tileWord s (y.1,y.2.1) * 4 + y.2.2.val % 4) := by
  simp only [target, Target.scale, Layout.read, Buffer.get_build, dstByte,
    Shape.targetScaleLayout, Layout.axes, Layout.linear, Layout.join, Layout.split, tiled,
    tile, tileBase, tileWord]
  rw [← read_at _ 512 _ _ (by omega)]
  congr 1
  simp only [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]

theorem sourceBias (x : s.SrcBias) (j : Fin 2) :
    (a.source s).offset (x,j) = byte (a.bias (srcIndex s x)) j.val := by
  simp only [source, Source.offset, Layout.read, Buffer.get_build, srcByte,
    Shape.sourceBiasLayout, Layout.axes, Layout.linear, Layout.join, srcIndex]
  exact read_at _ _ _ _ j.isLt

theorem targetBias (y : s.DstBias) (j : Fin 2) :
    (t.target s).offset (y,j) = byte (t.bias (dstIndex s y)) j.val := by
  simp only [target, Target.offset, Layout.read, Buffer.get_build, dstByte,
    Shape.targetBiasLayout, Layout.axes, Layout.linear, Layout.join, dstIndex]
  exact read_at _ _ _ _ j.isLt

theorem rejected (f : Field) (i : Fin (s.dstSize f)) (j : Option (Fin (s.srcSize f)))
    (wanted got : UInt8) (route : s.route f i = j) (ne : got ≠ wanted)
    (src : (j.map fun k => a.srcByte s f k.val).getD f.fill = wanted)
    (dst : t.dstByte s f i.val = got) :
    audit (a.source s) (t.target s) ≠ none := by
  apply reject_at f i j wanted got route ne
  · cases j <;> simp only [Option.map, source_read] at src ⊢ <;> exact src
  · rw [target_read, dst]

def doubles (x : s.SrcBlock) : Bool :=
  let y := s.live x
  let src := a.srcByte s .scales (s.sourceScaleLayout.slot x).val
  let dst := t.dstByte s .scales (s.targetScaleLayout.slot y).val
  decide (word (t.blocks (dstIndex s (y.1,y.2.1))) 16 y.2.2.val =
          word (a.blocks (srcIndex s (x.1,x.2.1))) 16 x.2.2.val ∧
    dst.toNat = src.toNat + 1 ∧ dst ≠ 255)

theorem doubled (x : s.SrcBlock) (h : doubles s a t x) (j : Lane) :
    weight ((t.target s).payload (s.live x, byteOf j)) ((t.target s).scale (s.live x)) j =
      weight ((a.source s).payload (x, byteOf j)) ((a.source s).scale x) j * 2 := by
  simp only [doubles, decide_eq_true_eq] at h
  rw [targetBlock, sourceBlock, Literal.byte_word _ _ (byteOf j),
    Literal.byte_word _ _ (byteOf j), h.1]
  simp only [weight, Target.scale, Source.scale, Layout.read, source, target,
             Buffer.get_build, h.2.1]
  rw [Nat.add_right_comm _ 1 5, Int.pow_succ, Int.mul_assoc]

/-- The scanner is checked in batches. The concatenation theorem prevents
skipping or duplicating a range of physical rows. -/
def scan (p : Nat → Bool) (start : Nat) : Nat → Bool
  | 0 => true
  | n + 1 => p (start + n) && scan p start n

def OnRange (p : Nat → Bool) (start count : Nat) : Prop :=
  ∀ i, start ≤ i → i < start + count → p i

theorem checked (p : Nat → Bool) (start count : Nat)
    (h : scan p start count) : OnRange p start count := by
  induction count with
  | zero => intro i lo hi; omega
  | succ n ih =>
    simp only [scan, Bool.and_eq_true] at h
    intro i lo hi
    by_cases eq : i = start + n
    · exact eq.symm ▸ h.1
    · exact ih h.2 i lo (by omega)

theorem concat {p : Nat → Bool} {start m n : Nat} (left : OnRange p start m)
    (right : OnRange p (start + m) n) : OnRange p start (m + n) := by
  intro i lo hi
  by_cases h : i < start + m
  · exact left i lo h
  · exact right i (by omega) (by omega)

/-- Validate every table word, including high zero bits which are
reconstructed from the shape when decoding a little-endian natural. -/
def extentAt (i : Nat) : Bool :=
  decide (
    (i < s.experts * (s.width * 2) →
      a.blocks i >>> (s.groups * 128) = 0 ∧ a.scales i >>> (s.groups * 8) = 0 ∧
      a.bias i >>> 16 = 0) ∧
    (i < s.experts * s.rows →
      t.blocks i >>> (s.cols * 128) = 0 ∧ t.bias i >>> 16 = 0) ∧
    (i < s.experts * (s.rowTiles * s.colTiles) → t.scales i >>> 4096 = 0))

def extentCount (s : Shape) :=
  max (s.experts * (s.width * 2))
    (max (s.experts * s.rows) (s.experts * (s.rowTiles * s.colTiles)))

end Image
end ModelConversion

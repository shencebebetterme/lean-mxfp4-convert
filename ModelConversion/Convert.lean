import ModelConversion.Bytes

/-!
# Conversion of a GPT-OSS expert projection

Only the physical placement of bytes changes. All 16 octets of a group stay
in order. Both halves of the bias word follow the projection row. A target
is canonical only if its padding also agrees.
-/

namespace ModelConversion

namespace Shape
variable (s : Shape)

abbrev Expert := Fin s.experts
abbrev SrcRow := Fin (s.width * 2)
abbrev DstRow := Fin s.rows
abbrev SrcBlock := s.Expert × s.SrcRow × Fin s.groups
abbrev DstBlock := s.Expert × s.DstRow × Fin s.cols
abbrev SrcBias := s.Expert × s.SrcRow
abbrev DstBias := s.Expert × s.DstRow

open Layout

def sourceScaleLayout := (linear s.experts).axes ((linear (s.width * 2)).axes (linear s.groups))
def sourceBlockLayout := s.sourceScaleLayout.axes (linear 16)
def sourceBiasLayout := ((linear s.experts).axes (linear (s.width * 2))).axes (linear 2)
def targetScaleLayout : Layout s.DstBlock (s.experts * (s.rowTiles * s.colTiles * (128 * 4))) :=
  (linear s.experts).axes (tiled s.rowTiles s.colTiles)
def targetBlockLayout :=
  ((linear s.experts).axes ((linear s.rows).axes (linear s.cols))).axes (linear 16)
def targetBiasLayout := ((linear s.experts).axes (linear s.rows)).axes (linear 2)

def live (x : s.SrcBlock) : s.DstBlock :=
  (x.1, s.dstRow x.2.1, s.dstGroup x.2.2)

def liveBias (x : s.SrcBias) : s.DstBias := (x.1, s.dstRow x.2)

def sourceOf (y : s.DstBlock) : Option s.SrcBlock := do
  let r ← s.srcRow y.2.1
  let g ← s.srcGroup y.2.2
  return (y.1, r, g)

def biasOf (y : s.DstBias) : Option s.SrcBias := do
  let r ← s.srcRow y.2
  return (y.1, r)

@[simp] theorem source_live (x : s.SrcBlock) : s.sourceOf (s.live x) = some x := by
  simp [sourceOf, live]

@[simp] theorem bias_live (x : s.SrcBias) : s.biasOf (s.liveBias x) = some x := by
  simp [biasOf, liveBias]

theorem source_iff (y : s.DstBlock) (x : s.SrcBlock) :
    s.sourceOf y = some x ↔ s.live x = y := by
  refine ⟨fun h => ?_, fun h => h ▸ s.source_live x⟩
  cases hr : s.srcRow y.2.1 <;> cases hg : s.srcGroup y.2.2 <;>
    simp [sourceOf, hr, hg] at h
  subst x
  simp only [live, (s.row_iff _ _).mp hr, (s.group_iff _ _).mp hg]

theorem bias_iff (y : s.DstBias) (x : s.SrcBias) :
    s.biasOf y = some x ↔ s.liveBias x = y := by
  refine ⟨fun h => ?_, fun h => h ▸ s.bias_live x⟩
  cases hr : s.srcRow y.2 <;> simp [biasOf, hr] at h
  subst x
  simp only [liveBias, (s.row_iff _ _).mp hr]

theorem live_injective {x x' : s.SrcBlock} (h : s.live x = s.live x') : x = x' := by
  simpa using congrArg s.sourceOf h

abbrev sourceScales := s.experts * (s.width * 2 * s.groups)
abbrev sourceBlocks := s.sourceScales * 16
abbrev sourceBiases := s.experts * (s.width * 2) * 2
abbrev targetScales := s.experts * (s.rowTiles * s.colTiles * (128 * 4))
abbrev targetBlocks := s.experts * (s.rows * s.cols) * 16
abbrev targetBiases := s.experts * s.rows * 2

end Shape

@[ext] structure Source (s : Shape) where
  blocks : Buffer s.sourceBlocks
  scales : Buffer s.sourceScales
  bias : Buffer s.sourceBiases

@[ext] structure Target (s : Shape) where
  blocks : Buffer s.targetBlocks
  scales : Buffer s.targetScales
  bias : Buffer s.targetBiases

variable {s : Shape}

namespace Source
variable (a : Source s)

def payload (x : s.SrcBlock × Fin 16) := s.sourceBlockLayout.read a.blocks x
def scale (x : s.SrcBlock) := s.sourceScaleLayout.read a.scales x
def offset (x : s.SrcBias × Fin 2) := s.sourceBiasLayout.read a.bias x

/-- Positive FP4 zero in both nibbles. -/
def expectedBlock (x : s.DstBlock × Fin 16) : UInt8 :=
  match s.sourceOf x.1 with
  | some i => a.payload (i,x.2)
  | none => 0

/-- E8M0 code 127 denotes one. -/
def expectedScale (x : s.DstBlock) : UInt8 :=
  match s.sourceOf x with
  | some i => a.scale i
  | none => 127

def expectedBias (x : s.DstBias × Fin 2) : UInt8 :=
  match s.biasOf x.1 with
  | some i => a.offset (i,x.2)
  | none => 0

def pack : Target s where
  blocks := s.targetBlockLayout.write a.expectedBlock
  scales := s.targetScaleLayout.write a.expectedScale
  bias := s.targetBiasLayout.write a.expectedBias

end Source

namespace Target
variable (t : Target s)

def payload (x : s.DstBlock × Fin 16) := s.targetBlockLayout.read t.blocks x
def scale (x : s.DstBlock) := s.targetScaleLayout.read t.scales x
def offset (x : s.DstBias × Fin 2) := s.targetBiasLayout.read t.bias x

/-- Reverse the row permutation and discard padding. -/
def unpack : Source s where
  blocks := s.sourceBlockLayout.write fun (x,b) => t.payload (s.live x,b)
  scales := s.sourceScaleLayout.write fun x => t.scale (s.live x)
  bias := s.sourceBiasLayout.write fun (x,b) => t.offset (s.liveBias x,b)

/-- A byte-level relation independent of the packing loop and the inverse mapping.
Every source byte has its specified destination, and all other bytes are prescribed. -/
structure Preserves (a : Source s) : Prop where
  block (x : s.SrcBlock) (b : Fin 16) : t.payload (s.live x,b) = a.payload (x,b)
  scale (x : s.SrcBlock) : t.scale (s.live x) = a.scale x
  bias (x : s.SrcBias) (b : Fin 2) : t.offset (s.liveBias x,b) = a.offset (x,b)
  blockPad (y : s.DstBlock) (h : s.sourceOf y = none) (b : Fin 16) : t.payload (y,b) = 0
  scalePad (y : s.DstBlock) (h : s.sourceOf y = none) : t.scale y = 127
  biasPad (y : s.DstBias) (h : s.biasOf y = none) (b : Fin 2) : t.offset (y,b) = 0

theorem recovered {a : Source s} (h : t.Preserves a) : t.unpack = a := by
  apply Source.ext
  · apply s.sourceBlockLayout.ext; rintro ⟨x,b⟩
    rw [unpack, Layout.read_write]
    exact h.block x b
  · apply s.sourceScaleLayout.ext; intro x
    rw [unpack, Layout.read_write]
    exact h.scale x
  · apply s.sourceBiasLayout.ext; rintro ⟨x,b⟩
    rw [unpack, Layout.read_write]
    exact h.bias x b

end Target

namespace Source
variable (a : Source s)

theorem preserves : a.pack.Preserves a := by
  constructor <;> intros <;>
    simp_all [pack, Target.payload, Target.scale, Target.offset,
      expectedBlock, expectedScale, expectedBias]

theorem roundtrip : a.pack.unpack = a := a.pack.recovered a.preserves

theorem canonical (t : Target s) : t.Preserves a ↔ t = a.pack := by
  refine ⟨fun h => ?_, fun he => he.symm ▸ a.preserves⟩
  apply Target.ext
  · apply s.targetBlockLayout.ext; rintro ⟨y,b⟩
    simp only [pack, Layout.read_write, expectedBlock]
    cases e : s.sourceOf y with
    | none => exact h.blockPad y e b
    | some x => rw [← (s.source_iff _ _).mp e]; exact h.block x b
  · apply s.targetScaleLayout.ext; intro y
    simp only [pack, Layout.read_write, expectedScale]
    cases e : s.sourceOf y with
    | none => exact h.scalePad y e
    | some x => rw [← (s.source_iff _ _).mp e]; exact h.scale x
  · apply s.targetBiasLayout.ext; rintro ⟨y,b⟩
    simp only [pack, Layout.read_write, expectedBias]
    cases e : s.biasOf y with
    | none => exact h.biasPad y e b
    | some x => rw [← (s.bias_iff _ _).mp e]; exact h.bias x b

end Source
end ModelConversion

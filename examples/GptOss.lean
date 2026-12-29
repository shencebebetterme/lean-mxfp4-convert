import ModelConversion

/-!
# The scale at byte 4 of the tiled array

The range experiment in gpt_oss.py observed code 121 at source scale byte
5760. Its intentionally row-major variant had code 122 at target byte 4.
These proofs quantify over all other bytes in both projections. They do
not authenticate the recorded observations. To replay the closed proofs on
both complete images, run gpt_oss.py --fetch --compare --verify-full. That
path derives the byte and payload equalities from physical word tables.
-/

open ModelConversion

namespace GPTOSS

abbrev expert : Shape := ⟨1, 2880, 90⟩

def location : expert.SrcBlock := (⟨0, by decide⟩, ⟨64, by decide⟩, ⟨0, by decide⟩)
def sourceSlot : Fin expert.sourceScales := ⟨5760, by decide⟩
def targetSlot : Fin expert.targetScales := ⟨4, by decide⟩

theorem addresses : expert.sourceScaleLayout.slot location = sourceSlot ∧
    expert.targetScaleLayout.slot (expert.live location) = targetSlot ∧
    (expert.live location).2.1.val = 32 := by decide

theorem reject (a : Source expert) (t : Target expert)
    (src : a.scales.get sourceSlot = 121) (dst : t.scales.get targetSlot = 122) :
    audit a t ≠ none := by
  intro h
  have eq := ((audit_iff _ _).mp h).2.scale location
  unfold Target.scale Source.scale Layout.read at eq
  rw [addresses.1, addresses.2.1, src, dst] at eq
  contradiction

/-- One E8M0 step doubles every weight in the group, including any zero.
    No assumption about the signs or magnitudes of the nibbles is needed. -/
theorem doubled (a : Source expert) (t : Target expert)
    (src : a.scales.get sourceSlot = 121) (dst : t.scales.get targetSlot = 122)
    (bytes : ∀ b, t.payload (expert.live location, b) = a.payload (location, b))
    (j : Lane) :
    weight (t.payload (expert.live location, byteOf j))
      (t.scale (expert.live location)) j =
    weight (a.payload (location, byteOf j)) (a.scale location) j * 2 := by
  rw [bytes]
  unfold Target.scale Source.scale Layout.read
  rw [addresses.1, addresses.2.1, src, dst]
  unfold weight
  rw [Int.mul_assoc]
  rfl

end GPTOSS

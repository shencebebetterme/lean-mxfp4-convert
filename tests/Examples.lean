import ModelConversion

open ModelConversion

-- 20B gate/up projection, all experts. Padding adds two groups to each row.
def gptOss20B : Shape := ⟨32,2880,90⟩

example : gptOss20B.rows = 5760 ∧ gptOss20B.cols = 92 := by decide
example : (gptOss20B.dstRow ⟨1,by decide⟩).val = 2880 := by decide
example : gptOss20B.srcRow ⟨5759,by decide⟩ = some ⟨5759,by decide⟩ := by decide
example : gptOss20B.srcGroup ⟨90,by decide⟩ = none := by decide
example : (gptOss20B.targetScaleLayout.slot (⟨0,by decide⟩, ⟨32,by decide⟩, ⟨0,by decide⟩)).val = 4 := by decide
example : (gptOss20B.targetScaleLayout.slot (⟨0,by decide⟩, ⟨1,by decide⟩, ⟨0,by decide⟩)).val = 16 := by decide
example : (gptOss20B.targetScaleLayout.slot (⟨0,by decide⟩, ⟨1,by decide⟩, ⟨4,by decide⟩)).val = 528 := by decide
example : (gptOss20B.targetScaleLayout.slot (⟨1,by decide⟩, ⟨0,by decide⟩, ⟨0,by decide⟩)).val = 5760 * 92 := by decide

-- High and low nibbles have different signs, one E8M0 step doubles both.
example : weight 0xb2 127 0 = 2^133 ∧ weight 0xb2 127 1 = -3 * 2^132 := by decide
example : weight 0xb2 128 0 = 2^134 ∧ weight 0xb2 128 1 = -3 * 2^133 := by decide

-- BF16 one, least subnormal, infinity, quiet NaN and negative zero.
example : bias 128 63 = 2^133 ∧ bias 1 0 = 1 := by decide
example : exponent 128 127 = 255 ∧ exponent 192 255 = 255 := by decide
example : bias 0 128 = 0 ∧ bias 0 0 = 0 := by decide

def small : Shape := ⟨2,1,1⟩

def sample : Source small where
  blocks := Buffer.build (fun _ => 0xb2)
  scales := Buffer.build (fun _ => 127)
  bias := Buffer.build (fun _ => 0)

theorem sample_passes : audit sample sample.pack = none := by
  rw [pack_accepted, ← Source.valid_iff]
  decide +kernel

theorem sample_recovers : sample.pack.unpack = sample := accepted_recovers sample_passes

example (x : Vector) :
    sample.pack.affine (⟨1,by decide⟩, ⟨64,by decide⟩) x = sample.affine (⟨1,by decide⟩, ⟨1,by decide⟩) x :=
  (accepted_mlp1 sample_passes ⟨1,by decide⟩ ⟨0,by decide⟩ x).2

-- A padded row's dot vanishes even on arbitrary nonzero padded input.
example (x : Vector) : sample.pack.affine (⟨1,by decide⟩, ⟨65,by decide⟩) x = 0 :=
  sample.preserves.pad (⟨1,by decide⟩, ⟨65,by decide⟩) (by decide) x

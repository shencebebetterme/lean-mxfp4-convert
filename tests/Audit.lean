import ModelConversion
import Lean

open Lean

#print axioms ModelConversion.Image.left
#print axioms ModelConversion.Image.right
#print axioms ModelConversion.Image.rejected
#print axioms ModelConversion.Image.doubled
#print axioms ModelConversion.Image.accepted
#print axioms ModelConversion.Image.concat
#print axioms ModelConversion.Literal.byte_word
#print axioms ModelConversion.Literal.accepted
#print axioms ModelConversion.Literal.rejected
#print axioms ModelConversion.Literal.doubled
#print axioms ModelConversion.audit_iff
#print axioms ModelConversion.accepted_mlp1
#print axioms ModelConversion.accepted_bf16
#print axioms ModelConversion.Target.Preserves.pad
#print axioms ModelConversion.accepted_recovers
#print axioms ModelConversion.Target.genuine

#print axioms ModelConversion.Deploy.sound
#print axioms ModelConversion.Deploy.agrees_tiled
#print axioms ModelConversion.Deploy.lane
#print axioms ModelConversion.Deploy.reduction
#print axioms ModelConversion.Deploy.separates
#print axioms ModelConversion.Deploy.repartition

run_cmd do
  let header := (← getEnv).header
  let mut checked : Nat := 0
  for name in header.moduleNames, data in header.moduleData do
    if name.getRoot == `ModelConversion then
      for value in data.constants do
        if value.isAxiom then throwError "axiom: {value.name}"
        if value.isTheorem then
          checked := checked + 1
          for a in ← collectAxioms value.name do
            unless [``propext, ``Classical.choice, ``Quot.sound].contains a do
              throwError "unexpected axiom {a} in {value.name}"
  if checked == 0 then throwError "no library declarations imported"
  logInfo m!"Checked dependencies of {checked} theorems including generated lemmas"

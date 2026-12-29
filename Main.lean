import ModelConversion
import Lean.Data.Json

/-! File and JSON transport for the executable checker. -/
open Lean ModelConversion
open System (FilePath)

namespace MXRaw

def input (n : Nat) (path : FilePath) : IO (Buffer n) := do
  let b ← IO.FS.readBinFile path
  if h : b.size = n then return ⟨b,h⟩
  throw <| IO.userError s!"{path}: expected {n} bytes, found {b.size}"

def source (s : Shape) (dir : FilePath) : IO (Source s) := do
  return ⟨← input _ (dir / "blocks.raw"), ← input _ (dir / "scales.raw"),
    ← input _ (dir / "bias.raw")⟩

def target (s : Shape) (dir : FilePath) : IO (Target s) := do
  return ⟨← input _ (dir / "blocks.raw"), ← input _ (dir / "scales.raw"),
    ← input _ (dir / "bias.raw")⟩

def save (dir : FilePath) (blocks scales bias : ByteArray) : IO Unit := do
  if ← dir.pathExists then throw <| IO.userError s!"{dir} already exists"
  IO.FS.createDir dir
  IO.FS.writeBinFile (dir / "blocks.raw") blocks
  IO.FS.writeBinFile (dir / "scales.raw") scales
  IO.FS.writeBinFile (dir / "bias.raw") bias

def report (code : UInt32) (j : Json) : IO UInt32 := do
  IO.println j.compress
  return code

def invalid (i : Invalid) : IO UInt32 := do
  let (field, byte, why) := match i with
    | .scale b => ("scales", b, "nonfinite_e8m0")
    | .bias b => ("bias", b, "nonfinite_bf16")
  report 2 (Json.mkObj [
    ("ok", toJson false), ("error", toJson why), ("field", toJson field), ("byte", toJson byte)])

def mismatch (d : Difference) : IO UInt32 := do
  let field := match d.field with
    | .blocks => "w13_blocks"
    | .scales => "w13_scales"
    | .bias => "w13_bias"
  report 1 (Json.mkObj [
    ("ok",toJson false), ("error",toJson "byte_mismatch"), ("field",toJson field),
    ("byte",toJson d.byte), ("actual",toJson d.actual.toNat), ("expected",toJson d.expected.toNat),
    ("expert",toJson d.expert), ("row",toJson d.row), ("group",toJson d.group),
    ("source_byte",toJson d.sourceByte), ("padding", toJson d.sourceByte.isNone)])

def reject : Rejection → IO UInt32
  | .mismatch d => mismatch d
  | .invalid i => invalid i

def success (s : Shape) (mode : String) : IO UInt32 :=
  report 0 <| Json.mkObj [("ok",toJson true), ("mode",toJson mode),
    ("experts",toJson s.experts), ("width",toJson s.width), ("groups",toJson s.groups),
    ("rows",toJson s.rows), ("groups_padded",toJson s.cols),
    ("live_coefficients",toJson (s.sourceBlocks * 2)),
    ("target_bytes",toJson (s.targetBlocks + s.targetScales + s.targetBiases))]

def dimension (s : String) : IO Nat := do
  let some n := s.toNat? | throw <| IO.userError "expected a dimension"
  if n = 0 then throw <| IO.userError "expected positive dimensions"
  return n

/-- Synthetic integer input for independent checks of the two full dot products.
Padding is deliberately nonzero. -/
def sample : Vector := fun g j => Int.ofNat ((g * 32 + j.val) % 251) - 125

def activation (s : Shape) (path : FilePath) : IO (Activation s.cols) := do
  let bytes ← IO.FS.readBinFile path
  if h : bytes.size = s.cols * 32 * 2 then return ⟨⟨bytes,h⟩⟩
  if bytes.size = s.groups * 32 * 2 then
    return ⟨Buffer.build fun i => if hi : i.val < bytes.size then bytes[i.val] else 0⟩
  throw <| IO.userError s!"{path}: expected {s.groups * 64} or {s.cols * 64} BF16 bytes"

def probe (s : Shape) (p q : FilePath) (e i : Nat) (bf16 : Option FilePath) : IO UInt32 := do
  if he : e < s.experts then
    if hi : i < s.width * 2 then
      let a ← source s p
      let t ← target s q
      let r : s.SrcBias := (⟨e,he⟩, ⟨i,hi⟩)
      if let some inv := a.invalid then return ← invalid inv
      if let some idx := Scan.first (fun k => t.scales.get k == 255) then
        return ← invalid (.scale idx.val)
      let layout := (Layout.linear s.experts).axes (Layout.linear s.rows)
      if let some idx := layout.find (fun k =>
          ModelConversion.exponent (t.offset (k,0)) (t.offset (k,1)) == 255) then
        return ← invalid (.bias (idx.val * 2))
      let (left, right, units) ← match bf16 with
        | none => pure (a.affine r sample, t.affine (s.liveBias r) sample, [])
        | some path => do
          let x ← activation s path
          if let some idx := x.invalid then
            throw <| IO.userError s!"nonfinite BF16 activation at byte {idx.val * 2}"
          pure (a.affineBF16 r x, t.affineBF16 (s.liveBias r) x,
            [("tick_exponent", toJson (-266 : Int))])
      return ← report (if left == right then 0 else 1) <| Json.mkObj (units ++ [
        ("ok",toJson (left == right)), ("mode",toJson "probe"), ("expert",toJson e),
        ("source_row",toJson i), ("target_row",toJson (s.dstRow r.2).val),
        ("source_ticks",toJson (toString left)), ("target_ticks",toJson (toString right))])
  throw <| IO.userError "expert or row outside source"

def run (args : List String) : IO UInt32 := do
  let mode :: experts :: width :: groups :: p :: q :: extra := args
    | throw <| IO.userError "usage: mxraw (pack|check|unpack|probe) E H G INPUT OUTPUT [EXPERT ROW [BF16.raw]]"
  let s : Shape := ⟨← dimension experts, ← dimension width, ← dimension groups⟩
  if s.targetBlocks > 2^30 then throw <| IO.userError "padded weight field exceeds 1 GiB"
  match mode,extra with
  | "pack", [] =>
    let a ← source s p
    if let some inv := a.invalid then return ← invalid inv
    let t := a.pack
    save q t.blocks.bytes t.scales.bytes t.bias.bytes
  | "check", [] =>
    let a ← source s p
    let t ← target s q
    if let some why := audit a t then return ← reject why
  | "unpack", [] =>
    let t ← target s p
    let a := t.unpack
    if let some why := audit a t then return ← reject why
    save q a.blocks.bytes a.scales.bytes a.bias.bytes
  | "probe", e :: i :: rest =>
    let some exp := e.toNat? | throw <| IO.userError "expected expert index"
    let some row := i.toNat? | throw <| IO.userError "expected row index"
    match rest with
    | [] => return ← probe s p q exp row none
    | [file] => return ← probe s p q exp row (some file)
    | _ => throw <| IO.userError "expected at most one BF16 vector file"
  | _,_ => throw <| IO.userError "unknown mode or invalid arguments"
  success s mode

end MXRaw

def main (args : List String) : IO UInt32 := do
  try MXRaw.run args
  catch e => MXRaw.report 2 (Json.mkObj [("ok",toJson false), ("error",toJson e.toString)])

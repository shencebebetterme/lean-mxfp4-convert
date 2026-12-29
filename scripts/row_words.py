"""Generate balanced word tables and adjacent kernel checks in physical order."""

import tensors as st


def table(name, data, width):
    st.require(width > 0 and data and len(data) % width == 0, "partial physical word")
    lines = []

    def build(start, stop):
        if stop - start == 1:
            raw = data[start * width:stop * width]
            return f"(Image.one {hex(int.from_bytes(raw, 'little'))})"
        mid = (start + stop) // 2
        left, right = build(start, mid), build(mid, stop)
        content = f"(Image.join {mid - start} {stop - mid} {left} {right})"
        if 32 <= stop - start < 64:
            key = f"{name}_{start}"
            lines.append(f"def {key} : Image.Table {stop - start} := {content}\n")
            return key
        return content

    body = build(0, len(data) // width)
    lines.append(f"def {name} : Image.Table {len(data) // width} := {body}\n")
    return "".join(lines)


def image(name, fields, widths):
    keys = [f"{name}_{k}" for k in ("blocks", "scales", "bias")]
    tables = (table(key, data, width) for key, data, width in zip(keys, fields, widths, strict=True))
    constructor = "sourceTables" if name == "src" else "targetTables"
    return "".join(tables) + f"def {name} : Image := Image.{constructor} dims {' '.join(keys)}\n\n"


def batches(name, predicate, size, count):
    """Subproofs concatenate only when the two checked intervals are adjacent."""
    proofs = []
    nodes = []
    for start in range(0, count, 128):
        length = min(128, count - start)
        key = f"{name}_{start}"
        proofs.append(f"""theorem {key} : Image.OnRange ({predicate}) {start} {length} :=
  Image.checked _ _ _ (by decide +kernel)
""")
        nodes.append((start, length, key))
    while len(nodes) > 1:
        joined = []
        for (start, m, a), (_, n, b) in zip(nodes[::2], nodes[1::2]):
            term = f"(Image.concat (start := {start}) (m := {m}) (n := {n}) {a} {b})"
            joined.append((start, m + n, term))
        nodes = joined + (nodes[-1:] if len(nodes) % 2 else [])
    proofs.append(f"""theorem {name} : Image.OnRange ({predicate}) 0 ({size}) :=
  {nodes[0][2]}
""")
    return "\n".join(proofs)


def declarations(dims, src, dst):
    rows = dims.experts * dims.rows
    tiles = len(dst[1]) // 512
    return (image("src", src, (dims.groups * 16, dims.groups, 2)) +
            image("dst", dst, (dims.cols * 16, 512, 2)) +
            batches("extents", "Image.extentAt dims src dst", "Image.extentCount dims",
                    max(rows, tiles)))


def acceptance(dims):
    return batches("allRows", "Image.rowAt dims src dst", "dims.experts * dims.rows",
                   dims.experts * dims.rows)


def group_witness(dims, source, index):
    """Expose concrete coordinates and a lane that actually changes, if any."""
    row, group = divmod(index, dims.groups)
    expert, original = divmod(row, 2 * dims.width)
    physical = original // 2 + original % 2 * (dims.rows // 2)
    start = ((expert * dims.rows + physical) * dims.cols + group) * 16
    details = f"""
theorem coordinates :
    location.1.val = {expert} ∧ location.2.1.val = {original} ∧ location.2.2.val = {group} ∧
    (dims.live location).2.1.val = {physical} ∧
    (dims.sourceBlockLayout.slot (location, ⟨0, by decide⟩)).val = {index * 16} ∧
    (dims.targetBlockLayout.slot (dims.live location, ⟨0, by decide⟩)).val = {start} :=
  by decide +kernel

#print axioms coordinates
"""
    payload = source[16 * index:16 * (index + 1)]
    lane = next((j for j in range(32) if (payload[j // 2] >> (4 * (j % 2))) & 7), None)
    if lane is None:
        return details
    return details + f"""
def changedLane : Lane := ⟨{lane}, by decide⟩

theorem changed :
    weight ((dst.target dims).payload (dims.live location, byteOf changedLane))
      ((dst.target dims).scale (dims.live location)) changedLane ≠
    weight ((src.source dims).payload (location, byteOf changedLane))
      ((src.source dims).scale location) changedLane := by
  rw [doubled]
  simp only [Source.payload, Source.scale, Layout.read, Image.source, Buffer.get_build]
  decide +kernel

#print axioms changed
"""

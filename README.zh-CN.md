# Lean MXFP4 Conversion · MXFP4 权重转换

对照原始 MXFP4 检查点，核验 GPT-OSS 专家投影在重排、填充和分片后的结果。

[English](README.md) · [分片复验](#校验不等长的-bf16-分片) · [布局与命令行约定](docs/layout.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/README.zh-CN.md)

> **192 个 BF16 权重编码中有 99 个发生了变化，全 1 输入测试仍然通过。**

GPT-OSS 的 MXFP4 分片可能从高半字节开始。部署张量并行加载器前，可以先核对每个权重与源列是否对应。本例中，起点错开一列，全 1 输入下每个进程的部分和都没变，只激活列号 21 却让两行输出都变了。

## 校验不等长的 BF16 分片

在仓库根目录执行，需 Lean 4.35.0、Python 3.10+ 标准库和支持硬链接的文件系统。每份记录都包含源文件和三个进程的分片文件，离线复验无需下载模型或启动分布式环境。

```sh
lake build ModelConversion.Deploy
out=$(mktemp -d)
p=examples/shards
python3 -S scripts/check_shards.py "$p/split.json" \
  --write "$out/Proof.lean"
python3 -S scripts/check_shards.py "$p/split.json" \
  --verify "$out/Proof.lean"

# 反例，预期退出码 1
python3 -S scripts/check_shards.py "$p/misaligned.json" \
  --write "$out/Failure.lean"
```

| GPT-OSS 20B 节选 | `word_mismatches` | `ones_changes` | `basis_changes` | 退出码 |
|---|---:|---:|---:|---:|
| [正确分片](examples/shards/split.json) | 0 | 0 | 0 | `0` |
| [起点错位](examples/shards/misaligned.json) | **99** | 0 | **2** | `1` |

最后一条命令写出拒绝证书，报告 `weight_mismatch`，位置为 `rank=1`、`local_k=0`、`global_k=21`。99 处差异中有 98 处改变数值，另 1 处只改变零的符号。退出码 `2` 表示输入、证书或复验错误。

**哪些列错位了？** [测试加载器](scripts/capture_shards.py)有意将 `[21, 74)` 的激活值与 `[20, 73)` 的权重配对。rank 1 把列号 21 所在的高半字节读成了列号 20 所在的低半字节，首个系数从 −3/64 变成 +1/32。对解码后的分组做切片时，即使 `start % 32` 为奇数，也要保留这个偏移。

**为什么两次的 `probes_match` 都为真？** [检查器](scripts/check_shards.py)能从各自的文件复算出对应的实测值。`ones_changes` 和 `basis_changes` 统计分片结果与源投影的输出差异数，输入分别为全 1 向量和仅在下标 21 取 1 的单位向量。

三个 CPU 进程用 Safetensors 和 Transformers 分别载入并转置 21、53、22 列。只有 rank 0 加偏置，Gloo 对各段结果求和。

[Lean](ModelConversion/Deploy.lean) 根据完整的列覆盖、逐项权重相等和偏置仅计一次，证明任意整数输入的结果都相同，并在精确算术下推广到有限 BF16 输入。故障样例中的单位向量则反驳了全输入等价性。证明信任文件提取、进程顺序及输入切片，范围不含一般浮点归约和 Gloo 内部实现。

[第二个正例](examples/shards/alternate.json)让 rank 1 从列号 33 开始。[记录格式和复现说明](docs/shards.zh-CN.md)列出三进程采集方法、规模限制与 320 个区间的差分测试。

## Lean 证明了什么

[打包转换](#离线复验真实权重样本)把 GPT-OSS 交错存储的 gate/up 行拆成两段，并按块重排缩放因子。检查器核对每个 FP4 半字节、E8M0 缩放码、BF16 偏置和填充字节，连零的符号改变也能发现。通过后，`accepted_bf16` 证明任意有限 BF16 输入下有效行的精确输出不变，新增填充列上的输入也可以取任意有限值。

[真实权重实验记录](examples/gpt_oss.json) · [复验命令与证明](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-mxfp4-convert)

| 模块 | 主要结论 |
|---|---|
| [Layout](ModelConversion/Layout.lean) | 物理布局的索引与反查互逆，每个源坐标映射到唯一的有效目标位置。 |
| [Bytes](ModelConversion/Bytes.lean) | 字节数组构造与查找首个错误的实现满足逐点规格。 |
| [Convert](ModelConversion/Convert.lean) | 保留有效字节并按规范填充可以唯一确定目标，逆转换恢复原始字段。 |
| [Audit](ModelConversion/Audit.lean) | `audit_iff` 给出校验通过的充要条件，其中包括缩放因子和偏置的有限性。 |
| [Witness](ModelConversion/Witness.lean) | `accepted_byte` 和 `reject_at` 把物理地址上的字节与校验结果联系起来。 |
| [Meaning](ModelConversion/Meaning.lean) | `accepted_mlp1` 以 2⁻¹³³ 为单位给出整数输入的精确 gate/up 结果。 |
| [Activation](ModelConversion/Activation.lean) | `accepted_bf16` 以 2⁻²⁶⁶ 为单位给出有限 BF16 输入的精确输出，填充行的输出为零。 |
| [Literal](ModelConversion/Literal.lean) | 内核在正例中核对全部六个投影字段，在反例中核对具体差异位置的字节。 |
| [Image](ModelConversion/Image.lean) | 用含长度的物理分块表核对字段读取、拒绝和权重倍增。 |
| [Whole](ModelConversion/Whole.lean) | 合并连续行区间的核验结果，推出包含行列填充的完整字节审计。 |
| [Deploy](ModelConversion/Deploy.lean) | 不等长的 BF16 分片求和后，对任意精确输入都与源仿射映射等价。另有定理核对两组实测归约结果。 |
| [Repartition](ModelConversion/Repartition.lean) | 同一源投影的两种分片通过校验后，按列收集的 BF16 权重逐字节相同，包括零的符号。 |

将结论用于磁盘文件时，需信任文件适配层、输入摘要、文件来源、Lean 编译器和运行时。
`check_pair.py` 用小端整数表示两个投影。完整复验的范围为单个专家投影的源和目标
各三个字段。文件头解析、从上游版本选择专家和无关张量均在形式化证明范围外。
`mx.py check --certificate` 精简证书仍以观测到的字节为前提。
目标布局由本项目定义，采用
[NVIDIA 的 128 × 4 缩放因子分块方式](https://nvidia.github.io/cudnn-frontend/mxfp8-scale-factor-128x4-layout/)。
完整厂商 ABI、GPU 执行、舍入累加、路由、激活函数和端到端模型等价性都在范围之外。

## 离线复验真实权重样本

[裁剪并重新打包的 GPT-OSS 样本](examples/pair/README.md)各自包含完整的源文件与
候选目标文件。构建之后，只需本地 Lean 工具链和 Python 标准库。

```sh
lake build
p=examples/pair
python3 -S scripts/check_pair.py --verify-lean "$p/tiled.lean" "$p/tiled.json"
# 第二条命令应返回 1，表示检测到本地注入的缩放因子布局错误
python3 -S scripts/check_pair.py --verify-lean "$p/row-major.lean" "$p/row-major.json"
```

正例对含 10,560 个有效系数的投影证明了源字段可完整恢复，且精确仿射输出相同。
反例中，内核从两份文件的字段重新算出源缩放因子偏移 320 对应目标偏移 4，
读出 121 和 122，核对同组 16 个 FP4 数据字节完全一致，证明 32 个权重都变为两倍。

把 `--verify-lean FILE` 换成 `--emit-lean` 可输出已检查的证书。退出码 0 表示接受，
1 表示已证明有差异，2 表示输入或复验错误。给原 JSON 追加一个换行，旧证书就会
触发 `certificate mismatch`。核验程序只运行重新生成的证明，所给证书仅做逐字节比较。
也可用[双文件模式](docs/layout.md#checking-both-images-in-the-kernel)检查自己的投影。下文的完整专家实验采用这一模式。

## 一个精确点积也会漏掉的错误

准备 elan 管理的 Lean 4.35.0、Python 3.10 或以上版本，以及支持硬链接的本地
文件系统。安装工具链后，默认构建与测试只需要 Lean 自带的库和 Python 标准库。

```sh
lake build
work=$(mktemp -d)
python3 examples/one_bit.py --out "$work"
lake env lean "$work/Witness.lean"
```

示例把专家 0 第一行偏移 62 处的字节从 33 改为 49。这个字节的高四位存放第
125 个位置的权重（从 0 计数），恰好该位置的测试输入为零。修改前后的精确点积
相等，换成全 1 的 BF16 向量后却相差 ¼。完整校验无需提供测试向量，就会拒绝文件
并输出一段 Lean 证明。只要给定源和目标的这两个字节，Lean 内核就能重新计算地址，
证明无论其余字节为何都必须拒绝。填充区错误只需要提供一个目标字节。文件来源
和读出的字节是证明的外部前提。

## 转换与校验 Safetensors

```sh
d=$(mktemp -d)
python3 scripts/mx.py demo --out "$d"
python3 scripts/mx.py pack "$d/source.safetensors" "$d/copy.safetensors"
python3 scripts/mx.py check "$d/source.safetensors" "$d/copy.safetensors"
python3 scripts/mx.py probe "$d/source.safetensors" "$d/copy.safetensors" --expert 2 --row 1
python3 scripts/mx.py unpack "$d/copy.safetensors" "$d/recovered.safetensors"
```

`demo` 生成并校验一个包含三个专家的确定性样例，覆盖行、列两类填充。
`check` 可以直接读取第三方按[本项目布局](docs/layout.md)生成的目标文件，
无需再生成一份目标权重。添加 `--certificate Witness.lean` 后，遇到不匹配的
字节时会导出并检查证明。用 `probe --bf16 X.raw` 可以传入自己的小端 BF16
向量。输出文件必须是新路径。命令输出单个 JSON 对象，
退出码 0 表示成功，1 表示不匹配，2 表示输入或文件操作错误。

源文件可以包含无关张量。用 `--layer N` 指定层号，默认选择第 0 层。支持
原始格式和 Hugging Face 格式的张量名称，三个字段须位于同一文件。
`unpack` 在检查填充后用原始格式的名称恢复三个字段，省略其他张量及元数据。

## 在 GPT-OSS 20B 上的实验

[实验脚本](examples/gpt_oss.py) 读取
[固定版本的两个权重文件](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee)
中第 0 层、第 0 个专家的投影。两个版本的 8,824,320 个源字节完全一致。
我们转换了 16,588,800 个系数，用独立 Python 实现逐字节核对 9,020,160 个目标
字节，逆转换后恢复原始投影，并用有理数计算独立核对了四个仿射输出。

我们在本地注入错误，把缩放因子按行主序写入声明为分块布局的目标张量。
首处偏差位于目标缩放因子偏移 4。内核从源偏移 5,760 读出 121，从目标偏移 4
读出 122，核对源偏移 92,160 和目标偏移 47,104 处整组 16 字节的 FP4 数据，
证明 32 个权重都变成了两倍，且第 0 个权重确实发生变化。

### 复验完整专家投影的正反证书

```sh
# 可选联网测试。两个固定版本合计读取约 17.7 MB。
python3 -S examples/gpt_oss.py --fetch --compare --verify-full
```

正例在内核中覆盖全部 5,760 行，证明逆转换完整恢复源字段，且所有有限 BF16
输入下的精确仿射输出相等。反例从两份完整投影重新计算字节读数并比较同组载荷。
这两份证明均无需假设已观测到的字节值。每份证书约 35 MiB，复验需预留数分钟和数 GiB
内存。[完整复验记录](examples/full.json)中保留了便于复现的摘要。脚本先重新生成并检查
两份证明，再比较记录。

加 `--save-full 新目录` 可保留三份 Safetensors 文件和两份证明，之后可
[离线复验](docs/layout.md#full-expert-replay)，也能用 Nanoda 和 SDK 独立检查。
Rust Safetensors、NumPy 与 ml_dtypes 对解码结果逐一核对，发现本地注入的错误改变了
529,920 个缩放因子中的 236,900 个，以及 **16,588,800 个有效权重中的 6,176,186 个**。
上述组的第 0 个权重从 −3/64 变为 −3/32。这些数量来自差分实测。

省略 `--verify-full` 时仅复现原有[实验记录](examples/gpt_oss.json)。
原有[短证明](examples/GptOss.lean)仍以两个观察到的字节作为拒绝前提，倍增还需假设
同组载荷不变。用 `python3 -S examples/pair_from_gpt_oss.py --fetch` 可从两个
固定版本重新提取并逐字节复验仓库中的小样本。


## 验证

```sh
scripts/check.sh
# 可选的 leanexport 与 Nanoda 独立复验
python3 -S tests/replay_pair.py
python3 -S tests/replay_shards.py
# 可选的 Rust Safetensors、NumPy 和 ml_dtypes 差分测试
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r requirements-sdk.txt
scripts/check.sh --sdk
```

离线测试把构建警告视为错误，按 Lean 标准公理白名单检查证明依赖，用
`leanchecker` 重放内核检查，在分块边界上与独立实现做差分测试，并覆盖格式损坏、
权重改动和证书重放。SDK 测试独立解码每个有效权重，给定一组 BF16 输入，
用有理数逐一核对全部 66 行结果。正确布局下所有输出一致，错误布局下有 61 行发生变化。
GitHub 工作流仅支持手动触发。

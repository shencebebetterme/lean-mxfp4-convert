# 按不等长区间把 MXFP4 载入各个 BF16 进程

[English](shards.md) · [项目说明](../README.zh-CN.md) · [Lean 证明](../ModelConversion/Deploy.lean) · [校验器](../scripts/check_shards.py) · [采集脚本](../scripts/capture_shards.py)

即使张量形状、数据类型和全 1 输入的输出都正确，分片载入也可能错位。
每个字节存两个 FP4 值。列号 21 位于高半字节。若按字节向下取整，读取就会
从列号 20 开始。

## 离线复验

使用 Lean 4.35.0、Python 3.10 以上版本和支持硬链接的本地文件系统。
在项目根目录执行以下命令，用新目录保存证书。

```sh
lake build
out=$(mktemp -d)
for name in split alternate misaligned; do
    expected=0
    if [ "$name" = misaligned ]; then expected=1; fi
    for mode in write verify; do
        status=0
        python3 -S scripts/check_shards.py "examples/shards/$name.json" \
            "--$mode" "$out/$name.lean" || status=$?
        test "$status" -eq "$expected" || exit 1
    done
done
```

每次证明完成后输出一个 JSON 对象。直接运行
`python3 -S scripts/check_shards.py INPUT.json` 也会调用内核。
用 `--write NEW.lean` 保存新证书，用 `--verify FILE.lean` 逐字节比较所给证书
与重新生成的证明。

| 退出码 | 含义 |
|---|---|
| 0 | 内核已验证一致性证明。 |
| 1 | 内核已验证拒绝证明，报告中的 `error` 指出问题。 |
| 2 | 输入格式、文件或工具错误，或标准错误流中出现 `certificate mismatch`。没有通过验证的报告。 |

正反两类证书都包含原始请求的 SHA-256、各个物理字段的小端整数、形状和探针结果。
校验器只把重新生成的代码经标准输入交给 `lake env lean --trust=0`，所给证书只作
字节比较。文件移动后仍能复验。给原 JSON 加一个换行，解析出的数据不变，证明文件
会变化。也可以用 `leanexport` 和 Nanoda 独立核查三份新生成证明中的全部公开定理。

```sh
python3 -S tests/replay_shards.py
```

## 故障记录

[项目中已有的权重样本](../examples/pair/README.md)从 OpenAI GPT-OSS 20B
裁剪并重新打包，采用 [Apache 2.0 许可证](../LICENSE)。以下记录均来自第 0 层
的专家 0，各自包含一个新打包的源投影文件和三个完整的 BF16 分片文件。
行列编号从 0 开始。

| 输入 | 原始行号 | K 轴各段宽度 | 权重字数 | 结果 |
|---|---|---|---:|---|
| [split](../examples/shards/split.json) | 10–11 | 21、53、22 | 192 | 接受 |
| [alternate](../examples/shards/alternate.json) | 0–3 | 33、17、14 | 256 | 接受 |
| [misaligned](../examples/shards/misaligned.json) | 10–11 | 21、53、22 | 192 | 在 rank 1 的局部第 0 列第 0 行拒绝 |

故障来自我们在调用端故意写错的裁切起点。rank 1 把 [21, 74) 的输入乘上了
[20, 73) 的权重。两行在列号 20 和 73 上的值都是 (1/32, −1/32)，因此错移后
每行的和保持不变。99 个 BF16 字发生变化，其中 98 个数值改变，另外一处只改变
了零的符号。首个错误系数从 −3/64 变成 +1/32。在坐标 21 上取单位向量，可以直接
看到这一差异。

| 精确输出 | 正确分片 | 错误分片 |
|---|---|---|
| 全 1，rank 1 归约前 | 31/128、−27/64 | 31/128、−27/64 |
| 全 1，归约后 | −65/256、−71/64 | −65/256、−71/64 |
| 第 21 个坐标上的单位向量，归约后 | −159/256、−41/64 | −139/256、−45/64 |

## 格式与限制

输入为键名唯一的 UTF-8 JSON 对象。[split](../examples/shards/split.json) 给出了完整实例。

| 键 | 内容 |
|---|---|
| `format` | 固定字符串 `mxfp4-bf16-shards-v1`。 |
| `notice` | 可选的来源说明。 |
| `layer` | [0, 2⁶³ − 1] 内的整数，用于匹配源张量键名。 |
| `source` | 含投影的完整 Safetensors 文件，采用规范的带填充标准 base64。[两套源键名](layout.md#safetensors-command)选用一套。 |
| `shards` | 按 rank 顺序排列的 Safetensors 文件数组，编码方式同上。 |
| `lane` | 小于 32G 的非负整数，表示单位向量取 1 的位置。 |
| `probes` | 含下述六个必需字段的对象。 |

设有 E 个专家、R = 2H 行交错的 gate/up 权重，每行 G 个分组。源文件包含
U8 权重块 [E,R,G,16]、U8 E8M0 尺度 [E,R,G] 和 BF16 偏置 [E,R]。偶数列取
低半字节。各个 rank i 只含 `weight` BF16 [E,Kᵢ,R] 和 `bias` BF16 [E,R] 两个张量。
全部张量连续存放，采用行优先的小端布局。rank 0 完整复制源偏置，保留零的符号，
其他 rank 存正零。从文件形状读取各个 Kᵢ，要求总和等于 32G。每个 rank 的起点
等于先前所有分片的宽度之和。进程使用输入向量中相应的连续片段。

`full_ones` 与 `full_basis` 是未分片的仿射输出。`local_ones` 与 `local_basis`
是 SUM 归约后的共同结果。每项均为按专家、行排序的 E×R 个带符号十进制字符串。
`partial_ones` 和 `partial_basis` 是归约前每个 rank 的对应向量组成的数组。
每个字符串记录以 2⁻¹³³ 为单位的整数，最多 96 位数字，可有负号，无前导零，
不接受负零。全 1 输入和单位向量中的 1 都取精确值。

JSON 上限为 512 KiB。各维度均为正数，支持 1–64 个 rank，源和目标各自最多
2,048 个权重系数。两侧容器都由[原有的 Safetensors 解析器](layout.md#safetensors-command)
读取。rank 顺序和各维度参与解释，文件元数据只由摘要绑定。若张量名或元数据含有
未配对的 Unicode 代理码，或文件头中的维度或偏移量带符号（包括 `-0`），
校验器返回退出码 2，不生成证明。未知请求或探针字段、
类型与形状不合、重复键均属格式错误。格式正确但覆盖范围、零符号、偏置所属进程、
有限性、系数或实测结果不符合约定，会生成拒绝证明。

## 内核检查的结论

[ModelConversion.Deploy](../ModelConversion/Deploy.lean) 在同一个 `Trace`
类型上给出可执行谓词和一般定理。校验器对每个 rank 的局部位置，比较有限
BF16 数值和符号与按原始 E8M0 尺度解释的 FP4。无法用有限 BF16 精确表示的
值不能通过。E8M0 码 255 保留。正负零数学上相等，但编码不同。

* `coverage` 证明各段按序拼接恰好覆盖完整的 K 轴。`lane` 证明逐项对应。
* `matrix_sound` 对任意行、整数输入向量、偏置的整数倍率证明局部仿射结果之和
  等于完整映射。证明把精确点积分段，并证明只计一次偏置，无需假定两组探针相等。
  `sound` 把它应用于通过校验的记录。
* `bf16` 把偏置倍率设成 2¹³³，给出与 `Source.affineBF16` 相同的结果，
  单位为 2⁻²⁶⁶。`agrees_tiled` 将该证明与已有的分块布局审计组合。
* [`repartition`](../ModelConversion/Repartition.lean) 比较同一源投影下通过检查的
  两种分片。证明先由精确值及符号推出 BF16 系数的两个字节唯一，再推出按 K 轴
  顺序收集权重后，每一行都逐字节相同，允许 rank 数与分界位置不同。
* `ShardReplay.measured` 重算两组观测及每个 rank 归约前的值。
  `ShardReplay.reduced` 证明它们的精确和等于记录的归约结果。故障记录还含
  `rejected`、`changed`、`collision` 与 `discrepancy`，其中最后一条用单位
  向量输出反驳全输入等价性。仅零符号不同的拒绝没有这一推论。

[离线测试](../tests/test_shards.py)逐一翻转 `split.json` 张量载荷中的 4,016 个比特。
Python 适配层每次都能检测到物理字段的错误。测试另选多种故障交给内核复验。

## 在三个 CPU 进程中重采

可选采集环境为 Linux x86-64、CPython 3.13.2、本机回环接口上的 Gloo 进程组
和[锁定版本的依赖](../requirements-shards.txt)。安装依赖后无需联网。

```sh
work=$(mktemp -d)
python3.13 -m venv "$work/env"
. "$work/env/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
python -m pip install -r requirements-shards.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LEAN_NUM_THREADS=4
python scripts/capture_shards.py --out "$work/new"
for f in examples/shards/*.json; do cmp "$f" "$work/new/${f##*/}" || exit 1; done
scripts/check.sh --shards
```

[采集脚本](../scripts/capture_shards.py)校验[已有样本](../examples/pair/tiled.json)
中源文件的摘要。每个进程通过 `safe_open.get_slice` 读取相交分组，调用
`transformers.integrations.mxfp4.convert_moe_packed_tensors` 解码并转置为
[E,K,R]，沿 K 轴裁切，写入并重新读取本地 Safetensors。PyTorch 以 binary64
执行 `bmm`，Gloo 执行 `all_reduce(SUM)`。父进程比较各个返回值，复核各段结果，
并用同一解码函数另跑完整投影。JSON 保留一份共同的归约结果和各 rank 的部分和。

[可选测试](../tests/shards_sdk.py)还会对每个正例独立运行单进程载入。
Lean [联合核对两份记录](../tests/repartition.py)，证明三进程收集的权重与单进程
结果逐字节相同。离线测试也比较三进程和四进程的分片，覆盖两个专家、次正规数
和正负零。

同一套测试遍历起点模 32 的每一种余数，取宽度 1、31、
32、33 和剩余尾段，分别按正确位置与向下对齐到字节的位置读取。共 320 个区间、
884,928 个 BF16 字。80 次奇数起点的按字节对齐均错移一列。每个张量都和完整
66 行解码结果中的对应区间比对。

证明依赖可信的源投影选取、采集、rank 顺序、激活切片、解析、摘要和字段到字面量
的转换。范围限于所给物理字段上的精确算术和两组实测探针。一般浮点累加、通信
内部实现、GPU 内核、非线性运算、路由和端到端推理均未覆盖。

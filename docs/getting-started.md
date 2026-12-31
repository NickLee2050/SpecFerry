# NP101 构建与运行

EP 由 x86 主机经 PCIe 控制，SoC 在 RISC-V 板上执行。以下命令从仓库根目录运行。
准备和打包均在主机完成。**每次部署或执行前**，先查[恢复指南](np101-recovery.md)、
本机故障台账、停机标记及当前设备状态。离线验证和历史实测都不能单独证明设备可用。

RK1828 另见[板端构建](rk1828/deployment/qwen4.md#board-build)及
[离线编译](rk1828/deployment/inference-roadmap.md#offline-compilation-on-fpga03)。

## 依赖与术语

主机需 Rust 和 Cargo 1.89 以上、CMake 3.21 以上、Ninja、Clang、libclang、
bindgen 及已缓存的项目依赖。目标 SDK、驱动、权重和编译图另备，见
[SDK 限制](np101-sdk-driver-validation-report.md)。
调用厂商离线编译器还需其根文件系统（rootfs）、Bubblewrap（`bwrap`）和普通用户命名空间。
无需在板上安装 CLI 或 Python。

| 术语 | 含义 |
|---|---|
| 检查点 | 原始权重、分词器与配置。导出的权重包含 `weights.bin`、`weights.index` 和清单 |
| NBG | 离线编译的网络二进制图，绑定来源权重、公开端口、精度和 SDK 身份 |
| Prefill / Decode | 处理已知输入 / 逐个生成后续 token，注意力复用键值缓存（KV） |
| FFN / FCL | 解码层的前馈网络 / SDK 中用于投影的全连接层 |
| C128 / M8 | 容量 128 个位置 / 每次调图 8 行，均可与实际输入长度不同 |

按[项目规则](../AGENTS.md#no-sha256)核对来源、发布编号、文件集合、长度、格式、
版本、端口、精度和预算。发布编号不从文件内容计算，不能证明内容逐字节相同。
原有部署、历史记录及故障证据保留原样。新发布使用新目录。

## 构建

首次使用先[构建 CLI](specferry.md#构建与试用)。参照[配置示例](../.specferry/local.example.toml)
在本机的 `.specferry/local.toml` 填写相应目标路径。更新前确认在用任务已固定其程序。
先预览所需命令和缺少的依赖，再按实际目标构建。

```sh
cmake --preset cli
cmake --build --preset cli
specferry compile program --name runtime --target np101-ep,np101-soc --dry-run
```

两种构建均提供Qwen执行器 `specferry_qwen_generate` 和监护程序 `specferry_supervise`。
默认写入 `build/runtime/<target>/default/release/`，加 `--debug` 使用相邻的
`debug/`。板测使用 Release。离线测试及显式设备检查见[测试指南](../tests/README.md)。

### EP

`[np101-ep]` 的 `sdk_include` 和 `sdk_lib` 默认分别为 `/usr/inc` 和
`/usr/lib/ljmicro`。在 x86_64 主机上编译。正式运行要求匹配的内核、已安装的 EP
运行库和 `/dev/galcore` 访问权限。环境检查只核对内核，不加载驱动，不运行推理。

```sh
specferry manage env --target np101-ep --check
specferry compile program --name runtime --target np101-ep
```

### SoC

需 Rust 的 `riscv64gc-unknown-linux-gnu` 标准库、配套 LLD、厂商 RISC-V
GCC V2.6.1 工具链和板端 SDK 快照。示例取自标准安装路径，请按本机实际位置填写。

```toml
[np101-soc]
toolchain = "/opt/np101/gcc-2.6.1"
sdk_include = "/opt/np101/sdk/include"
sdk_lib = "/opt/np101/sdk/drivers"
```

```sh
specferry manage env --target np101-soc --check
specferry compile program --name runtime --target np101-soc
```

检查用 Clang 与目标系统库验证符号和链接，正式交叉编译使用厂商系统库和 LLD。
两者均不连接板卡。部署前还须检查板端 `/np101_driver/build/sdk/drivers` 中的库和
`galcore.ko`，已加载模块的构建信息须与受支持的驱动匹配。

## 准备与运行

### 离线准备 Qwen 请求

本例使用本地 `Qwen/Qwen3.5-0.8B` 文本检查点和 C128 的 SoC 配置。把
`CHECKPOINT` 换成含分词器、对话模板及生成设置的目录。已有有效权重包时复用其
`pack_id` 及相应图包。重新导出会生成新的权重包编号。请自行提供检查点目录。

```sh
specferry manage artifacts qwen export-weights --model CHECKPOINT \
  --output .cache/deploy/qwen-weights --capacity 128
```

将以下执行选项保存为仓库根目录下的 `qwen-options.json`。本例使用 18 个 M1
DeltaNet 混合器和 24 个 M8 FFN。更换宽度时同时调整请求和模型包。

```json
{
  "projections": "shared-fcl",
  "kv_write_mode": "mapped",
  "ffn_batch_tokens": 8,
  "delta_batch_tokens": 1,
  "decoder_layout": "fused-attention-norm",
  "state_commit": "ffn"
}
```

```sh
specferry manage artifacts qwen prepare --target soc --model CHECKPOINT \
  --deployment .cache/deploy/qwen-weights --options qwen-options.json \
  --prompt 'Write a short invitation to dinner tomorrow.' --capacity 128 \
  --max-new-tokens 16 --repeats 1 --reference --output .cache/requests/qwen-dinner
```

`--options` 读取 JSON 文件。`--reference` 同时生成独立的 CPU 预测、隐藏值、递归状态和
KV 快照，打包及执行需要这些参考。输出上限为 1–64 个 token，重复次数为 1–3。
各次生成重置历史，共用一次初始化及同一执行时限。初筛先测一次。

以下用已经核验的图组 `M1`、`FFN8` 组装模型包。缺少图组时用
[导出器](../tests/README.md#导出器)。`qwen export-graphs` 单独运行只导出 ONNX。
要调用厂商编译器并发布完整图组，还需 `--all-layers --rootfs ROOTFS`、
`--sdk-dir /opt/np101/sdk/drivers` 和新的 `--package-output` 目录。
`--output` 用于编译中间文件和日志，与发布目录分开。

```sh
specferry manage artifacts qwen package --target soc --deployment .cache/deploy/qwen-weights \
  --request .cache/requests/qwen-dinner --mixers M1 --feed-forward FFN8 \
  --output .cache/deploy/qwen-model
specferry manage artifacts qwen verify-package --target soc \
  --deployment .cache/deploy/qwen-weights --request .cache/requests/qwen-dinner \
  --package .cache/deploy/qwen-model
```

### 用 JSON 保存准备参数

将以下内容保存为仓库根目录下的 `prepare.json`。本例沿用 Linux 768 MiB、
SYSTEM 池 2048 MiB 的既有布局。先核对实际[内存布局](np101-status.md#soc-deployment-and-memory)，
**禁止将部署包用于不同的布局**。工具不修改分区、内存映射或驱动参数。

```json
{
  "schema_version": 2,
  "model_family": "qwen3_5",
  "binary": "build/runtime/np101-soc/default/release/specferry_qwen_generate",
  "deployment": ".cache/deploy/qwen-weights",
  "package": ".cache/deploy/qwen-model",
  "request": ".cache/requests/qwen-dinner",
  "sdk": "/opt/np101/sdk",
  "linux_memory_mib": 768,
  "linux_memory_reserve_mib": 64
}
```

```sh
specferry manage artifacts check-preparation --config prepare.json
specferry manage artifacts bundle --config prepare.json --output .cache/deploy/qwen-dinner
```

`check-preparation` 只检查配置结构。打包时按 JSON 所在目录解析路径，核验模型、
参考、图和 SDK。五个路径均必填。监护程序须与 `binary` 同目录，SDK 根目录须含
`drivers/` 和 `include/CL/`。请求中的 `run-options.json` 决定执行选项。
Qwen 额外提供 `request_options` 时，其解析结果须与请求完全一致。旧版独立
`prefill_package` 字段不再接受，预填充图在上一步用 `qwen package --prefill` 合入。
未知或重复键会被拒绝。发布后不得修改 `bundle.json`。

可选的 `linux_memory_mib` 取 512、640 或 768，分别对应 SYSTEM 池
2304、2176 或 2048 MiB，省略时为 640。Linux 最低空闲量
`linux_memory_reserve_mib` 默认 64，可选 32–512。数值单位均为 MiB。
启动前根据已测峰值、SDK 工作区及系统余量核算预算，运行中不得放宽。
布局字段通过格式检查并不表示模型已在相应板卡上验收。

### Qwen 预填充组合

下表中的宽度分别对应 `delta_batch_tokens` 和 `ffn_batch_tokens`。分块组合
沿用共享 FCL 投影、映射 KV、融合注意力归一化和 FFN 状态提交。
保留 M1 混合器供逐词解码和尾块使用。下表列出可配置范围。
Rust执行器的[短请求实测](np101-status.md#rust-soc)中，16 / 8在准备阶段触及Linux内存下限。

| DeltaNet / FFN | 图和请求限制 | 应用常量预算 |
|---|---|---:|
| 1 / 1 | C64、C128 或 C512。省略执行选项使用 SoC 默认配置，第 9 层 FFN 由 SDK 算子构建 | 1024 MiB |
| 1 / 8 或 16 | C128 或 C512，24 个 FFN 均用编译图。C512 的实测请求范围见状态文档 | 1024 MiB |
| 8 / 8 | C128 或 C512，另需 18 个完整的 M8 DeltaNet 图，C512 曾使用部分 VIRTUAL 内存 | 1408 MiB |
| 16 / 8 或 16 | 仅 C128，常驻 18 个 M16 DeltaNet 图及六个 M16 注意力图 | 1472 MiB |
| 32 / 32 | 仅 C128，按下文的混合宽度执行 | 1472 MiB |

各项非常量预算均为 1024 MiB。逐词和 M8 配置历史布局为 Linux 768 MiB、
SYSTEM 池 2048 MiB。常驻 M16 和混合宽度采用 Linux 640 MiB、SYSTEM 池 2176 MiB。
`handwritten_ffn_layer` 记录使用 SDK 算子构建的 FFN 层号，从零开始，与采用
MatMul 还是全连接无关。SoC 单步 FFN 为 9，批量 FFN 为 -1，由请求生成器填写。
拆分投影和共享投影的 DeltaNet 图已停用。

**完整 M8 预填充。** 将两项宽度设为 8。在 `qwen export-graphs` 中使用
`--part mixer --batch-tokens 8 --outer-product multiply --fuse-input-norm`
及 `--joint-state-reads --all-layers`。组装时给 `qwen package` 增加
`--prefill PREFILL8`。图组须与来源权重、容量和 SDK 匹配。
该组合仅限 SoC。见[实测范围](np101-status.md#complete-block-qwen-prefill)。

**常驻 M16 预填充。** 先按上表选定执行宽度。已有带来源清单 `mixers.json`
的 VPMN 1.17 图组时，可按下例核对描述符并导入。仅有旧 `stream.json` 和
`0.nb` 至 `23.nb` 不足以核验来源。组装时加入 `--prefill PREFILL16`。
见[验收范围](np101-status.md#resident-m16-integration)。

```sh
specferry manage artifacts qwen import-prefill --source SOURCE --package M1 \
  --deployment .cache/deploy/qwen-weights --output PREFILL16
```

**[C128 性能基线](np101-status.md#uint8-projection-and-ffn-baseline)。**
两项宽度均为 16。历史部署使用 UINT8 M16 FFN 及 UINT8 混合器，解码复用这些 FFN。
保留原 UINT8 部署包与独立的两份 FP16 数值参考包。宽度参数不选择量化方式，
不能据此认定新导出的图复现了历史精度或速度。

<a id="qwen-c128-mixed-prefill"></a>

**C128 混合宽度预填充（实验配置）。** 将两项宽度同时设为 32。
18 个 DeltaNet 层和对应 FFN 每次处理 32 行，六个注意力层和对应 FFN 仍处理 16 行。
按层号组装全部 24 个 FFN 和 24 个预填充图。导入时沿用上例，改用匹配的混合宽度图组。
见[整模速度与数值差异](np101-status.md#qwen-u8-mixed-results)。
保留原 UINT8 M16 对照，并核对非整块输入的开销和实际回答。

该组合不为尾块额外保留一套模型。仅当初始历史为空且输入长度除以 32 余 16–31 行时，
先取 16 个真实输入。每个 DeltaNet 层在首块前补 16 行零，复用 M32 图，只输出真实行。
注意力、旋转位置编码、KV 和后续层均不计补零行。有历史时禁止补零。例如初始 49 行
在 DeltaNet 中分成 16、32、1 行，末行使用逐词混合器。末层注意力始终更新 KV，
只在无需发布输出的完整块上跳过没有后续消费者的 FFN。

**导入已有的UINT8图。** 沿用`qwen import-prefill`及`qwen package`。图组须携带当前
版本的清单、权重来源、SDK信息和各层的端口顺序。常规编译图不指定实现类型。
已量化的混合器和FFN在每层的`metadata.implementation`中写入`{"kind":"uint8"}`。
量化针对图内的投影和FFN，图的外部端口仍为浮点。现有导出命令不执行UINT8标定。

**OpenCL混合图。** 仅限上述C128混合宽度配置。18层DeltaNet一起选用
`{"kind":"packed","output_bytes":N}`，其中N为该层输出投影文件的实际字节数。
各层的`path`指向输入投影，清单中的逻辑端口仍描述完整DeltaNet。
同目录提供`out00.nb`、`taps00.bin`等输出投影和卷积系数文件，后缀数字为两位层号，
另放一份不含训练权重的`products.nb`。每层单独计入递归图的常量。
OpenCL前处理源码随执行器编译，设备在准备阶段构建一次，逐词解码继续用原单步图。
注意力和FFN仍选用UINT8图。切换回普通UINT8预填充图组即可停用OpenCL。
导入只支持已核对端口和输出编号的图，详见[离线验证范围](np101-status.md#rust-uint8)。

### 受监护的 SoC 部署与运行

以下命令连接设备。先按[恢复指南](np101-recovery.md)确认独占、存储、
已加载驱动、内存布局、SDK 和故障状态。示例使用已固定主机密钥的 SSH 别名 `np101`。
板端需 root 访问 `/root/specferry-soc`、`/dev/kmsg` 及 debugfs 中的驱动计数。
主机需获准只读执行 `sudo -n journalctl`，且与 EP 驱动隔离。
命令不授予权限、不改网络、不重置驱动。部署只核验和写入文件，不启动推理。

```sh
specferry bench np101 deploy .cache/deploy/qwen-dinner --host np101
specferry bench np101 run .cache/deploy/qwen-dinner --host np101 \
  --output .cache/runs/qwen-dinner --prepare-timeout 240 --timeout 300
```

默认板端目录为 `/root/specferry-soc/bundles/` 下与本地包同名的直接子目录。
若指定 `--remote`，在部署和运行时沿用同一绝对路径。
已部署且内容未变时，下次先重查硬件和标记，再用新的输出目录运行。
准备和执行分开计时，退出后至少观察 10 秒，再次启动前重读完整内核日志。

- 若传输可能已完成，用 `deploy BUNDLE --verify-only` 对照本机清单和 SDK。
  成功后更新板端部署记录，不上传载荷、不解除停机。保留失败现场。
- `deploy BUNDLE --reuse-from /root/specferry-soc/bundles/NAME` 从已验证、
  不依赖其他包的同级目录复用数据。模型系列、SDK、权重编号和文件记录相符时
  可共享整个权重目录。Qwen 的模型编号和文件记录也相符时再共享整个模型目录。
  中途不能改动来源目录或记录。使用该来源的所有部署停用前须保留它。
- SSH 中断后只取回**同一次运行**的记录。使用原包和原输出目录，不重新提交模型。

```sh
specferry bench np101 collect .cache/deploy/qwen-dinner --output .cache/runs/qwen-dinner
```

本地分查性能和健康。仅有 `measured.*.json` 会缺少 `board/result.json` 等健康记录。
查询结果不能授权下一次运行。

```sh
specferry analyze performance --target np101-soc --location .cache/runs/qwen-dinner
specferry manage env --target np101-soc --location .cache/runs/qwen-dinner --show
```

### EP 生成

EP 与 SoC 分开准备。Qwen 在 `prepare`、`package` 和 `verify-package` 时选择
`--target ep` 并使用匹配的 EP 图组，不套用 SoC 的共享 FCL 和分块方案。

```sh
specferry bench np101 ep --deployment QWEN_WEIGHTS \
  --request QWEN_REQUEST --package EP_MODEL --output QWEN_RUN --prepare-only
```

以上仅检查输入。EP 基线已冻结，仅在有明确需要、满足运行前检查并选定独立对照后，
才去掉 `--prepare-only` 执行。EP 子进程总时限最多 300 秒，退出后至少观察 45 秒。
见[状态说明](np101-status.md)与[监护限制](np101-recovery.md)。

# RK1828 推理指南

部署前先查[停机限制](#再次上板前)，再按[当前问题](../../../TODO.md#rk1828当前计划)
选择[可用部署](../models/model-portfolio.md#各模型的优化进展)和
[测试规模](../performance/benchmark-turnaround.md#选择测试层级)。
测量见[同条件请求](../performance/context-scaling.md#跨模型-prefill)。
[12 月发布版](../models/whole-model-coverage.md#首批发布检查清单push-1)仅作历史基线。

## 在 fpga03 离线编译

已核验的权重和完整部署包存于 `~/models/SpecFerry/`。RKNN3 各进程独用 NVMe 临时目录。
每层文件关闭后，将编译产物、放置报告和元数据写入主目录所在文件系统的新暂存目录，
再重命名就位。持久化期间可从 NVMe 并行传板，不计时。打开前验证完整部署包，传板期间禁止计时。

2026-12-18 使用 RKNN3 1.2.0 转换时，仅在构建进程启用已有 GCC Toolset 13，
因 SDK 拒绝 RHEL 8 默认 GCC 8.5。跟踪显示生成的 makefile 已并发运行 16 个任务，
用自带 Clang 23.1 生成 `riscv32-rknrv-unknown-elf` 代码。更换主机编译器只影响版本检查，
不切换 NPU 后端。

自带 Clang 和 LLVM 库要求 GLIBC_2.29，系统为 2.28。隔离构建用 SDK 工具链私有副本和
fpga02 的配套用户态加载器及库（glibc 2.31），仅为副本程序及 LLVM 库设置解释器和库搜索路径。
保留系统加载器和厂商原件。按工作进程配置定位已验证工具链，历史构建用
`width-reuse-mzFvK5x2` 的 `control/env`，临时路径可能失效。私有主目录与权重绝对路径分开。

RKNN3 在**工作进程最终环境**的 `$HOME/.local` 下找 RISC-V 工具。
12 月 22 日四个 Session 转换因各自独立主目录解包了原版工具链，
Clang 和 LLVM 库均要求 `GLIBC_2.29`，代码生成退出码为 2。原私有目录中修补版仍可用。
只查登录环境、GCC 或 Python 导入会漏检。

加载已验证环境后保存其私有主目录。工作进程如需更换 HOME，须先设定。
每次启动 Python 前（含重试）在工作子 shell 中执行下列检查。主机无仓库时随工作脚本带上检查工具。

```bash
verified_home=$HOME
export HOME="$worker_dir/home" TMPDIR="$worker_dir/tmp"
mkdir -p "$HOME" "$TMPDIR"
bash "$repo/tools/deploy/export/rk1828/check_toolchain.sh" "$toolkit" "$verified_home" || exit 1
```

`toolkit` 包含 `rknn/3rdparty`。脚本匹配精确归档版本，仅在私有空位链接已验证目录，
遇冲突拒绝安装，并用进程实际路径编译和链接 RISC-V 目标文件。
运行中只可在 SDK 解包前接入此链接。失败时保留现场，在新运行中复用已关闭的 ONNX 文件。
代码生成失败查 `tmp/model_build/compiler_config.json` 记录的路径。

按可用内存、临时空间和单进程峰值决定并发数。Gemma4-12B W8 用 8 个进程在第 10 层、
4 个进程续编在第 45 层发生 SIGSEGV。两次都在 SDK 内存优化阶段、目标代码生成前。
出错层单独编译均成功，ECC 计数为零，不能据此判定并发或硬件是原因。
保留失败记录，核验完成层后在新目录补编缺层，先后复用 17、47 层得到完整 W8 包。
E4B 两套 M128 图各用 4 个进程完成，每种精度含 42 个解码层和逐层嵌入图。

## 测量规则

**分开测量后端。** SpecFerry 改动须与同负载的纯 SpecFerry 基线比较。
独立测量的纯 RKNN3 LLM Session 可作外部对照。缺少纯后端结果时保留问题。
仅共用测试驱动或普通 RKNN3 图接口不算混合。

同一路径由 SpecFerry 和 Session 分段编译或执行时，整次标为**混合执行，仅供诊断**。
即使仅计 Session 后段，前段来自 SpecFerry 也适用。保留原始计时、回调、张量和失败记录定位问题。
即使释放成功，也禁用混合数据计算加速比、估计性能、排名或计入任一后端覆盖。
不得扣除一方耗时或拼接不同运行的阶段。改动须在纯 SpecFerry 中独立验证后才能报告收益。

每次测一个模型的单个自回归请求。首 token 延迟（TTFT）含首次预测。
实际输出 N 个 token 时，报告生成墙钟时间、N / 墙钟时间和首 token 后的
Decode 速度 (N − 1) / (墙钟时间 − TTFT)，速率单位 tok/s。N ≤ 1 时 Decode 无定义。
准备和重置单列，不计入生成。计入所有状态转换、等待及必要 IO。
有切换时单报第二个 token 等待。提示处理另测，回放速率不可当生成速度。

遵守[采样和复用规则](../performance/benchmark-turnaround.md#选择测试层级)。
新增剖析时同负载按关、开、关测量。记录准确输入、实际长度、精度、版本、放置、内存峰值及原始样本。
按相同历史比较状态。执行约定不变时要求逐位一致，算术改变时记录相对 L2、峰值误差、
首个分歧 token 和回答文本。达到模型验收标准前仅作诊断，差异在实测波动内时结论未定。

## Qwen3.5 对比

### 扩大 Prefill 宽度前先确认可重复性

Qwen3.5-0.8B 原 L21 图继续停用。
[M64 替代图](../models/whole-model-coverage.md#qwen35-08b-多宽度可重复性)
通过局部复测，完整模型的卷积和 KV 仍有差异。扩大宽度前先在 L8–12 对照相同运行状态，
含首次追加。9B 先隔离[块内偏移 36 的投影误差](../models/whole-model-coverage.md#qwen35-9b-投影精度)。
C128 与 C512 分设对照。仅在最后有效位置输出一个 token 无 Decode 区间。
新长度对比须预留最大输出空间。

### 分开考察 Prefill 的三个变量

| 变量 | 首轮取值 | 固定条件 |
| --- | --- | --- |
| token 分块长度 B | 16、32、64、128 | 求解器、核数、总有效行、初始和传递状态 |
| 求逆基础块 b | B=64 下取 1、4、8、16 | 精度、代数关系一致，先直接求解小对角块再合并 |
| 核数和注意力头放置 | 选定宽度下用 1、2、4、8 核 | 图边界、输入、精度和输出约定 |

先单变量筛选，再交叉验证优选组合。当前求解器从标量块逐次翻倍。
增大基础块要实际求解小块，跳过求逆层级会改变数学结果。
比较带掩码的全矩阵乘与紧凑分块乘，统计编译后真实形状、额外切片、工作区和调用数。
ONNX 掩码含零不能证明省去计算。先对照串行 FP64 验证块末状态，再验完整轨迹。

历史 0.8B 纯 SpecFerry 多宽度部署输入 96 个 token。TTFT 加速 10× 需约 115 ms，
仅 6 个注意力层已耗 133 ms。其他开销不变时，仅加速递推无法达标。多核 Prefill 须独立于单行结果复测。

### 分析 Decode 差距

- **状态处理。** 扩展[三层消融](../performance/qwen35-performance.md#递归状态消融)，
  比较只读、透传、布局转换和图内消费更新。查编译节点是否消去计算。
  FP16 存储配 FP32 运算仅供诊断，需验证长序列反馈。
- **稠密运算。** 固定权重字节数、运算量和放置，对比一次大矩阵向量乘和数次小矩阵向量乘，
  再加入归一化与状态操作。测每次调用及每字节开销。文件字节数除以时间不代表实测 DRAM 带宽。
- **按头并行。** 各 DeltaNet 头的投影、历史、状态留在所分配核，直到输出投影。
  统计初始分发、最终归约和整层耗时，与合并的单核图比较。保持累加顺序或报告数值漂移。
  完整请求有收益后再用于 Qwen4。

历史 0.8B 多宽度 SpecFerry 用时约 2.435 s，独立 Session 约 0.197 s。
2.238 s 差距中 TTFT 占约 1.082 s。后续 C2048 结果须比较
[实际回答长度](../performance/context-scaling.md#跨模型-prefill)，
一次切换就可能主导仅 3 个 token 的回答耗时。

## 四卡对照

可比生成结果和关键分层测试见[性能历史](../performance/qwen4-history.md)。
运行器见[构建和打包](qwen4.md)，C512 见[证据索引](../experiments/qwen4-phase-scaling.md)。
[最初配对对比](../experiments/qwen4-decode-investigation-results.md#复现)用 C128。
[流水线](../experiments/qwen4-pipeline-results.md)、
[精度和放置](../experiments/qwen4-decode-results.md)、
[重叠执行](../experiments/qwen4-decode-followup-results.md)与
[关键路径](../performance/qwen4-decode-gap.md)各有研究范围。
[双卡筛选](../performance/qwen4-decode-gap.md#双卡初筛)限定下一次混合实验。
流水放置解决容量问题。独立请求、预知未来位置和推测解码须分别测量。

## 再次上板前

四卡热运行的监护程序调用固定版本的内部接口 `specferry __rk1828-guard`，历史队列继续使用已固定的副本。各项检查均须通过，任何一项单独通过都不解除停机。

| 子命令 | 作用 |
|---|---|
| `owners PID0 PID1 PID2 PID3 /dev/dri/card1 /dev/dri/renderD129 /dev/pcie-rkep-*` | 仅此项需完整的进程可见权限。独立限时 8 秒，超时后 1 秒强杀，只允许四个已核实的代理。核对可执行文件、完整参数、来源和启动时间后，仅对温控服务或 `watch` 发起的 `rknn-smi info` 短暂等待，最多采样五次。成功输出 `owners` 和升序 PID，监护程序另验代理身份和映射。 |
| `cards SAMPLE`、`maps FILE BDF` | 离线检查四卡健康、热态 DDR 和 PCIe 计数，或核对单代理的 DMA 映射。 |
| `inspect SAMPLE LOG BOOT PID0 PID1 PID2 PID3` | 用初始记录复核一次热态观察。默认文本模式退出码 3 仅表示记录中仍有已确认的状态查询，不能据此认定释放。未知占用或其他错误立即停机。 |
| `verify LOG` | 离线读取 `release-plan.json`、`release-timing.json` 和 `observation-N`，复核 fast 或 shadow 的连续观察。须连续两次稳定，仅首次可有已确认的状态查询。间隔至少 250 毫秒和 1 秒，单次不超过 5 秒，总计不超过 16 秒。仍须完成各自的延迟复查。 |

多组图常驻时同时核对测试进程的 `Max open files`。例如 Qwen3.5-9B W4 C2048
的 M1/M64/M128 三组图在 systemd 用户服务的软上限 1024 下加载到 L26 报
`Too many open files`。同一二进制仅对本次服务指定
`--property=LimitNOFILE=4096:1048576`，实测可同时打开 1044 个描述符。先查本机硬上限，
勿照搬该数值或更改全局配置。登录 Shell 的 `ulimit -n` 不能代表后台服务的限制。

先读 [AGENTS.md](../../../AGENTS.md)、[存储规则](storage.md)、本地故障台账和全部相关标记。
保留出厂 CMA 和 RK3588 主设备路径。禁重启归档队列。新建受监督计划，板卡只由一方控制，
预定预算，核验部署和每核余量，监视内核并延迟复查释放。核对启动记录、代理身份和映射、
占用者、温度、DDR、内核时间线、PCIe 和存储。重启或换代理后遵守
[冷启动及热运行规则](../../../AGENTS.md#rk3588-与-rk1828)。
新故障、进程卡死或释放失败立即停机。应用退出不能证明恢复。

保留所有停机限制，含直接融合、合并单核头图、失败的宽 Prefill 和重复运行的两层 Qwen4 Session。
[12 月 23 日 MoE Session 故障](../models/whole-model-coverage.md#分组-moe-session-停用)
还波及此前通过的 W8 对照。该次启动下停止上板，重启后重新验证冷启动、热运行和多卡联合执行。
[W8 联合检查](../performance/context-pilots.md#运行资格验证)仅适用于相同启动、图集和放置。
逐卡通过不足以批准联合生成。保持默认值。

[混合 Session 故障](../models/whole-model-coverage.md#qwen4-混合-session-卸载故障与停用限制)
后两卡 DDR 低于基线。四卡最初均显示健康，停止十多分钟后设备 0 报零芯片。
内存未归还、清理不全或健康查询失败均立即停止。后续读数只记录变化，
即使恢复正常也须保留原限制，不得据此重试。

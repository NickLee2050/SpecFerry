# 测试与导出器

本指南涵盖两平台的离线测试与 NP101 工具。代码分工见[架构](../docs/development.md)，
SDK 要求见 [NP101 准备](../docs/getting-started.md)。按
[RK1828 测试选择](../docs/rk1828/performance/benchmark-turnaround.md#choose-a-test-tier)
选最小有效硬件测试。

## 目录

按范围与职责组织测试。`unit/` 检查本地约定，`integration/` 测命令和模拟部署流程，
`device/np101/` 放显式板测，`support/` 放测试专用辅助工具，`fixtures/` 存小型输入。

## CPU 检查

按改动选测试。默认工作区测试只离线运行 Cargo Release 测试，CTest 和 Python 须另跑。
用 `--debug` 显式改为 Debug。检查坏输入时保留 Release 测试，不能依赖调试断言。

```sh
specferry manage workspace --test --dry-run
specferry manage workspace --test
specferry manage workspace --test --debug --filter graph_chain
```

C++ 或 Python 检查前，用 `specferry compile program --name runtime --target native --dry-run`
预览不依赖 SDK 的构建。程序位于 `build/runtime/host/default/release/`。
构建完成后运行 `ctest --test-dir build/intermediate/cmake/host/default/release -L cpu --output-on-failure`。
Python 套件默认使用上述运行目录中的 `specferry_supervise`，用 `SPECFERRY_TEST_SUPERVISOR` 可另选。
也可在[项目环境](../README.md#np101)中按 Python 套件默认路径独立构建。

```sh
cmake -G Ninja -S . -B build/intermediate/cmake/host/default/release -DSPECFERRY_TARGET=host -DCMAKE_BUILD_TYPE=Release
cmake --build build/intermediate/cmake/host/default/release
python -m unittest discover -s tests -t .
ctest --test-dir build/intermediate/cmake/host/default/release -L cpu --output-on-failure
python tools/format/python.py --check
python tools/format/cpp.py --check
```

Python 测试覆盖包、来源及端口完整性，生成策略与 token 数、数值验收、内存预算及恢复规则。
监督测试用已构建的 `build/runtime/host/default/release/specferry_supervise` 运行模拟子进程，
检查采样/发布阻塞、独立时限、无效/重复就绪、exec 失败、暂停的子进程、后代进程及控制方通道关闭。
[CTest 定义](CMakeLists.txt)覆盖主机上的生成和请求解析、两端修正约定、SDK 计时及内存预算。
启用 `BUILD_TESTING` 后 EP、SoC 另有依赖 SDK 的数据和请求检查。
交叉编译的测试不注册为主机执行。CPU 测试均不打开 NP101。

### 离线复核 NP101 Qwen 快照

对已封存的完整生成记录，用[配对函数](../tools/validate/qwen3_5/batch_pairs.py)
从 `request.json` 和 `reference.json` 读取重复次数、容量、类型和形状，检查每份文件的字节数。
它逐头截取已消费位置的键值缓存（KV），在临时目录写入可见部分和配对清单，退出 `with` 后清理。
下例中的 `fixture` 是参考目录，`device` 是含 `measured.0.*.bin` 的目录，两者都是 `Path`。

```python
import subprocess

from tools.validate.qwen3_5.batch_pairs import snapshot_batch

with snapshot_batch(fixture, device) as manifest:
    subprocess.run(
        ["specferry", "analyze", "output", "--batch", manifest, "--json"],
        check=True,
        timeout=60,
    )
```

超差时 CLI 输出报告并返回非零状态。该命令仅复核独立张量。
token、停止原因、消费位置、重置、被遮挡的旧槽、未写槽和资源释放仍由原平台验收程序检查。

## 显式设备检查

NP101 设备检查须显式启用，CTest 不运行这些程序。按下方配置构建时，
检查程序与监护程序同在 `build/runtime/np101-ep/default/release/`，只构建一个检查目标也会构建监护程序。
独立构建树仍使用同一树下的 `tests/` 和 `bin/`。Python 的[默认程序路径](../tools/deploy/programs.py)
只指向正式构建。仅支持显式指定程序的入口可直接使用独立构建。

```sh
cmake -G Ninja -S . -B build/intermediate/cmake/np101-ep/default/release \
  -DSPECFERRY_TARGET=ep -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON -DSPECFERRY_BUILD_DEVICE_TESTS=ON
cmake --build build/intermediate/cmake/np101-ep/default/release
```

现有 SoC 交叉构建还须 `-DBUILD_TESTING=ON` 才构建设备检查。
每次运行前遵守[恢复指南](../docs/np101-recovery.md)。CLI 暂无 NP101 真机适配器，
使用下列相应受监督 Python 入口。直接运行原生检查没有看门狗。历史诊断须专项授权。

| 命令 | 维护范围 |
|---|---|
| `tools/deploy/execute/np101/ep/opt.py` | OPT 完整推理、组件基线或图后端、请求、数值及释放验收 |
| `tools/deploy/execute/np101/ep/qwen.py` | 完整 Qwen 请求准备、CPU 参考和本地 EP 推理 |
| `tools/deploy/execute/np101/soc/cli.py` | 离线准备、部署、限时远程执行及取证 |
| `tools/validate/np101/compiled.py --plan PLAN --case CASE` | 核验编译模型及对应来源 |
| `tools/validate/np101/model.py` | OPT 解码器、选择及 IO 约定 |
| `tools/validate/np101/operators.py` | 查表、投影、采样、KV 追加及 FP16 保真 |
| `tools/benchmark/opt_conversation.py` | 既有 OPT 多轮复用与重置对比，分进程 |

EP 命令从预检到运行中内核监视、数值/释放检查和延迟观察全程持设备锁。
有相应权限才用 `--sudo-read-only`。已停用的 `--lifecycle-check` 在设备使用前即被拒绝。

用 `--help` 查支持的输入，支持时可用 `--prepare-only`。诊断不代表支持该模型配置。
原生检查须用固定样例和约定的恢复对照。内存对照为每个 const/nonconst 段分配
1/4/16 MiB 并检查内容保留，不运行图，不能证明整池完整。
编译图对照用小型 NBG 和已有 1–3 输入参考，不能衡量整模性能。

## 模型验收

- 核对二进制、SDK、模型来源、包端口、请求、精度及内存布局。
- 输入和约定未变时复用 CPU 参考。查实际 token、隐藏及递归状态、有效 KV、掩码槽和释放。
  逻辑重置后，写过的掩码槽对比上次快照，未写过的对比零。
- 分块 Prefill 须测不满块和重置，仅测整除提示无法验收尾块。FFN 填充行不得推进 DeltaNet 或 KV。
- 保留原容差，严格单层差异另记。禁悄悄丢弃失败数组或用参考文本替代实际输出。
- 分报生成输出数 / 生成墙钟时间及首 token 后 Decode。Setup/Verify、初始化、参考求值及诊断快照不计推理性能。
- 新计时工具用同负载按关、开、关检查。公开 `--sdk-summary` 在内存汇总，
  `--sdk-timing` 逐次记录调用，不宜用于常规吞吐结论。
- 超时、状态未定、释放失败或新增内核故障不得判数值通过。信号恢复或文本正确不能清除恢复标记。

## 导出器

Python 导出器在主机运行。离线 NBG 编译须使用厂商提供的编译器根文件系统，无需连接设备。
运行包只含 NBG 与来源、SDK、端口、预算清单，编译用 ONNX、生成的 C 文件及日志留在包外。

| 脚本 | 输出 |
|---|---|
| `tools/deploy/export/opt/cli.py` | OPT 打包权重和原生索引 |
| `tools/deploy/export/qwen3_5/cli.py` | Qwen 文本权重缓存、原生索引及容量估算 |
| `tools/deploy/export/opt/ffn.py` | 融合的 M1 FFN/最终归一化图，可选头及投影 |
| `tools/deploy/export/opt/projections.py` | 显式指定公开端口排列的 QKV、输出及头图 |
| `tools/deploy/export/opt/model.py` | 解码器/整模 NBG、固定容量及 KV 精度和更新约定 |
| `tools/deploy/export/qwen3_5/blocks.py` | DeltaNet 或 FFN 块与绑定来源的组合包 |

Qwen 用 `blocks.py` 配
`--part mixer --outer-product multiply --fuse-input-norm --joint-state-reads --all-layers`
导出带归一化、联合读取 FP32 状态的 DeltaNet。保留 M1 包，另加 `--batch-tokens 8`
生成独立的 18 层完整 M8 Prefill 包。24 个 FFN 用 `--part feed-forward --all-layers`，
统一选 `--batch-tokens` 为 1、8 或 16。用 `--mixers-package` 及 `--package-output`
与匹配的 M1 混合器合并。M4 仅支持独立导出。
见[支持组合](../docs/getting-started.md#用-json-保存准备参数)。

OPT 编译 Prefill 包复用 M1 KV 输入及临时输出，每层须先提交再复用。
`select`/`narrow-select` 和 FP16 KV 的端口约定不同，禁止互换包或仅因导出器接受参数就判定支持。
已验组合见状态文档。

## 已停用诊断

基于私有偏移的 EP Verify 拦截和独立 `shared-residual` 布局已停用。
采用该布局的固定包须配原运行器及二进制。完整 M8 仍在内部共享残差缓冲，仅发布必要输出。
见 [NP101 结论](../docs/np101-status.md#retired-paths-and-interface-limits)。

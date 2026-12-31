# 用 specferry 编译、测试和分析

[提交与队列管理](cli/workflows.md) · [请求合组](#调度有限的-rk1828-请求组) · [监护约定](#板端监护接口) · [命令参考](cli/reference.md)。用 `manage queues` 查执行方、`manage jobs --in-queue NAME` 查任务。登记外部队列仅供观察。

## 构建与试用

在Linux主机使用系统级的CMake（至少3.21）、Ninja、Rust及Cargo（建议1.91以上）、Clang和Bash。
CLI使用CMake预设，Rust依赖、编译并行度及链接由Cargo处理。首次构建可能需要下载锁文件中列出的依赖。

```sh
cmake --preset cli
cmake --build --preset cli
./build/specferry help commands
```

平时直接执行第二条。`cmake --build --preset cli-debug`单独构建调试程序。
`cmake --build --preset test-cli`测试CLI与构建工具，
`FILTER=workspace_filters_and_format_preview_are_read_only cmake --build --preset test-cli`按名称筛选，零匹配报错。
只有Release构建成功后才[发布入口](workspace.md#构建目录)，测试和调试均不替换正式程序。

配置时按 PATH 顺序查找同目录的 Cargo 和 rustc，缺少合适版本时按版本从高到低查找 `/usr/lib/rust-*/bin`。两者都须满足 `cli/Cargo.toml` 的最低要求。优先选用较新版本的系统 Clang。保留ccache包装，无需每条命令设置CC或CXX。
未设置`CARGO_HOME`时可复用已有的`.cache/specferry/cargo/registry`依赖缓存。
外层构建随后读取`.specferry/local.toml`中的`[host]`，以显式设置优先。
更换编译器或PATH后重新运行`cmake --preset cli`。在已取得依赖的环境下可设置`CARGO_NET_OFFLINE=true`。

### RK 交叉编译

在 RK 工作区的 `.specferry/local.toml` 原有 `[rk1828]` 下设置 `compile_host = "fpga03"`。
未设置时沿用本机编译。显式指定的主机优先，连接失败直接报错。NP101、`cmake --build --preset test-cli`、
`manage workspace --test` 及模型导出任务不受此选项影响。

| 用途 | 默认入口 | 临时本机对照 |
|---|---|---|
| CLI | `cmake --build --preset cli` | `COMPILE_HOST=local cmake --build --preset cli` |
| RK1828 执行器 | `specferry compile program --name runtime --target rk1828` | 同命令追加 `--compile-host local` |

CMake和Ninja在本机运行。编译机以`nproc`为Cargo设置并行上限。
SSH 只同步构建输入，排除权重、报告、机器配置及 Git 历史。每个工作区在 fpga03 的
`/tmp` 单独缓存源码镜像和Cargo中间文件。服务器重启后首次编译会重建缓存。
返回板端先检查 ARM64 文件、构建配置与预期文件，再逐文件替换。使用中的程序须先固定版本。

每次交叉编译在本机 `.cache/reports/cross-<类型>-<模式>-<编号>/` 保存输入源码压缩包、构建类型和日志。
成功接收的 CLI 构建另存压缩的 Cargo 消息。失败时按日志中的 `Cross build staging` 和
`Remote stage` 查看两端暂存目录。Cargo 编译失败且传输正常时，本机暂存目录也有
`messages.jsonl`。传输中断时先查远端 `result/`，重启前保存所需资料。
只有本地校验和发布均成功后才自动清理两端暂存目录。

**环境维护**　fpga03 优先使用系统 Rust、Cargo、Clang、LLD、LLVM ar、bindgen 和 ccache。
Rust 需匹配 x86_64 编译器和 AArch64 标准库。远端环境位于 `~/.local/share/specferry/rk1828/`。
仅在缺少 Cargo 或目标标准库时回到 `active/`，系统缺 bindgen 时可用
`tools/bin/bindgen`。主机另需 CMake、Ninja 和 rsync，SDK、sysroot 和依赖缓存按用户隔离。
ccache 仅缓存通过其入口编译的 C/C++ 文件。用 `ccache -s` 查看命中，
设置 `CCACHE_DISABLE=1` 可临时禁用。Rust 复用 Cargo 构建目录。
在 RK 确认 SDK 路径和 Cargo 依赖缓存有效后，首次部署或系统、SDK、依赖升级时，
等相关构建结束再运行下列命令同步板端头文件、链接库、RKNN3 SDK 与公开依赖缓存。

```sh
specferry manage env --target rk1828 --exec -- bash tools/build/rk1828/sysroot.sh
```

构建期间离线使用已锁定依赖。SDK 链接检查不代表已在设备执行推理。

### 终端、编辑器与 Codex

仅在可信仓库把构建目录和仓库根加入 PATH，不改用户启动文件或全局设置。

- **Linux VS Code** 的 **build CLI**、**build debug CLI** 和 **test CLI** 任务均直接调用 Make。工作区终端与任务共用 PATH。
- **Bash/Zsh** 在普通外部终端每个 Shell 执行一次 `source <(build/specferry manage env --shell)`。
- **Codex** 按 [AGENTS.md](../AGENTS.md) 仅在获准的开发任务需要且 CLI 缺失或指错仓库时配置，不加会话检查或标记文件。

#### Codex 按需配置

1. 根目录缺 `build/specferry` 时按上文构建，可用则跳过。
2. 读仓库忽略的 `.codex/config.toml`，无权限不能推断不存在。不跟随指向仓库外的链接，不覆盖无关设置。
3. 仅缺失或过期时设置 `[shell_environment_policy.set]` 的 `PATH`。TOML 字符串用绝对路径，先写本仓库 `build` 和根目录，再按序保留其他绝对目录，去重并去掉临时 `codex-path` 与 `codex-arg0*`。此处不展开 `$PATH` 或工作区变量。无法安全合并就保留自定义项。
4. 在新 Codex 会话分别执行 `command -v specferry` 和 `specferry --version`。首条须指向本仓库的 `build/specferry`。构建成功、VS Code 终端或独立 app-server 检查不能验证当前对话。旧环境可用新 app-server 会话重开可信项目。不反复导出或靠常开交互 Shell 维持 PATH。迁移仓库后刷新过期路径。

#### 试用 CLI

```sh
specferry help commands --compact
specferry help profiles
specferry manage env --show --compact
specferry manage artifacts --deployed
specferry manage workspace --format cli/build --check
specferry manage workspace --test
specferry manage queues --compact
specferry manage jobs --all-queues --failed --summary --compact
specferry analyze coverage --features --compact
```

[CLI](../cli/) 管理工作，[执行器](../framework/cli/)运行推理。用 `specferry manage workspace` 查[输出目录](workspace.md)。

## 发现命令

直接执行 `specferry` 看离线指南，`specferry help examples` 查示例，`specferry help bench model` 查指定参数。命令或参数说明变化时同步更新[中文说明](../cli/discovery/manual/zh.rs)，重建后刷新 Markdown 和 man 手册。终端交互帮助沿用英文。用 `man -l .cache/build/man/specferry.1` 预览手册。

```sh
specferry help --format markdown > docs/cli/reference.md
mkdir -p .cache/build/man
specferry help --format man > .cache/build/man/specferry.1
```

## 离线工作流

用[分析命令](cli/workflows.md#读取既有测量)读编译报告、比较张量和实测。工作量估计及本地打包示例：

```sh
specferry analyze measurements --location measured.0.json --json
specferry analyze budget --location observations.json --deployment exact-key --cap 64
```

- `analyze measurements` 接收实测 JSON 或含 `measured.*.json` 的目录。`decode_tokens_per_second`按首词后生成数量与首词后的总历时计算，`interval_tokens_per_second`仅用程序记录的逐词间隔之和。只生成一个词元时两者均为空。
- `analyze budget` 接收经核对、未开跟踪的观察数组，字段为 `deployment`、`source`、`generated`、`first_seconds`、`total_seconds`。同一部署用（上限−1）/（1.25 × 最快短答 Decode 速率）估算。默认 60 s 筛选不授权执行。[已释放队列](rk1828/performance/context-scaling.md)用 `analyze ledger`。
- `manage artifacts pack-session` 打包 C2048 M128 的 Gemma4-E4B 或两段有序 Qwen3.5-9B。匹配的 `.weight` 与 `.safetensors` 紧邻模型，程序分割权重并提取分块旋转表。对已支持的原厂包，改用`--vendor`和`--tables`指定系列及来源目录。
- `manage artifacts pack-gemma` 接收有序 `*_segN.rknn` 及权重、旋转文件。Gemma4-12B 默认容量 1024，用两段 W4 或加 `--middle SEG1 --precision PRECISION` 用三段。确定性排名的 Gemma4-14B-A4B W6 用 `--middle SEG1 SEG2 --capacity 2048`。
- `manage artifacts`检查文件清单、路径和大小，监护另查SDK、部署记录、程序、内存及设备状态。检查不能证明文件内容逐字节一致。

## Linux 进程监护

主机和NP101均使用独立的Rust监护程序。就绪管道只切换一次计时，另有停止通道、进程组清理及子进程记录。平台负责提供通道并检查资源释放。RK1828 的 `bench requests --supervisor` 必须是完整板端策略适配器，不能传底层进程监护。

## 路径与输出

- `--location` 选仓库、受支持的运行或文件，默认向上查仓库。性能和覆盖默认读经核对的 RK1828 台账，NP101 显式选记录。
- `--compact` 输出短 TSV（通常 10 行），`--verbose` 展开字段，`--limit N` 在筛选汇总后限制展示行数，嵌套值仍可能很长。`analyze performance` 和 `analyze coverage` 支持 `--format markdown`。
- [队列、任务、产物列表](cli/workflows.md#提交查询与控制)和分析可以用 `--fields` 固定列名及顺序。
  紧凑表保留空尾列，普通表和 Markdown 都标明省略数。无记录、字段未知和数值 0 含义不同。
- 脚本先查退出码。`--json` 报告含 `summary`、`rows`、`total`、`omitted`、`incomplete` 和 `messages`。退出 0 也可能有历史故障或无匹配，1 可能只有部分报告或标准错误，参数非法可在输出前返回 2。完整比较须查 JSON 和测量来源。

### 解读状态字段

| 字段 | 含义与限制 |
|---|---|
| `owner` | 有控制权的执行方。外部任务仍由原控制器管理，后台启动不代表合组 |
| `progress` | 已结束，含失败及跳过。用 `manage jobs --in-queue NAME --json` 查单项，另查延迟释放 |
| `executed` | 台账有执行记录，含 `diagnostic`。查请求范围、状态差异及回答评分 |
| `matched` | 通过本报告所用检查。混合生成可能只比 ID，仍查后端及内部状态 |
| `setup_s` | 所在进程初始化用时，即使逐条重复也只计一次 |

## 生成结果

[RK1828 台账](rk1828/performance/generation-coverage.tsv)列出请求、中位数、范围、调度、准备和重置，保留诊断与容量排除项。NP101 用实测 JSON 或含 `measured.N.json` 的目录，可在根下、SoC 的 `board/native` 或 `native`、EP 的 `device`。可用[样例](../tests/fixtures/specferry/)试读。

```sh
specferry analyze performance --target np101-soc --location tests/fixtures/specferry/soc --json
specferry analyze performance --target np101-ep --location tests/fixtures/specferry/ep --json
```

实测旁的 `result.json` 指向底层请求，仅有计数与速率的文件只作摘要。健康记录用 `manage jobs --status`，缺元数据保留未知。已处理位置可含历史。现行速率见[测量约定][measure]，部分 NP101 旧值用间隔之和。

[measure]: rk1828/deployment/inference-roadmap.md#测量规则

## 对照

一次选一个变量，参数顺序为基线、候选。W4/W6/W8 简写均配 A16。

```sh
specferry analyze performance --view compare --model qwen3.5-0.8b \
  --backend specferry,llm-session --precision w6 --input 64
specferry analyze performance --view compare --model qwen3.5-9b --precision w4,w6 --compact
specferry analyze performance --view compare --location FILE --candidate OTHER
```

收益对照限纯 SpecFerry，纯 Session 可独立参照。混合路径即使显示 `llm-session` 也仅诊断，如 `qwen4-hybrid-w8` 先用 SpecFerry 再用 Session。忽略这类旧倍率。引用前按[测量约定][measure]查执行、放置及精度。

固定模型、输入、容量、输出上限、计时范围、实际生成数、停止原因及非研究变量。仅[审核台账][ledger]可用家族样本确定输入，外部 TSV 需 `request_id`。NP101 JSON 看 `input_tokens`、`max_new_tokens` 和 `stop_reason`。缺配对或歧义会说明原因。单次结果仅描述观察，JSON 含双方原记录。

`ttft_x` 为基线 TTFT/候选 TTFT。`decode_x`、`output_x` 为候选速率/基线速率。大于 1 表示候选更快。

[ledger]: rk1828/performance/context-scaling.md#发布覆盖范围

## 状态与日志

实时调度见[队列指南](cli/workflows.md)。检查单次历史运行无需登记。

```sh
specferry manage jobs --status --location RUN --compact
specferry manage jobs --log --location RUN --errors --limit 5
specferry manage jobs --log --location RUN --name JOB --tail 5
```

- RK1828 有限队列存 `control/jobs` 和 `evidence/tasks.tsv`。停机优先，否则看最后完整事件，末行不完整会告警。同类完成至少三次才估串行时长。以最后事件为准，进行中任务计完整时长。
- NP101 指向含健康、结果或恢复记录的目录。通过不解禁，缺标记也不能确认恢复。
- 可查文件或运行目录。一次最多 64 个文件，每个默认读末尾 64 KiB 内的 100 行。`--errors` 按关键词搜尾部，按文件合并重复消息。用 JSON 字节范围查原文，搜不到不排除故障。

## 查记录及缺项

```sh
specferry analyze context --compact
specferry analyze runs --search q6-combined --compact
specferry analyze coverage --features --compact
specferry analyze coverage --location RUN --json
```

发现和查询用相同位置。覆盖含诊断，容量排除单列，特性视图仅描述已记录路径。NP101 不预设组合总数。质量与释放另查。

## 统计源码及版本变化

```sh
specferry analyze codebase
specferry analyze codebase --platform rk1828 --group-by module,language --baseline HEAD
specferry analyze codebase --revision dev/rk1828-optimization --baseline main --module framework
```

默认读取工作区的 Git 跟踪文件和未忽略的新文件，跳过已删除文件、符号链接、顶层
`build/`、`.cache/`。用 `--location` 指定另一个工作区根目录。`--revision` 和
`--baseline` 只读本地 Git 版本，接受分支、标签和提交，不含对应分支未提交的改动。
净变化为所选版本减去基准，保留已消失的分组。物理行数包含注释、空行和末尾无换行的一行，
空文件计一份、零行。占比分母为筛选后的总行数。

`--group-by` 可组合 `language`、`platform`、`module`。识别 Rust、C、C++（含头文件）、
Python、Shell和CMake。模块取所在目录前两级，根目录记作 `.`。
平台按路径中的 `rk1828`、`np101` 分类。
`shared` 表示无平台标记，不保证代码实际跨平台通用。需要更精确的范围时用 `--module` 选目录。

## 估计测试工作量

```sh
specferry analyze impact --change framework/devices/rk1828/graph/native.rs --compact
specferry analyze grouping --location RUN --prefix sess-u4-expanded- --max-group 3 --budget 900
```

`impact` 按 RK1828 覆盖建议检查范围，未知执行变化须人工审阅。`grouping` 模拟已释放且同上限的 Gemma 两段 Session，仅扣重复加载，重置、释放和实际总时长须监护实测。

<a id="schedule-bounded-rk1828-benchmarks"></a>

## 调度有限的 RK1828 请求组

按[测试层次](rk1828/performance/benchmark-turnaround.md#选择测试层级)选任务，用 `specferry help profiles` 找精确匹配。组内独立请求共用进程与部署，每条先重置，换组重载。队列缩时不能证明 Prefill 或 Decode 提速。

**执行器适用范围。** 当前仓库内置的 RK 执行器未提供 `--inspect-config`、`--request-channel`、`--verify-conversation` 等研究功能。三段或四段 Session、`qwen4-w8-dialogue`、`qwen35-9b-w4-c2048` 及其 `-m64` 配置需另备匹配的执行器、监护程序和模型包。打包或离线预览成功只说明相应检查通过，上板前须确认实际程序支持所需参数。

| 入口 | 用途 |
|---|---|
| `bench model` | 已验证部署和负载入队，支持 `--background` |
| `bench requests` | 预览 TSV 或在受信任监护下同步执行 |
| `analyze parity` | [历史实现对照](#后端实现对照) |

TSV 标签唯一，给完整无符号 token ID 和正上限，两者长度合计不超编译容量。整次启动预算含观察和延迟释放。以下 ID 仅示格式，A/B/A 验证重置隔离。

```tsv
tag	kind	cap	seconds	ids
short	seed	6	282	1 2
a1	request	16	282	1 2
b	request	6	282	3 4 5
a2	request	16	282	1 2
```

```sh
specferry bench requests --location requests.tsv --profile qwen4-w6 --compact
specferry bench requests --location requests.tsv --profile qwen4-w6 --mode compare \
  --supervisor "$fresh_supervisor" --output "$new_run"
specferry manage jobs --status --location "$new_run"
```

- `grouped` 按序合组，默认至多连续三行、预留 900 s。仅 `bench requests` 提供 `--max-group`、`--budget`。Gemma4-12B W4 Session 换上限也拆组。
- `independent` 每行单独启动，`compare` 先独立再按标签核对合组。短测种子仅独立跑一次。
- `request` 保留重复。仅 `grouped` 中连续 `screen` 的同 ID 同上限项可复用首项，遇 request 或种子终止。预览在 `skipped` 列别名，执行写 `control/skipped.json`，不增加计时样本。
- 上限超过 8 时先放上限 2–8 的种子。[Decode 预算](rk1828/models/whole-model-coverage.md#decode-准入)仅采信本轮之前已释放且生成更短输出的完整运行。任一行不合格或缺对照会延后全组，队列耗尽仍可能含延后或无效项。

### 板端监护接口

直接用 `bench requests` 时同时省略 `--supervisor`、`--output` 即预览。执行需受信任同步监护和新目录，CLI 不经 Shell，先传 `DIR SECONDS PROFILE` 再传下表参数。

| 可合组配置 | 监护参数 |
|---|---|
| `gemma12-w4` | `PROMPTS CAP --progress FILE` |
| `qwen4-w6` | `PROMPTS MAX_CAP 1 --independent-prompts` |
| `qwen35-9b-w4` | `PROMPTS MAX_CAP 1 --greedy --pipeline-delta --requests` |
| `gemma4-14b-w6` | `PROMPTS MAX_CAP 1 --greedy --ranged-kv --requests` |
| `gemma4-e4b-w4` | `PROMPTS MAX_CAP 1 --greedy --requests` |

- Gemma4-12B Session 刷新 `provisional_request=N` 到新进度文件，失败也保留。其余四种合组时末尾加 `--request-caps CAP,...`，Qwen 布局选项置于此前。Qwen3.5-9B 与 Gemma4-14B-A4B 参数跟在稠密执行器包路径后。
- E4B 绑定两组图，检查 ID 与强制 ID，再用 `MAX_CAP 1 AUDIT_DIR --greedy --requests PROMPTS` 加可选上限。算术与强制检查放计时外，仅用宽图。
- 两种[独立 Qwen4 配置](cli/workflows.md#qwen4-独立测试配置)必须通过登记的 `bench model` 执行。绑定数量与[已测请求组][groups]数量不同。

监护绑定执行器、部署、库、放置及策略，执行[安全检查][board]、时限及延迟释放。CLI 返回时才查耗时，无法终止卡住的板测进程。直接调用需外部独占设备，登记任务由工作流调度器锁板。

`DIR` 下存 `stdout.log`、`status` 和稳定非空 `deployment`。监护成功才写 `pass`、`released`。登记任务与实现对照还需[监护记录][monitor]。停机、监护失败、输出格式错误、身份变化或合组隔离不一致均停队列。独立数值错误见[工作流规则](cli/workflows.md#编译与设备执行的条件)。保留部分日志，各组须有 `accepted.json` 和最终 `done` 事件。`evidence/summary.json` 排除种子后比较监护时长，无效或延迟组不算倍率。

仅在监护下检查配置时，Rust 的 Gemma、Qwen 及分段 Qwen Session 可用 `--inspect-config` 代替输入、上限、索引，省略 `--progress`。逐段加载并报告编译时 Attention 配置、KV 长度组及页类型。数字枚举查已安装头文件，不能据此推断内核耗时或实际 KV 使用。

[board]: rk1828/deployment/inference-roadmap.md#再次上板前
[groups]: rk1828/performance/benchmark-turnaround.md#发布基线后的首版实现
[monitor]: ../cli/platform/rk1828/release.rs

## 构建环境及离线测试

缺配置时才复制[示例](../.specferry/local.example.toml)到忽略的 `.specferry/local.toml`。相对路径从仓库起算，只有 `cargo_home`、`rust_bin` 继承 `[host]`。`manage env --paths`、`--exec`、`--shell` 可用 `--set key=path` 临时覆盖一项。

NP101 的 EP、SoC 分开指定 SDK。SoC分别用`toolchain`、`sdk_include`和`sdk_lib`指定交叉工具链、头文件和库目录。用 `specferry manage workspace --test --target np101-soc --dry-run` 预览Cargo交叉编译参数。路径检查通过后仍需在编译机验证链接，不能据此判断设备可用。

```sh
specferry manage env --target rk1828 --check
specferry manage env --target rk1828 --paths
specferry manage env --exec -- rustc --version
specferry compile program --name runtime --target np101-ep,np101-soc --dry-run
specferry compile program --name runtime --target rk1828 --dry-run
```

在可信仓库中执行 `specferry manage env --target TARGET --check`。多个目标可用逗号分隔，任一失败则返回非零。`--dry-run` 只预览。

| 本机目标 | 检查范围 |
|---|---|
| `np101-ep` | 在安装 EP 驱动的 x86_64 主机运行，内核发行号须完整匹配当前 galcore 模块对应的 `5.15.0-67-generic`。不加载驱动，不判断 SDK 可用性。正式构建仍检查链接 |
| `np101-soc` | 用Clang和目标系统库检查SDK符号及链接。没有 EP 内核限制，不检查或修改板端镜像 |
| `rk1828` | 在 ARM64 主机检查 RKNN3 初始化、释放、形状切换、范围同步和 Session 释放符号 |

本地链接检查使用目标SDK和Clang，临时目录位于 `.cache/build/`，完成后清理，不运行测试程序或打开设备。
`--compile-host fpga03 --check` 只查远端存储与传输工具。RK1828 模型导出前另在实际工作进程环境用
`check_toolchain.sh` 编译并链接 RISC-V 测试文件，本地 ARM64 检查不能替代这一步。

若出现 `undefined reference` 且含 `GLIBC_2.29` 等版本号，检查 SDK 所需的目标库与链接器实际选择的库是否匹配。不要替换系统库。通过仅说明所测符号能够链接，不保证完整模型或设备可用。`--show`、`--init`、`--refresh` 不执行链接测试。

本机与 RK1828 构建可用 `rust_bin` 固定同时含 Cargo 和 rustc 的目录。否则先查 PATH，再从新到旧查 `/usr/lib/rust-*/bin`，两者均须满足版本。配置时刷新 CMake 缓存路径。更换 Cargo 缓存后先用 `specferry manage env --exec -- cargo fetch --locked` 再离线构建。

本地 `compile program` 和 `manage workspace --test` 默认 Release，Rust 使用 `opt-level = 3`。
显式 `--debug` 只改变本次构建或测试。
模型量化、图编译配置、SDK 和监护程序选择维持原设置。
RK1828 执行器位于 `build/runtime/rk1828/rust/release/`。见[板端构建](rk1828/deployment/qwen4.md#板端构建)。
`specferry manage workspace --test` 运行主机测试，加`--target np101-soc`时只编译交叉测试程序，不在主机执行。

## 远端模型包

用 `specferry manage env --compile-host fpga03 --check` 查存储及传输工具。按[编译工作流](cli/workflows.md#编译与设备执行的条件)用授权导出器并明确峰值预算。长任务支持 `--background`。包内写完整清单，SDK 报告和临时文件放同级其他目录。未列文件和链接拒绝发布。失败查 `~/models/SpecFerry/jobs`。用 `specferry manage artifacts --fetch PACKAGE --output NEW_DIR` 从 `~/models/SpecFerry/packages` 取包。失败重试复用 `.cache/transfers/<name>`，预留缓存和最终核验副本空间。取包不授权上板。

## 调整运行中的队列

待执行的工作流任务用 [`manage jobs`](cli/workflows.md#提交查询与控制)。下列操作仅限支持按目录调整的控制器。

```sh
specferry manage jobs --status --location RUN
specferry manage queues --location RUN --next grouped-0004
```

传准确任务 ID。最近一次 `--next` 选择同阶段待执行组，其余顺序不变。不得越过种子或跨独立与合组阶段移动。


## 后端实现对照

`specferry analyze parity --location RUN` 只读历史 Gemma Session 与 Qwen4 对照。
报告排除种子请求，比较 token ID 和停止条件，区分主机 RSS 与设备释放。
保留原始停止记录 `original_stop`。已删除专用对照启动入口。

## RK1828 离线导出与参考

在导出主机（通常为 fpga03）用 `COMPILE_HOST=local cmake --build --preset cli` 构建本机可执行的 `build/specferry`。
RK 板用的 aarch64 程序不能替代 x86 导出工具。按[板端构建说明](rk1828/deployment/qwen4.md#板端构建)
准备稠密模型参考工具。按需使用下列命令。

```sh
specferry manage artifacts pack-qwen4-inputs --source CHECKPOINT --rotary TABLES --output NEW_DIR
```

`pack-qwen4-inputs` 从验证过的分片提取嵌入，也可指定 `--reuse-assets` 只更新位置表。
稠密参考已集成到`manage artifacts rk1828`的`oracle/dense`动作。`baseline`读取保存的FP32样本，`capture`在新目录中保留本次用Transformers生成的参考，两者互斥。误差平方和按FP64累加。

### 本机导出与参考

`specferry manage artifacts rk1828 --json` 从标准输入读取单个 JSON 对象或**互相独立**的请求数组。
路径相对调用目录。Rust 管理参数、图改写、权重切片、编译参数、清单和参考校验。
Python 仅作库适配及独立数值参考。旧 Python 命令行入口已移除。
数组按顺序执行，连续同模块、同检查点、同线程设置的请求复用进程。
数组结果的 index 从 1 开始，adapter_starts 统计适配器进程启动次数，包含独立的SDK转换进程。
失败会记录错误，后续独立项继续。批次有错时退出码非零，禁止发布。相互依赖的任务应分批。

| task | request.action | 参数定义 |
|---|---|---|
| qwen | compile-graph、context、history、delta-chunk、projected-delta、embedding、head、attention、causal-attention、delta-pair、delta-prefill、shared-expert、inputs | [Qwen 及通用图](../cli/deploy/rk1828/qwen.rs) |
| layers | dense、dense-io、row-probe、gemma-rows、gemma-routed、gemma-session | [分层及分段导出](../cli/deploy/rk1828/layers.rs) |
| oracle | portfolio、qwen4、dense | [参考程序](../cli/deploy/rk1828/oracle.rs) |

字段名用下划线。attention 的 compile 是精度列表，缺省只导出。
causal-attention、delta-pair 的 compile 是布尔值，开启时编译单核 W8。
compile-graph 要显式指定 precision，非量化转换填 unquantized。
shared-expert 的 BF16 权重须在检查点内。reference 用 16 行 FP16 输入按 FP32 点积计算，
累加顺序可能与原 NumPy 参考不同。joined、expand 和 down 统一经 SDK 转为 W8A16。
gemma-session 按 index（0 至 3）导出 Gemma4-14B-A4B 分段，router_layout 可选 baseline
或 split-k。Rust 完成路由图改写与检查。本操作只生成 ONNX，未编译或运行 Session。
参考生成按样本复用权重，每条独立初始化状态。Qwen4 仍要求 greedy 为 true。

`layers/gemma-routed` 为 Gemma4-14B-A4B 导出 CPU 选专家的 W6A16 C512 计算图。
必填 `checkpoint`、`output`、`layer` 和 `rows`（16 或 128）。
`channel_softmax` 默认 `true`。非配对导出可用 `hidden` 提供 `rows × 隐藏维度` 个 FP32 值，生成 `bundle.f16` 输入文件。
原 `routed_layer.py` 的离线参考样例须另备，不能将导出成功当作精度通过。

| 选择 | 输出布局 |
|---|---|
| 不设 `partner` 和 `ffn_pair` | 同一层的 `attention/` 和 `ffn/` 两张图 |
| `rows=128`，指定 `partner` | 仅导出 M`partner` 和 M128 共用的注意力图，`output` 直接指定为 `aN` |
| `rows=128`，`ffn_pair=true` | 仅导出 M1/M128 前馈图，`output` 直接指定为 `fN` |

`partner` 可选 1、4、8、16、32、64，与 `ffn_pair=true` 互斥。
导出前馈图对时保持默认 `channel_softmax=true`。N 是层号。以下请求为第 5 层准备两张双形状图。

```sh
specferry manage artifacts rk1828 --json <<'JSON'
[
  {"task":"layers","request":{"action":"gemma-routed","checkpoint":"CHECKPOINT",
   "output":"a5","layer":5,"rows":128,"partner":1}},
  {"task":"layers","request":{"action":"gemma-routed","checkpoint":"CHECKPOINT",
   "output":"f5","layer":5,"rows":128,"ffn_pair":true}}
]
JSON
```

只做离线检查时，可分别检查已有图的输入输出和检查点形状。

```sh
specferry manage artifacts rk1828 --json <<'JSON'
[
  {"task":"qwen","request":{"action":"context","source":"decoder.onnx","capacity":512,"check":true}},
  {"task":"oracle","request":{"action":"portfolio","checkpoint":"CHECKPOINT","check_shapes":true}}
]
JSON
```

Python 适配器以隔离模式运行。默认用 python3，可通过 SPECFERRY_EXPORT_PYTHON 指定解释器。
SPECFERRY_QWEN4_SOURCE 指向指定版本 Transformers 的 src。转换前按
[工具链要求](rk1828/deployment/inference-roadmap.md#在-fpga03-离线编译)检查实际环境。
SPECFERRY_EXPORT_TOOLKIT 与 SPECFERRY_EXPORT_DEPS 仅在 SDK 子进程导入，
按工具包、配套依赖、解释器自身依赖的顺序查找，避免误用系统 Protobuf。

### fpga03 内置导出

按 [配置示例](../.specferry/local.example.toml) 填写本地 [export]。
workspace 指向编译机上已准备的同版本原生 CLI 和适配器目录，interpreter 指向 Python，
dependencies、compiler_bin 和 qwen4_source 按安装情况填写。已有队列使用的版本须保持不变。
新参数 --export-request 与 --script 互斥，保留原有三项资源预算。模型与目录名须核实，
预览不连接远端，也不检查实际权重。模型专属选项写在请求里，不再从命令行重复传入。
只接受 qwen 或 layers，输入用编译机绝对路径，output 相对新包，禁止重叠或覆盖。

下例的预算仅演示预览，实际编译须按任务重算。

```sh
specferry compile model --name qwen3.5-0.8b --target rk1828 --export-request /dev/stdin \
  --memory-mib 4096 --scratch-mib 512 --package-mib 64 --dry-run <<'JSON'
{"model":"qwen3.5-0.8b","tasks":[
  {"task":"qwen","request":{"action":"delta-chunk","width":8,"output":"chunk.onnx"}}
]}
JSON
```

### 已有底层动作

例如用下列请求计算剩余容量允许的输出上限，结果为 2 个 token。

```sh
specferry manage artifacts rk1828 --json <<'EOF'
{"task":"reference","request":{"action":"output-limit","input_count":511,"capacity":512,"requested":64}}
EOF
```

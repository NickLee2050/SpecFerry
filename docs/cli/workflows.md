# SpecFerry 工作流

[安装](../specferry.md#构建与试用) · [参数](reference.md) · [选择测试](../rk1828/performance/benchmark-turnaround.md#选择测试层级)。先用 `specferry manage queues` 确认执行方。操作前读记录，历史 `running` 事件不能证明进程仍在，资源释放以监护记录为准。

| 执行方 | 查询 | 控制 |
|---|---|---|
| 工作流调度器 | `manage jobs --in-queue NAME` | 暂停队列、编辑待执行任务 |
| 以 `--observe` 登记的外部控制器 | 同上 | 仅原控制器 |
| 独立请求或实现对照 | `manage jobs --status --location RUN` | [有限调整][edit] |

[edit]: ../specferry.md#调整运行中的队列

## 离线检查与规划

按目录或文件格式化，先预览，再按需写入或只检查。

```sh
specferry manage workspace --format cli/build tools/reference/rk1828_dense.py --dry-run
specferry manage workspace --format cli/build tools/reference/rk1828_dense.py
specferry manage workspace --format cli/build tools/reference/rk1828_dense.py --check
specferry manage workspace --check-format
FILTER=queue_paths cmake --build --preset test-cli
specferry manage workspace --test --filter supervised_steps
```

- `--format` 可混选 Rust、C++ 和 Python。相对路径从仓库根算，支持仓库内绝对路径。
  只处理 Git 跟踪或未忽略的源码，排除根目录的 build、.cache 和符号链接。重复路径只处理一次。
  指定 Rust 父模块不会连带改写其他文件。选目录时会包含其中未提交的源码。
- `--check` 只检查所选文件，`--check-format` 只检查全仓库。缺工具会报告失败并继续其余检查。
  `--json` 可查实际命令，同一步有多条指令时见 `commands`。C++ 将所选文件一次交给 clang-format，无同名程序时尝试带版本号的程序。
  Python 优先用可执行文件 `ruff`，找不到时回退到 `python3 -m ruff`。可在 `.specferry/local.toml` 的 `[format]` 下指定
  `ruff` 可执行文件路径，版本与 `environment.yml` 一致。写入时先安全修复和格式化，再检查行宽。
- CLI 自身测试用 `cmake --build --preset test-cli`，用 `FILTER` 筛选。执行器离线测试用 `manage workspace --test`，本机默认测推理库与监护程序。`--filter` 按名称筛选，零匹配报错。默认 Release，加 `--debug` 改用 Debug。工作区操作可用 `--dry-run` 预览。

```sh
specferry manage env --target rk1828,np101-ep --show
specferry manage env --compile-host fpga03 --init --dry-run
specferry manage models --name qwen4-9b-a3b
specferry manage artifacts --model qwen4-9b-a3b
specferry manage workloads --name dinner-96
specferry manage workloads --inspect-input prompts.ids --request-caps 16 \
  --context-capacity 2048 --tokens-per-pass 128 --m1-tail-only 2
specferry compile program --name runtime --target rk1828,np101-soc --dry-run
specferry compile model --name qwen4-9b-a3b --layers 0-3 --cores 1,2 \
  --shape-mode dynamic --tokens-per-pass 4,128 --target rk1828 --dry-run
specferry bench model --name qwen4-9b-a3b --workload dinner-96 --target rk1828 --dry-run
```

输入文件每行一条自备的 token ID 序列，检查时预估块数。`--dry-run` 不访问设备，列任务与排除原因。示例省略模型导出器与部署，新仓库会提示不满足条件。用 [`--json`](../specferry.md#路径与输出) 看设置和依赖。

- `--name` 选对象，唯一产物能确定时可省略。`--job-name` 命名本次任务，`--tag` 可重复分类。
- `--compile-host` 选编译机，`--target` 可重复或逗号分隔，按序去重，`native` 指本机。`--device` 按序选物理设备，`--backend` 选 SpecFerry 或 LLM Session。RK1828 执行器只使用 Rust，旧 C++ 对照记录仍可用 `analyze parity --location DIR` 查看。
- 层范围含两端。不指定层和组件时用声明范围。`--tokens-per-pass 4,128` 静态编两份，动态编一份。`--cores 1,2` 让任一方案任务数翻倍，不改编译并行度。
- 优先级从高到低为命令行、`--plan FILE`（TOML）、本机、对象、目标默认。数组整组替换。各目标设备分写 `[target-options.rk1828]` 等表，须符合产物不可变属性。

## 登记对象与配置机器

通用定义写 [config/catalog.toml](../../config/catalog.toml)，本机覆盖放 `.specferry/catalog.toml`。模型记录唯一键、系列、变体、层数、组件及检查点版本。新硬件协议还需适配器和监护程序。

`manage models --name NAME --retire` 在本地停用模型，可用 `--target TARGET` 限定目标。`manage env --target TARGET --retire` 停用整个目标。`--dry-run` 预览，同范围 `--restore` 移除 `.specferry/retired.toml` 的限制。项目排除项、文件、历史和运行中任务不变，调度器启动前复查。

`manage env` 的 `--show` 读已有记录，`--check` [按目标检查](../specferry.md#构建环境及离线测试)本地 EP 主机内核或 SoC、RK1828 的 SDK 链接，`--init` 补缺，`--refresh` 更新通过项并标记失效旧值。[手动设置](../../.specferry/local.example.toml)分开保存。NP101 恢复记录用 `manage env --target np101-soc --location RUN --show`，上板由独立监护执行。

## 提交、查询与控制

单队列用 `specferry manage queues --name NAME` 查看进度、异常、释放证据和报告入口。
没有可比的连续计时就只显示无法估时的原因。只读队列、任务、产物列表和分析支持
`--fields`，例如 `specferry manage jobs --in-queue NAME --fields job,state,attempt`。
未知尝试编号保留为空。任务退出、资源释放和结果合格分别判断。

```sh
specferry manage queues --name NAME --paths
specferry manage queues --name NAME --log --tail 5
specferry manage jobs --in-queue NAME --name JOB --log --tail 5
```

- `--paths` 按登记记录列出运行目录、已有日志和报告。表格路径相对 `base`，
  `base` 和 `report_dir` 相对仓库根目录，`--json` 给绝对路径。文件存在不代表测试通过。
- 外部观察队列的首行是整个实验，其余按计划列出。仅当同名报告目录的 `run` 文件指向
  当前实验才显示 `report_dir`。`--log` 依次查找 `evidence/` 下的 `controller.log`、
  `queue.log`、`board.log`。工作流队列按任务列出最近一次尝试，日志用 `manage jobs`。
- 两种日志查询都支持 `--tail N` 和 `--errors`。在末尾 64 KiB 内先取行，再按关键词
  筛选可疑消息。单独的 `failed=0` 和 `errors=0` 不算错误。同一行的其他错误仍显示。
  日志筛选不改变队列状态。

```sh
specferry manage queues --state running,in-progress --fields queue,state,progress,running,next
specferry manage jobs --in-queue A,B --summary
specferry manage jobs --in-queue A,B --failed --fields queue,job,state,release_confirmed,reason
specferry manage jobs --all-queues --state invalid,safety-stop --summary --compact
specferry manage jobs --all-queues --target np101-ep,np101-soc --summary
```

- `queues --state` 筛队列，`jobs --state` 筛任务。省略队列时任务查询只读工作流记录。
  `--in-queue` 可重复或用逗号分隔，`--all-queues` 包括所有登记的外部观察队列。
  同一外部目录的别名只计首次，读取失败时保留其他结果，退出码 1。多队列查询不可改任务、
  查看单次日志或远程检查。调整任务仍按唯一工作流任务名或 ID 操作。
- `queue`、`queue_type` 和 `queue_owner` 标明来源。多队列的 `--latest` 按各队列取最后一项，
  外部按计划顺序，排除 pending、blocked。`--today` 和 `--batch` 依赖工作流元数据，
  多队列查询时跳过外部记录并提示。`--target` 可指定多个执行目标。
- `--summary` 每个有匹配任务的队列一行。先筛选再统计，最后按 `--limit` 限制显示。
  `matched` 是匹配任务总数，`counts` 按原始状态计数。`--failed` 和表格的 `failed` 合计
  failed、invalid、safety-stop，仅看执行失败用 `--state failed`。筛选后的计数不代表整队进度。

以下 CPU 示例仅在空闲仓库试用。一个调度器会考虑**所有未暂停的工作流队列**，含以前的待执行项。可并行编译，同时最多一个测试。重复执行换新任务名。

```sh
specferry manage queues
specferry bench program --name cli --target native --tag startup --job-name start-cli
specferry analyze performance --job start-cli
specferry bench operator --name gemm --target native --tag control --background
specferry manage jobs --tag control
specferry analyze performance --tag control --operator gemm --format markdown
```

`--enqueue` 只保存供当前或后续调度，`--background` 通过 `systemd-run --user` 启动调度器，活动和可执行任务耗尽后退出。默认同步调度。若启动失败先查已保存队列，`--request-id` 可识别重复提交。`bench program --name cli` 仅测当前程序的启动耗时。

上板前把兼容请求放入**同一个负载**，再提交 [`bench model`](#编译与设备执行的条件)。不同任务不会自动合并或保留权重。systemd 可托管 CLI 或外部控制器，以队列归属和启动命令判断谁执行。

```sh
specferry manage queues --type bench
specferry manage queues --name bench --pause
specferry manage jobs --in-queue bench
specferry manage jobs --name JOB --move-to 1
specferry manage jobs --name JOB --move-after ANCHOR
specferry manage jobs --name JOB --cancel
specferry manage queues --name bench --resume
specferry manage queues --run --background
specferry manage jobs --failed
specferry manage jobs --name JOB --log
specferry manage jobs --name JOB --retry
specferry manage workspace --job JOB
```

- 每队一种类型。`--position` 和 `--move-to` 按待执行列表从 1 起算，含阻塞项。暂停不打断运行，恢复只恢复资格，重试追加新尝试。调度器不在时用 `--run`，`--if-version` 拒绝过期修改。
- `--depends-on` 要求前置成功，`--from-job` 还绑定上游包，`--build-tag` 选已登记产物组。前置失败跳过依赖项，独立任务可继续。
- `bench model --from-job` 首次传输核验后，在本次任务记录中保存 `staged-package.json`。
  重试时检查同一任务的上游、包名、部署位置、清单摘要和实际文件，匹配才复用。已有目录无记录或校验失败时，保留目录并在占用设备前报错。若目录缺失则重新传输，并与原记录核对。
- `progress` 统计已结束项，包含跳过和取消。`done`、`failed`、`skipped` 分列成功、失败和跳过的数量。仅有释放记录但缺报告的任务计入 `no_report`，不算成功。
- 调度器持固定锁，先原子记录事件版本再写快照，保留尝试证据。持有者不明先调查，禁止启动副本或清除故障标记。见[目录](../workspace.md)。

### 恢复已完成的编译

SSH 回执丢失时调度器先查已发布结果再考虑重连。调度器空闲时，查队列并用当前版本核对中断任务。

```sh
specferry manage queues --name COMPILES
specferry manage queues --name COMPILES --recover --if-version VERSION
specferry manage jobs --in-queue COMPILES
specferry analyze compilation --of-job JOB --remote --json
specferry manage artifacts --fetch-job JOB --output NEW_DIRECTORY
```

恢复核对远端命令和发布记录，保留失败尝试，跳过持有者不明的任务。仅重排本队列中原因依赖被跳过且现已全部满足的任务。不会解除设备停机或启动调度。其他队列另查。检查所有未暂停队列后才用 `manage queues --run --compile-slots COUNT`，覆盖仅本次有效，仍查主机内存与工具链。

`analyze compilation --balance PLAN.json` 离线分配独立单核图。每卡给出扣除余量后的 `bytes` 及逐核 `cores`，每图给唯一 `name`、字节数和可选从零计的卡核对 `pin`，包括所有同时存活的缓冲区。无位置时尝试在两级预算内交换两个未固定图。失败不能证明无解，建议放置仍需现场检查。

### 观察外部控制器

对 `.cache/rk1828` 直接子目录登记一次，仅存本地计划引用，不能续跑、合组或调度。

```sh
specferry manage queues --name qwen4-prefill --observe .cache/rk1828/RUN
specferry manage queues --name qwen4-prefill
specferry manage jobs --in-queue qwen4-prefill --failed
specferry manage jobs --in-queue qwen4-prefill --name raw-4 --log --tail 5
specferry analyze performance --in-queue qwen4-prefill --view breakdown
```

- `progress` 是 `evidence/plan` 中已结束任务数/计划标签数。任务间可有计划外对照。仅 `done` 计成功，须有测量、状态 0、通过和释放记录。确认整批结束还需释放标记。
- 退出成功且确认释放后，缺测量报告的任务显示 `released`，计入 `no_report`。已有多轮对照报告但
  文件损坏、格式未知或证据不全时显示 `report-unverified`，计入 `unverified_report`。
  两者都计入 `progress`，不计入 `done`。独立控制器确认整批结束并释放后，若仅有这两类缺项，
  队列显示 `released-unverified`。缺整批释放或结束证据则显示 `unverified`。
- 外部队列的 `failed` 包括执行失败、无效结果和安全停机。`accuracy_mismatches` 按任务统计
  明确的数值差异，重复记录只计一次。`accuracy: 任务名 输入长度 对照名` 按完整任务名匹配，
  用 `manage jobs --in-queue NAME --failed` 查看首条差异。数值差异不表示设备未释放。
  计数为零也不能替代精度验证。
- 多轮请求按 `requests.jsonl`、`answers.jsonl` 及单任务或同组的 `*-comparison.json`
  逐条核对。分组比较还要匹配实际输入、输出、上限和停止原因。以 `tag` 标记轮次的检查点复用
  实验须同时核对两份单项报告、组内对照、实际回答、复用长度、计时合计和双方释放记录。
  对照未完成时不能用原始计时文件代替。`.invalid` 或
  `not-equal` 中的差异须单查。只保存快照或自定义报告的实验仍需读原始数值对照。
  任务完成、输出相同、回答符合要求及最终状态一致各需对应证据。
- 安全停机后未启动项入 `blocked_jobs`，不计 `--latest`、`--failed` 或已结束项。失败查退出码、停机说明与延迟释放。缺 Context 销毁结果只能定位最后有记录的释放步骤。

**E4B 整模联合调度。** 对已登记的外部队列读取同名 `.metrics` 和 `.tsv`。

```bash
specferry analyze performance --in-queue QUEUE --input 411
specferry analyze performance --in-queue QUEUE --tag long \
  --fields input,arm,m_blocks,c_blocks,history_bytes,ttft_x,wall_x,decode_x,kv_saved_pct
```

同一任务、同一进程内按请求编号比较。以执行器 `audit` 中首项为 `baseline`，
按声明顺序核对其余策略，适用于双策略、多策略和尾块拆分。只读正式计时。
`m_bins`、`c_bins` 给出表头中的档位，`m_blocks`、`c_blocks` 是对应块数，
`single_rows` 单列 M1 行。若某两组这些计数相同而历史 KV 同步字节数不同，
两行都标 `same_blocks_different_kv=true`。计数无法证明顺序和缓存内容相同，
`history_bytes` 只计历史 KV，不含其余 PCIe 流量。

现有导入器只给 Gemma4-E4B W4A16 C2048 的纯 SpecFerry 整模生成计算倍率。
执行、释放、各策略校验及本请求的输出 ID 和参考必须全部通过。首词和整轮耗时比取
基线除以候选，吞吐比取候选除以基线。KV 节省百分比允许为负。`matched` 不保证
内部状态逐位一致。部分层、来源或释放不明只供诊断。原始日志与表格冲突时报错。
新实验优先按[公共报告](reports.md)记录，不按策略名新增读取器。

**局部 Prefill 回放。** 外部队列已保存的 `.metrics` 可直接按输入或任务筛选。

```bash
specferry analyze performance --in-queue QUEUE --input 81 --fields index,arm,repeat,prefill_s,numerics
specferry analyze performance --in-queue QUEUE --tag attention --fields mode,width,graph_us,switch_us
```

- 分层回放每个请求编号和调度各一行。`prefill_s` 取正式样本均值，不含快照和强制追加。
  `history_bytes`、`history_us`、`select_us`、`graph_us` 是快照轮记录的 KV 写入量、写入时间、
  选形状时间和图执行时间之和。跨卡可重叠，不能再加进正式计时。没有记录时留空。
  `--json` 保留 `samples_us` 和分层分块的 `history`、`selections`、`graphs`。
  同一输入长度可以有多个请求编号。
  `comparison_flagged` 表示整组对照被控制器标记。即使张量误差在容差内，逐位比较仍可能失败。
- 形状回放每次选形状一行。`graph_us` 为纯执行，`wall_us` 含读写，均取预热后两次均值。
  `switch_us` 每次选形状仅记一次，`bytes`、`load_us` 只记在每次加载的第一行。
  统计总内存和加载时不要先筛输入长度。JSON 保留预热计时和三次检查结果。
  两类回放均仅供诊断，不计整模 TTFT、加速比或覆盖率。
- `paired generation` 是整模生成，同一请求中各调度的 `identical` 只与第一组输出 ID 对照。
  生成输入行数无需减一，第二个 token 等待时间见 JSON 的 `second_token_wait_s`。
  未核对外部参考、运行后端和释放状态时，仅用于诊断。

**分阶段计时。** 对单个已保存的文件用
`specferry analyze performance --view breakdown --location PATH/TO/stdout.log --compact`。
单个登记队列可用 `--in-queue QUEUE` 自动选择唯一匹配项。多个候选按提示加
`--tag JOB`，显式指定错名不自动切换。只读计划内正常退出且有释放证据的任务。
默认摘要缺少测量但有已释放的日志时，提示改用 `--view breakdown` 检查可读分项，
不会把诊断时间填入正式测量。按标签筛选后自动收起全空列，可用 `--fields` 固定列序。
局部图回放保留跟踪关闭、开启、再关闭的三次时间及数值差异，仅供诊断。
诊断分项不改变队列状态，也不代表正确性已验证。
该命令不访问设备。Qwen 四段计时按微秒显示重叠及依赖约束下的最早完成时间。
逐请求计时中，`decode_mean` 已含 `first_decode`，`later_decode_mean` 只取后续步。
Qwen 开启计时的请求必须有 `repeat=` 汇总行，输出数须等于 Decode 步数加一。
新版投影和输出加 FFN 的图调用时间之和已计入 DeltaNet 图时间。旧日志缺少这些列时不补零。
Gemma MoE 的 `--resident-diagnostic` 增加 `--phase-times` 后可比较 Prefill、首次追加
和后续平均每步。CPU 选路、读出概率、写入系数及传递残差分列。各项已经计入
`step_ms`。当前诊断只收完整 M128 块，核对每层 Prefill 的调用次数等于输入行数除以 128。
图调用包括等待，不能据此推算设备内并行度。

## 编译与设备执行的条件

RK 板端 CLI 和 RK1828 执行器默认在 fpga03 [交叉编译](../specferry.md#rk-交叉编译)。
`compile program` 构建执行器，默认 Release，可加 `--debug`，如
`specferry compile program --name runtime --target native --debug --dry-run`。
新任务在提交时固定构建模式，用 `manage jobs --in-queue compile --fields job,state,build_mode` 查看。
CLI 自身的[构建与发布](../workspace.md#首次发布和旧入口迁移)由CMake和Ninja管理，不进入队列。

RK1828远端模型导出要求受信任脚本、`--script FILE --memory-mib N --scratch-mib N --package-mib N` 和本机 `[export]`。工作进程查私有 RISC-V 工具链，将请求以 JSON 写入 `SPECFERRY_REQUEST`，在新临时目录运行。脚本读 `SPECFERRY_MODELS` 下持久输入，不嵌入凭据。见[远端包约定](../specferry.md#远端模型包)。

`[scheduler].compile_slots` 为 1–64，默认 1。远端先预留内存和磁盘，CPU 检查按进程数算，选并行度须另计编译器线程。每次远端成功后，资源不足的各延后项最多重评一次，下一轮前查剩余阻塞。`manage jobs --name JOB --check-remote` 通过 SSH 显式查询，无退出记录不能定论。完整核验文件清单后才回收本次可丢弃的临时文件，失败留证。

```sh
specferry manage artifacts --deployed
specferry manage artifacts --deployed --target rk1828 --workload dinner-96 \
  --fields artifact,profile,state,reason,loads,requests
specferry manage artifacts --deployed --name ARTIFACT --with-workload WORKLOAD
```

`--deployed` 只查目录中登记了部署标识的产物，复用 `bench` 的离线预览，逐项列出执行配置和
首个缺失条件。指定负载后可查预计加载次数和请求数。普通 TSV 无部署标识时，参数兼容不能证明
分词器、对话历史与目标模型一致。`eligible` 只表示通过预览，不检查当前硬件或重新验证载荷。
未登记的磁盘文件不会自动发现。省略 `--deployed` 也列编译结果，`build only` 不能直接上板。
`bench model` 需绑定已另行验证的部署、负载与[监护程序](../specferry.md#板端监护接口)。
`.specferry/catalog.toml` 示例：

```toml
[artifacts.qwen4-9b-a3b-w6]
name = "qwen4-9b-a3b"
target = "rk1828"
profile = "qwen4-w6"
deployment = "replace-with-verified-deployment-id"
files = [".cache/deploy/example/package.tsv", ".cache/deploy/example/positions.tsv"]
[artifacts.qwen4-9b-a3b-w6.settings]
backend = "specferry"
precision = "w6a16"
context-capacity = 512
devices = ["card0", "card1", "card2", "card3"]
[workloads.dinner-96]
requests = ".cache/requests/dinner-96.tsv"
```

在 `local.toml` 的 `[supervisors]` 以同一产物键登记监护。`files` 列全必需输入。用 `--from-job` 时以上游任务名作键，`package` 设为 `.cache/deploy/` 下新目录并列入目录内文件。先传输核验再锁设备，缺输入在设备操作前失败。未登记的算子、局部模型、性能跟踪适配器不能上板。

先预览，通过[设备检查][board]后把 `--dry-run` 换成 `--background` 提交。仅在[有限请求组](../specferry.md#调度有限的-rk1828-请求组)内共用加载。

[board]: ../rk1828/deployment/inference-roadmap.md#再次上板前

```sh
specferry bench model --artifact qwen4-9b-a3b-w6 --workload dinner-96 \
  --mode grouped --in-queue bench --dry-run
```

监护确认释放和身份后，`numerical-invalid` 中的 `all-zero` 或 `tolerance-exceeded` 排除该组。父任务标为 `invalid`，依赖项跳过，独立组可继续。缺安全证据或设备故障原因未知立即停板。恢复队列不能解禁。

### 从 RK1828 普通图构建部署包

完成 SDK 转换后，`specferry manage artifacts` 可直接读取图目录。用
`specferry analyze compilation --location DIR --fields job,graph_budget_bytes`
复核图预算。按模型和包类型选择一个入口，详见[命令参考](reference.md)。

| 子命令 | 适用范围 |
|---|---|
| `pack-graphs` | 单行 Qwen3.5 或 Gemma，按具体规模核对容量、精度及基础包 |
| `pack-e4b-bank` | Gemma4-E4B 的多行图，与给定的单行图配合 |
| `pack-12b-bank` | Gemma4-12B 的多行或双形状图，可只选部分层 |
| `pack-qwen4`、`patch-qwen4` | Qwen4 全包或相对基础包的差分。差分需先在独立副本上合成完整包再校验 |

```sh
specferry manage artifacts pack-graphs --name qwen3.5-9b --converted DIR --output NEW_DIR
specferry manage artifacts --verify NEW_DIR
```

输入、输出在同一文件系统，输出父目录须存在，目标须为输入树外的新目录。
硬链接共享的文件不能原地改写。图预算只用于放置和编译检查，实测占用与上板资格另查。

### Qwen4 独立测试配置

用 `specferry bench requests --profile PROFILE --mode independent --location TABLE` 预览，按上述清单与监护，用 `bench model --artifact ID --workload NAME --in-queue QUEUE` 提交。两种配置都用 W8A16，逐项独立启动，不执行被观察目录中的脚本。

- `qwen4-hybrid-w8` 用四卡 C128。绑定名为 `llm-session`，实际 SpecFerry 计算 L0 和逐层嵌入（PLE），Session 跑 L1–39。即便贪心 ID 相同也只作混合诊断，不计两端覆盖和速度对照。普通请求表先放短测。监护在 `DIR SECONDS PROFILE` 后接收输入文件和上限。保存 `ids=[…] ttft_s=… wall_s=…` 行，参考 token 写 `expected.ids`。
- `qwen4-shared-expert-w8` 单卡 `specferry`，`layers="0"`、`component="shared-expert"`，省略容量、核数和宽度。TSV 用 `tag`、`case`、`seconds`。监护接收用例目录名。运行[共享专家](../../framework/devices/rk1828/README.md#共享专家回放)，保留 `stdout.log`、`outputs/*.f16`、`expected.f32` 的 16 行参考。

`joined-1-64-1`、`joined-1-32-1`、`joined-1-16-1` 把 128 行分给 2/4/8 个单核图。CLI 取 16 轮中位数，FP16 行与重复的 FP32 参考比较。零行、非有限值、不稳定、余弦低于 0.99、相对 L2 超过 0.1 或设备复用与主机输出不等均排除。两种配置释放检查后将数值失败保存在 `diagnostic.json`。

## 读取既有测量

NP101 Qwen 的逐头有效 KV 可用
`specferry analyze output --np101-qwen --reference FIXTURE --actual DEVICE --json` 直接核对。
参考目录需包含请求、张量声明和数据。该命令复用离线张量比较器，不能代替平台运行验收。

独立实验的公共指标和自定义数据见[实验报告](reports.md)。多轮任务经队列逐项验证后，
可用 `specferry analyze performance --in-queue NAME --tag JOB` 查各轮实际输入、输出、
TTFT 和首个 token 后的吞吐。每份真实回答只列一次，冻结对照不重复计时，结果仅供诊断。

`specferry analyze performance --view compare --in-queue A,B --vary width,schedule`
按请求标签比较两队列，允许列出的条件有变化。只改图宽时只写 `--vary width`。
权重、实际输入、历史、生成设置、放置、输出和跟踪方式等仍须匹配。
图宽、容量、输出上限和实际输出数必须为正整数，复用的 token 数不得超过该轮输入长度。
仅已核实释放、质量和数值的纯 SpecFerry 请求可算收益。先配对再按两侧耗时之和
算倍率。旧记录缺少证据时列原因，不补写通过标记。

```sh
specferry analyze compilation --location RUN
specferry analyze performance --location RUN --view breakdown
specferry analyze performance --location RUN/qualify/results/flow/stdout.log --view breakdown
specferry analyze performance --of-job JOB
specferry analyze coverage --in-queue QUEUE --input 384 --features --compact
specferry analyze output --location RUN
specferry analyze output --reference ref.f16 --actual got.f16 --dtype f16 \
  --row-elements 4096 --atol 0.01 --rtol 0.05 --json
specferry analyze output --snapshots --reference BEFORE --actual AFTER \
  --atol 0.01 --rtol 0.05 --json
```

- `--of-job` 选工作流任务，分析命令的 `--in-queue` 选外部观察记录，`--tag CASE` 进一步筛选。生成覆盖按任务、输入长度和上限分组，`--features` 显示调度与宽度，质量和[请求身份](../specferry.md#对照)另查。
- 查 NP101 时用 `--location RUN` 指定记录。性能和覆盖表的 `target` 由记录来源确定。NP101 优先读 `platform.json`，否则根据 `device/`、`board/native/` 等目录识别，缺少证据时保留 `unknown`。旧数据的 `backend` 沿用 `ep`、`soc`。两文件对照分别列出 `base_target` 和 `new_target`，`--target` 必须包含双方。汇总记录不计入请求执行数。
- `analyze compilation` 读目标构建或直接子目录中 `model_report.html` 的内嵌 JSON。单任务指令峰值和每核分配反映不同开销，放置须上板核对。
- `--view breakdown` 报回放中位数（微秒），`--json` 含范围。已释放共享专家可用 `--tag CASE --recompute` 重算，外部 FP32 参考用 `--reference FILE`。回放和生成历时分列。
- 单个 Qwen 四段 Prefill 跟踪文件按请求和调度方式列出首段开始到末段结束的跨度、各段忙时
  （起始层 0、8、16、24）、至少两段同时活动的时长及无段活动的时长，单位均为微秒。三段以上
  重叠只计一次。按块宽检查位置、尾块、缺失、重复和依赖顺序。默认 M128，含成对交接
  `pipeline / rows8 / pairs / rows8-pairs` 四组对照。只跑 M64 时，须同时记录
  `skipped_m128_graphs=56` 和 `m64-rows8-adjacent`，按 64 行计算，不从标签猜测宽度。
  主机计时含等待，仅供诊断，不能推算 NPU 利用率或加速比。无跟踪的请求不计入。
  `estimated_pipeline_us` 按各块实测时长推算四段就绪即执行的总跨度。每块须等同一段的
  前一块和前一段的同一块结束。串行记录也按此规则重排。估计保留段内的等待，忽略段间
  传递和调度间隙，不能反映重排后 CPU 争用的变化。
  若日志含各段内部计时，`worker_graph_us`、`worker_io_us`、`worker_recurrence_us`
  分别是四段图调用、显式读写及递推过程（含数据转换和线程等待）的累计时间。各段可能同时工作，合计可超过
  整次执行的跨度。缺整组计时时显示未知，已开始记录但缺字段、重复或超过对应段忙时则报错。
  有递推线程明细时，`team_wall_us` 计线程组从申请到完成的时间，`team_pending_us` 计等待
  并发许可的时间，`team_cpu_us` 为各线程 CPU 用时合计。主线程等其它线程的时间与工作重叠。
  JSON 中 `worker_blocks[].stage_us` 是本块在一段的耗时。令每块递推线程组的墙钟减半或
  降为零，其他时间不变，按同一块的层序及同一段的块序重新求最早结束时间，分别得
  `estimated_half_team_us`、`estimated_without_team_us`。用 `estimated_pipeline_us` 作原始
  对照。三项均不含就绪后的空等和输出头，不能当作 TTFT 实测或硬件极限。
  转换及递推的采样值只含采样部分，不按比例放大。
- 四卡 Gemma4 MoE 的 `--moe-stages` 真实生成日志也用 `--view breakdown`。
  同一组依次为残差由主机转发、允许同核直接交接、再允许多块重叠。每行给出实际请求用时、
  路由异常行数及三种调度的输出和停止是否相同。跨度和重叠按各卡处理该次 Prefill 的主机时段计算。
  七项累计时间分别为选图、准备输入、注意力、路由（读分数、CPU 选专家、写权重）、
  残差转发、FFN 和读出整理。累计值含重叠，不能相加作为 TTFT。无生成结果的状态检查单独读取。
  `prefill_window` 表示允许在途的块数，`peak_stages` 为实际同时执行的最多段数。
  流水行的 `estimated_window3_us`、`estimated_window4_us` 固定各块各段实测时长，
  假设就绪即启动，只改变在途上限。估计仅含完整 M128 块，不含 M1 尾行、输出头或额外争用。
  报告仅用于诊断，仍须另查生成 ID 对照、状态和退出后的设备释放证据。
- 同一命令读取含 `history_trace=on` 的日志时，按请求给出 Prefill 总计、Decode 每步均值。
  若含首个追加步计时，还列出该步与其余步的均值，后者先扣除首步再除以剩余步数。
  `wall_ms`、`graph_ms`、`read_ms`、`write_ms` 均按 Attention、DeltaNet、输出头排列。
  `measured_ms` 仅合计输入准备和三个模块的墙钟时间。图执行、读写、掩码、状态递推已含在各模块内，
  不重复相加。以上均为诊断值，不能当作 TTFT 或加速比。
- 比较布局一致的小端扁平张量。`--row-elements` 设连续行长。`--check` 要求数值相等，显式容差以参考为准，`--bitwise` 要求编码完全相同。无检查只作诊断，大小非法或非有限值则失败，分母为零时余弦或相对误差未定义。
- `--snapshots` 按完整文件名及类型后缀（`.f16`、`.f32` 等）匹配扁平目录，缺文件、链接、未知类型均失败。`first_difference` 报首个位变化，`first_failed_tensor` 按所选容差，两者均按文件名顺序而非执行顺序。

### 核对局部、扩大、整模验证

```sh
specferry analyze coverage --view validation --location RUN/validation.jsonl
specferry analyze coverage --view validation --location RUN --features --compact
specferry analyze coverage --view validation --in-queue QUEUE --json
```

`--features` 按功能、模型、后端、精度和目标设备分组。三级各列为通过数/已测数，未测或跳过不计分母。
整模的 `ids` 和 `answers` 分列明确记录的输出 ID 一致数和回答正确数，分母均为已测整模条件数。
只有纯路径且原始记录、释放和输出长度等已核对才能计入分子。两项通过也不证明状态或重置正确。
各级可以来自不同请求，只有同一部署、同一请求及同一输入输出限制下三级全过才计入 `complete`。
JSON 的 `stage_counts` 区分失败、仅诊断和缺证。去掉 `--features` 查看逐例来源和缺失检查。

直接读取台账或队列时，只认已记录的检查。另可指定 JSONL 文件或含 `validation.jsonl` 的目录。每行一项已核对的检查，例为局部输出。

```json
{"stage":"local","feature":"projection","model":"gemma4-e4b","compile_backend":"specferry","execution_backend":"specferry","decoder":"w6a16","deployment":"paired-v1","capacity":2048,"request_id":"lookup-64","input":64,"cap":6,"source":"checks/l0.json","release":"verified","numerics":"passed"}
```

- 例中的优化、模型、编译和执行后端、精度、部署、请求、容量、输入长度及输出上限须一致。`deployment` 标明具体编译、放置和运行配置，`request_id` 区分实际输入及历史。存在差异的宽度、调度、历史或轮次分开统计。混用后端的分段须写入 `segments`，即便不计时也只供诊断。
- 若 `source` 是不超过 64 KiB 的 `analyze output --json` 张量报告，读取元素总数、超差数和检查结果。发现超差时，以原报告为准。设备查询和未解析记录只计入 `unclassified`。
- `source` 指向同目录或子目录的非空原始记录。局部要求已核对释放和数值。扩大（`expanded`）还需 `state_match=true`，确认上下游和连续状态。整模（`full`）另需 `quality=passed`、`reset_match=true`、实际输出数 `output` 和停止原因 `stop`（`eos` 或达到上限的 `max_new_tokens`）。仅计划可填 `status=planned`。
- 表中 `not-tested/missing/failed/diagnostic/passed` 依次表示未测、缺证、失败、仅供诊断、通过。每条记录独立核对，整模通过不补前两级。相同配置的重复通过不能抹去失败、诊断或缺证。`checks` 列出待核项，`next` 给出下一步，JSON 的 `evidence` 保留各条来源及结果。命令只读，索引由记录者负责，不能代替核对原始数值、监护或上板许可。

# 实验报告

常用动作交给 CLI，完整数据保留为 JSON 和附件。已有执行器继续使用原生报告。调度器的 `report.json` 还用于恢复，禁止用实验数据替换。一次性排错可只留原始材料。

## NP101 离线准备与计时

先在**主机**运行 `cmake --build --preset cli`。原有 OPT 和 Qwen 操作入口调用当前仓库的 Release 程序。
这些命令不查询设备，也不授权上板。

```sh
specferry manage artifacts check-preparation --config prepare.json
specferry manage artifacts pack-weights --source MODEL --staging EMPTY --json --limit 4096 < inventory.jsonl
specferry manage artifacts verify-weights --directory PACKAGE
specferry analyze performance --view sdk --location timing.json --json
```

- 准备检查拒绝重复键、未知字段、错误类型和冲突的 Qwen 选项。可改由标准输入提供 JSON。
  原适配器负责按配置文件位置解释相对路径、应用覆盖项、再查最终组合及实际部署条件。
- 打包输入首行是已验证张量数组，每项含 `text_name/source_name/file/dtype/target_dtype/shape`。
  safetensors 另有相对数据起点的 `data_offsets`。用 `--stream` 替代 `--source` 时在换行后
  紧接全部张量原始字节。按清单顺序分块写 `weights.bin`、`weights.index`，不覆盖。
  只接受 BF16→F16、F16→F16、F32→F32。失败的暂存目录不可发布。
  导出器仍核对模型来源、形状和预算，写 `deployment-manifest.json`。验证时一次顺序读权重，
  同时核对整文件和各张量摘要、范围、行块、别名及索引。自动化调用检查输出未被截断。
- 计时输入为单个 JSON 对象，也可用标准输入。`generations` 数组按实际 token 间隔汇总；
  `sdk` 对象含 `rows` 表格记录及 `requests` 请求数组，按请求区分图、传输和嵌套调用；
  `samples` 数组汇总多次测量。三者选一。原始记录和口径见[计量定义](../np101-status.md#measurement-definitions)。

## 批量核对已封存的张量

`specferry analyze output --batch pairs.jsonl --threads 4 --check --json` 按清单顺序返回结果。每行一个对象，路径相对清单，`id` 非空且唯一。示例只展示格式。

```jsonl
{"id":"hidden","reference":"ref.bin","actual":"out.bin","dtype":"f32","elements":4096,"atol":0.01,"rtol":0.05}
{"id":"state","reference":"before","actual":"after","snapshots":true,"bitwise":true}
```

- 单张量可加 `row_elements`。目录按同名张量配对，缺项、长度错误或非有限值均失败。逐位比较和容差互斥。显式容差、逐位或 `--check` 任一生效时，超差会使进程返回非零。保留其余独立项。脚本须核对返回状态、总数和 `omitted`，按需调大 `--limit`。
- 默认单线程。多线程按张量分工，复用线程、缓冲区及重复参考，受可用核、内存和文件描述符限制。输入在进程退出前须保持不变。用 `--kernel` 选实现，不支持的指令集会报错。此检查不包含生成顺序、历史状态转换和设备释放，NP101 见[离线验证](../../tests/README.md)。

## 测试各阶段用时

用 `specferry analyze performance --view timeline --in-queue NAME` 查看控制器时间线。
也可用 `--location DIR` 代替队列，用 `--tag JOB` 单选任务。读取运行目录的
`evidence/timeline.jsonl`，无 `evidence/` 时读目录内同名文件。每行示例为

```json
{"clock":"boot-1","job":"qa","phase":"load","load":"qa-1","start_us":500,"end_us":1520}
```

起止均为同一主机、同一次启动的单调时钟微秒，跨主机只记录本机等待的时间。
`load` 可选，同一次加载的所有请求用同一标识。按阶段累计 `work_s`，其中
`alone_s` 为没有其他操作重叠的部分。整段跨度 `span_s` 等于覆盖时间 `covered_s`
加无记录的空档 `unaccounted_s`。两项以上同时执行的区间只计一次 `overlap_s`。
时长不代表验收。缺原始区间的旧日志不能据此推算重叠或空闲。

## 多轮问答的策略对照

`specferry manage jobs --in-queue NAME` 只读核对外部控制器留下的记录。
两次加载分别执行两种策略时，核对各组实际命令、请求和生成结果。同一次加载按
A、B、A 顺序执行时，还要核对每组从空历史开始、各轮实际复用的历史长度、
重置日志与策略顺序。三组输入、生成的 token 和停止原因必须逐项一致。
本命令不启动模型，也不主动切换策略。

控制器若提前写出 `evidence/KEY-comparison.json` 且 `final=false`，须在完成及
释放后独立核对并另存 `evidence/KEY-final-comparison.json`。两份报告只能有
`final` 一项不同。临时报告单独存在时仍显示未核实，不能用计时文件代替它。

## 一次测量怎么写

默认目录须已存在。下例只演示写法，数值为示例。去掉 `--dry-run` 才写入。

```sh
specferry manage reports --name copy --target native --scope transfer \
  --metric wall_s=0.002 --metric bytes=4096 --execution completed \
  --release not-applicable --output .cache/reports/example-01 --dry-run
specferry analyze performance --location .cache/reports/example-01/copy.experiment.json
```

- 完整记录用 `specferry manage reports --from sample.json --output DIR`。标准输入用 `--from -`。不与简写参数混用。表格供人读，`--json` 返回查询结果，不能当原始输入文件。
- Rust 用 `specferry::experiments::record::Experiment` 的 `parse`、`publish`、`load`。Python 用 `tools.benchmark.experiment_report.write_experiment(directory, name=..., target=..., scope=..., metrics=..., **fields)`，默认调用 PATH 内的 specferry，也可传 `cli=`。在计时结束后写一次，逐次事件放附件。
- 本机 GEMM 和 CLI 启动测试成功后自动在尝试目录写一份。外部 RK1828 控制器可在 `evidence/` 写与任务同名的报告，随后用 `manage jobs --in-queue NAME` 和 `analyze performance --in-queue NAME` 读取。NP101 可直接读写独立文件，未替换其板端控制器。

## 版本 1

```json
{
  "schema_version": 1,
  "name": "example",
  "target": "rk1828",
  "scope": "prefill",
  "execution": "completed",
  "numerics": "unknown",
  "release": "unknown",
  "metrics": {"prefill_s": 0.28},
  "extensions": {"pipeline": {"wait_us": 130, "blocks": 3}},
  "attachments": []
}
```

前八项必填。一个文件对应一个任务的单次测量或明确说明范围的汇总。多轮明细、分布和原始张量放附件。文件名为 `NAME.experiment.json`，上限 1 MiB，原子发布，不覆盖。附件必须是报告目录内已有的相对文件，禁止越界。必要时用新的运行目录保留重试。

| 内容 | 约定 |
|---|---|
| 身份 | `name`、`target`、`scope`。范围需说清楚，例如单算子、整次生成或局部回放 |
| 可选条件 | `model`、`precision`、`workload`、`capacity`、`cap`、`input`、`output`。依次记录模型、精度、负载、编译容量、输出上限、实际输入和输出 token 数 |
| 路径 | 分别记录 `compile_backend`、`execution_backend`。任一步混用填 mixed。未知保留 unknown，不从模型名推断 |
| 执行 | `completed`、`failed`、`stopped`、`skipped`、`unknown` |
| 数值 | `passed`、`mismatch`、`not-applicable`、`unknown` |
| 释放 | `verified`、`failed`、`not-applicable`、`unknown`。查询中 `reported_release` 表示报告声明，独立释放凭据由监护程序提供 |
| 公共指标 | `wall_s`、`ttft_s`、`prefill_s`、`setup_s`、`post_first_tok_s`、`graph_us`、`relay_us`、`wall_us`、`bytes`、`peak_bytes`、`max_abs`、`rel_l2`、`cosine`。单位随字段，首个 token 后吞吐为 tok/s。未测不填，故障可留空对象 |
| 自定义 | `extensions` 按用途分组并标单位，`attachments` 列文件。可用 `--fields job,extensions,attachments --json` 查看。扩展不能改写公共状态 |

## 如何判断结果

文件校验检查格式、指标、附件和基本一致性，不证明回答正确。独立报告仅供诊断，不参与收益比较或合格覆盖。RK1828 外部队列还要核对原计划、退出码、通过和释放记录，保留数值异常、故障和多轮对照。成功计数只说明该任务完成，不能替代研究所需的独立正确性与后端验证。

新增研究字段先放扩展。每次 PR 前检查是否跨任务复用、能否准确说明单位和测量范围、有无可靠验证方式。常用的稳定信息可加入 CLI 查询或参数。改变公共字段含义时升级版本并保留旧读法。大文件、临时猜想和厂商原始输出不必逐项进入 CLI。

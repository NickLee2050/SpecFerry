# 对话输入和公开样本

`specferry manage workloads` 在本机准备输入、检查逐轮记录、统计公开样本。
不加载权重，不访问设备。准备好输入后，按[执行计划](#在同一部署上运行多轮对话)提交受监护任务。

## 先看一段对话

下例中 `$QWEN35` 是本机 [Qwen3.5-9B 检查点][template]目录，
`$PRIVATE` 是已建好的私有实验目录。首条命令仅预览，第二条把首轮输入写成一行空格分隔的 ID。
拿到本轮真实回答后，第三条才可导出下轮输入。文件按 `0600` 新建，拒绝覆盖。

```sh
specferry manage workloads --dialogue config/workloads/rewrite.toml --tokenizer "$QWEN35"
specferry manage workloads --dialogue config/workloads/rewrite.toml --tokenizer "$QWEN35" \
  --export-input "$PRIVATE/first.ids"
specferry manage workloads --dialogue config/workloads/rewrite.toml --tokenizer "$QWEN35" \
  --answers "$PRIVATE/answers.jsonl" --export-input "$PRIVATE/second.ids" --json
```

命令校验固定版本的 `tokenizer.json` 和 `chat_template.jinja`。使用项目 Python 3.12
环境中的 `tokenizers` 和 `Jinja2`。本机若另有受信任的依赖目录，可在
`.specferry/local.toml` 的 `[benchmark]` 内用 `tokenizer-lib` 指向仓库内的相对目录。
显式传给当前进程的 `SPECFERRY_TOKENIZER_LIB` 优先。分词子进程隔离运行，不改调用方的搜索路径。
默认不显示消息、检查文字、输入和输出 ID。只在自己编写的对话上显式请求查看正文。

[template]: https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/chat_template.jinja

### 主样本和留样

每段对话一份 TOML，`task` 表示用途，`split` 区分主样和留样，`source` 区分自编
（`authored`）、改编（`adapted`）和公开原文（`public`）。每轮只给用户消息 `user`、
生成上限 `cap` 和人工判据 `check`。判据不送进模型。首轮可作为同条件单轮样本。

下表均为自编中文对话，用不同事实编写留样。公开对话的关键词命中不足以证明它符合逐轮任务。
每个长度单元依次列主样和留样。首轮列按模板实算，末轮列按各轮都用满上限估算。

| 主样与留样 | 逐轮任务 | 各轮输出上限 | 首轮输入 | 末轮输入加输出估算 |
|---|---|---|---|---|
| [改写](../../config/workloads/rewrite.toml) · [留样](../../config/workloads/rewrite-heldout.toml) | 正式通知，缩短并改变语气 | 64、48 | 45 / 47 | 176 / 185 |
| [会议](../../config/workloads/meeting.toml) · [留样](../../config/workloads/meeting-heldout.toml) | 整理决定，更新期限和任务，只列变化 | 112、112、64 | 295 / 280 | 665 / 639 |
| [资料问答](../../config/workloads/qa.toml) · [留样](../../config/workloads/qa-heldout.toml) | 找事实，给依据，引入修订，追问旧版 | 32、48、48、48 | 451 / 399 | 755 / 694 |
| [长文](../../config/workloads/writing.toml) · [留样](../../config/workloads/writing-heldout.toml) | 分节起草，只改一节，合并终稿 | 128、80、128 | 68 / 64 | 467 / 468 |

默认按 C2048、M128、尾部单行阈值 0 规划，可用 `--context-capacity`、
`--tokens-per-pass`、`--m1-tail-only` 调整。答复未产生时只统计固定模板与尚未使用的
各轮上限，`estimate` 不生成可执行输入。每轮收到实际 ID 都重新检查容量。
超限即停止，不裁剪历史。输出触顶时检查原任务是否完成。若缺少后续编辑所需的段落，
记录失败和依赖它的跳过项，独立对话可继续。时长、总预算和设备准入另查。

### 模板会改写历史

这里采用无思考、贪心生成。固定模板在新一轮助手提示末尾插入四个 token 的空思考段。
下一次加入用户消息后，旧助手消息会去掉该段并去除首尾空白。模板没有保留该段的选项。
因此从每轮真实输出解码正文，遇到末尾 `248046` 或 `248044` 时只移除这一枚停止符，
再按官方模板重建边界并重新分词。没有停止符时也照此渲染。无正文、夹杂控制标记或
无法完整解码的回答不能用来准备下轮。拼接 ID 的固定历史实验要单独报告。

例如用一条合成回答检查改写主样，首轮输入 45，第二轮输入 77，连续匹配 41，
至少还需处理 36 个位置。M128 下首轮不满一个块，没有可恢复的检查点，整轮重算 77 个有效位置。
这项检查只核对模板和 ID。

| 字段 | 含义 |
|---|---|
| `user_tokens`、`input` | 本轮用户正文单独分词的长度、带全部历史和模板的输入长度 |
| `prefix`、`processed_prefix` | 和上一轮输入加回答从头连续相同的 ID 数、其中已经送入模型的位置数上限。末个预测尚未消费 |
| `new`、`recompute` | 输入减已处理匹配前缀所得的最少新增位置、全部重算时的有效位置 |
| `padding`、`planned_rows` | 全部重算计划中的补齐行、含补齐的行数 |
| `reused`、`new_prefill_tokens`、`padded_rows`、`actual_rows` | 记录中的复用位置、实际处理的有效输入、实际补齐行及后二者之和。缺证据留空 |
| `cap`、`executed_cap`、`budget`、`remaining` | 脚本上限、记录里的实际执行上限、按脚本预留的位置、预留后余额 |
| `check` | `pending` 等待生成，`review` 须按脚本人工核对，`review_repetition` 提醒检查重复。命令不会代判语义 |

`--answers` 可以每行只写一轮输出 ID，包含实际生成的末尾停止符。也可每行写一个 JSON 对象，
要求 `input_ids`、`ids`、`cap`、`stop`、`width`，按上表提供历史字段，并可加
`ttft_s`、`first_decode_s`（或 `second_token_wait_s`）、`wall_s`，单位秒。
第二个 token 等待从首个 token 生成后起算。只有一个输出时不算首个 token 后的吞吐。
记录的输入 ID 必须逐个匹配重建结果，首次分歧只报告轮号和从零起算的位置。
时延和行数只反映提交的记录，正式比较还要核对执行路径、质量、监护与释放证据。

纯 SpecFerry 执行器显式保存前缀时，逐轮附上日志中的 `history_status`、
`checkpoint_rows`、`checkpoint_save_s`、`checkpoint_restore_s`。新保存点须在输入末尾前
最后一个完整块边界。模板发生改写时，仅在本轮状态为 `checkpoint`、恢复用时为正、
复用行数恰好等于上轮留下的保存点、前缀 ID 一致且新增行数吻合时接受复用。
本轮的 `checkpoint_rows` 记录**本轮结束后**的保存点，可以沿用旧点或前移。
汇总中的 `mode` 仍指行数预算的全量重算方式，`checkpoint_restores` 只统计证据一致的恢复轮数。
这些字段不能证明 KV 和递归状态逐位相同，仍要核对快照。

### 核对自己的回答

只对 `source = "authored"` 使用以下命令。它显示已答轮的提问、解码回答和判据。
公开原文和改编样本会拒绝该选项。查看时注意终端、重定向和日志的访问权限。

```sh
specferry manage workloads --dialogue config/workloads/rewrite.toml --tokenizer "$QWEN35" \
  --answers "$PRIVATE/answers.jsonl" --show-answers --json
```

默认也报告去除首尾空白后的字符数 `characters`。连续三次重复 4–32 字符的片段
会触发复核提示，不能据此判定内容错误。只有停止符、空白、非法 ID、异常控制标记、
解码替换符或异常控制字符则在 `text_error` 中列出原因，该轮标为 `failed`，
失去前提的后续轮标为 `skipped`，不再导出下一轮输入。原始证据单独保留。

## 在同一部署上运行多轮对话

TOML 请求计划面向 RK1828 四卡纯 SpecFerry 的 Qwen3.5-9B W4A16 C2048。
`qwen35-9b-w4-c2048-m64` 要求 `--mode grouped`、图宽配置 `tokens-per-pass = [64]`
和包含 M1/M64/M128 的部署。只加载 M1/M64，按 8 行准备，同核交接。日志须证实跳过 56 张
M128 图且未执行 M128。该入口已做离线预览，实机需单独登记适用的监护程序和部署。

下例沿用 `qwen35-9b-w4-c2048` 的 M128，尾部至多两行转 M1。
离线预览对话时加 `--m1-tail-only 2`。按[工作流](workflows.md#编译与设备执行的条件)
登记产物和支持 `--request-channel` 的监护程序，产物设置中写 `tokens-per-pass = [128]`。
下例用 `qwen35-rows` 代指产物键。将 `deployment` 换成该产物的准确部署标识，
`tokenizer` 指向已核验的分词器目录。`bench model` 登记的计划中，`tokenizer`、`dialogue` 和
`released` 的相对路径都从选定的仓库根目录起算，绝对路径保持不变。预览、执行与重试使用同一份
请求内容和登记的输入路径。直接使用 `bench requests` 指定单个文件时，相对路径仍从调用目录起算。

把下例保存到私有目录 `.cache/rk1828/dialogue-demo/requests.toml`。没有合格旧记录时，
先用改写首问独立生成至多 6 个 token。随后在同一次加载中重置状态，重跑完整首问，
第二轮用本次模型的真实回答重新套模板。短答不会进入正式对话。

```toml
deployment = "replace-with-verified-deployment-id"
tokenizer = "checkpoints/qwen35-9b"
budget_s = 900
preparation_s = 220
decode_s = 60

[[requests]]
tag = "short"
dialogue = "config/workloads/rewrite.toml"
conversation = "short"
turn = 1
cap = 6
prefill_seconds = 20

[[requests]]
tag = "notice"
dialogue = "config/workloads/rewrite.toml"
conversation = "rewrite"
turn = 1
history = "reset"
cap = 64
prefill_seconds = 30
snapshot = true

[[requests]]
tag = "shorten"
dialogue = "config/workloads/rewrite.toml"
conversation = "rewrite"
turn = 2
history = "retain"
cap = 48
caps = [32, 48]
prefill_seconds = 40
selection = "external"
wait_seconds = 30
on_timeout = "auto"
snapshot = true
```

在 `.specferry/catalog.toml` 的 `[workloads.rewrite-demo]` 下设置
`requests = ".cache/rk1828/dialogue-demo/requests.toml"`。下面依次检查候选上限和任务绑定。
用 `specferry manage queues` 查队列，满足[上板条件](../rk1828/deployment/inference-roadmap.md#before-any-future-board-work)后，
把第二条命令中的 `--dry-run` 换成 `--background` 提交，每次使用新的任务名。

```sh
specferry bench requests --profile qwen35-9b-w4-c2048 --mode grouped \
  --location .cache/rk1828/dialogue-demo/requests.toml --json
specferry bench model --artifact qwen35-rows --workload rewrite-demo --mode grouped \
  --in-queue bench --job-name rewrite-run --dry-run
```

### 自动选择和外部决定

- 每组 1–64 项，`tag` 唯一。每段对话另取 `conversation`，从第 1 轮重置，按同一脚本连续
  排列。后续轮只用 `retain` 或 `recompute`。某轮跳过或回答无法用于后文时，跳过依赖轮。
- `cap` 为 1–1024，不能超出脚本本轮上限。`caps` 只列不超过它的不同正整数，省略时仅试
  `cap`。默认自动选合格的最大值，逐轮重查真实输入加所选上限是否超过 2048。
- `budget_s` 为整组 300–900 秒，含准备、外部等待、请求耗时及 65 秒释放预留。
  `prefill_seconds` 每项填 1–600 秒，按实测预留重置、预置历史、Prefill 和快照等开销。
  示例秒数只供规划。剩余时间不足会缩小上限或跳过，运行中不延长监护时限。
- 有同部署合格记录时，在首个 `[[requests]]` 前加
  `released = ["旧尝试目录/supervised/results/grouped-0001/accepted.json"]`，删去短测项。
  保留原目录的部署、监护和释放文件。仅用未开启跟踪、未复用历史、Prefill 未走 M1 的
  M128 实测生成，排除回放和混合后端。组内新速度只临时用于本进程。
- 对候选 `N > 8`，从实际输出 `2 ≤ n < N` 的有效样本取最快
  `r = (n−1)/(wall−TTFT)`，要求 `(N−1)/(1.25 × r) ≤ decode_s`，最多 60 秒。
  这是乐观的 Decode 估算。预览缺少速度时会显示 `needs-shorter-generation`。

独立输入可直接写 `ids = [...]`，默认每项重置。若全组都是这类自动请求、已有足够证据
且时间充足，可在加载前选定上限。对话则逐轮决定。上例第二轮有合格候选时最多等 30 秒。
只在 `decision_state = waiting` 且未锁定时，用查询返回的 `decision_details.attempt`、
`decision` 和 `eligible` 中的一个上限代入第二条命令，在 `deadline_ms` 前提交。

```sh
specferry manage jobs --name rewrite-run --json
specferry manage jobs --name rewrite-run --attempt 1 --decision 3 --choose-cap 48
```

也可把 `--choose-cap 48` 换成 `--skip-next` 跳过该项，或用 `--finish-after-current`
结束本组并检查释放。`external` 要求等待 1–120 秒，超时默认跳过，上例显式改为自动选。
删去 `selection`、`wait_seconds` 和 `on_timeout` 即全自动。`received` 只表示收到指令，
再看是否采纳（`adopted`）、执行（`executed`）以及最终核验（`verified`）。

### 核对前后状态和证据

在本次尝试的 `supervised/evidence/decisions.jsonl` 看选择过程。在
`supervised/results/grouped-0001/` 看 `skipped.json`、`accepted.json` 和
`rewrite.answers.jsonl`。将最后一份传给[回答检查](#核对自己的回答)的 `--answers`。
续轮的 `prompts.ids` 只用首问占位，实际输入见回答记录。记录和状态文件均含私有数据。

检查复用时，用不同会话名和标签再排一份相同脚本，保持各轮实际上限一致，把续轮改成
`history = "recompute"`。逐轮核对输入、输出、停止原因和 `history_status`。
直接复用记 `retained` 且 `reused_tokens > 0`。若[模板改写历史](#模板会改写历史)，
有匹配检查点时可恢复，否则记 `template_changed` 并全量重算。出现首次分歧后，后续轮不再作等输入比较。

`snapshot = true` 在请求计时后写快照，按计划从 1 编号。上例第二轮前后分别看
`state-2/`、`state-3/`。对照重算组相同轮次的 `tokens.u32`、`blocks.tsv` 和 `state.tsv`，
再逐层逐位比较有效 KV、卷积及递归状态。生成后已提交行数应为输入加输出减一，
最后一个预测尚未消费。快照写入成功不代表两组状态相同。
整组退出并通过部署、延迟释放、健康及内核检查后，再按请求筛选 `measured` 记录，
复核状态和回答质量。跟踪、固定历史和无效回答只供诊断。

### 单独测固定历史

用一项独立请求的 `ids` 数组写入完整历史和新增 ID，省去 `dialogue`、`conversation` 和
`turn`。设 `prime` 为历史长度，必须大于零且小于总长度。每次先重置并预置历史，
再用 `history = "retain"` 测新增部分，用 `"recompute"` 作同输入对照。`prime_s` 单列。

先固定新增的 32 个 ID，只改历史长度（128、1536）。再固定同一段 128 个历史 ID，
把新增改为 128。保留历史时三项预计各用一个 M128 块，分别补齐 96、96、0 行。
核对实际图宽、单行数及补齐行，非对齐起点可能先走 M1。
拆分耗时时，同一输入依次用 `trace = false`、`true`、`false`，每次重新预置。
固定历史的 `primed-replay` 单列，不计入真实多轮吞吐或下次准入速度。

## 两种公开样本

两个入口均读取本地 JSONL，不下载数据。先固定版本和抽样范围，原文及中间文件只放私有目录。

```sh
specferry manage workloads --trace-a "$PRIVATE/traceA-complete.jsonl" --json
specferry manage workloads --wildchat "$PRIVATE/wildchat.jsonl" --tokenizer "$QWEN35" --json
```

每个会话等权。长度先取该会话各轮的中位数，再取会话间的第 25、50、75 百分位，
下标为排序后向下取整的 `(n−1) × p`。前缀及剩余输入只统计有相邻轮的会话。
同一会话任一轮输入加输出超出容量即计一次。表格给出超限数，JSON 另给比例。
多轮行的 `joint` 按同一相邻轮的前缀、剩余输入、输出联合计数，每段对话在各相邻轮间平分权重。
档号 0–3 分别对应 ≤128、129–512、513–2048 和 >2048。

仅在有匹配部署和执行路径的合格速度时才加 `--decode-rate`，单位 tok/s。
对各轮已有回答长度按[时长规则](../rk1828/models/whole-model-coverage.md#decode-admission)
估算 Decode 超过 60 秒的会话占比。未提供速度则留空。公开回答长度与本机生成长度可能不同，
该估计不能直接批准任务运行。

### 百炼 Trace A

使用阿里云百炼 [Qwen-Bailian Anonymous Dataset][trace]（Apache 2.0）中的交互请求。
按 `chat_id` 和 `parent_chat_id` 建链，根的父编号为 −1，`turn` 从 1 递增。
排除缺父节点、重复编号、轮次错误、分支或块数不符的链，另选 `type=text` 的整段。
相邻轮只计 `hash_ids` 自开头连续相同且完整的 16-token 输入块。
共同前缀是下界，剩余输入是上界。未对齐部分未知。
[模板改写与尾块补齐][growth]会改变前缀，不能用上一轮的输入加输出长度推算。

本次用 Python 3.12 的 `random.Random(20261227)` 从 56,354,493 字节的文件中选择
一个连续 4 MiB 窗口，起点是从零起算的 47,327,574 字节。舍弃起点残行，补全末行。
以窗口内起始的根节点选样，按时间继续读到公开记录末尾，只补入这些根的 392 条后续记录。
其中 713 条缺直接父节点，连同无法连接到窗口内根的后代共有 1,019 条未纳入。
本片段无重复编号和分支。若停在原切片末尾，只会看到 200 条多轮文本链，补齐后为 310 条。
发布时段以外的结尾仍未知，匿名块也无法说明消息语义。

[trace]: https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/tree/5f7439c51ec248a0c585f7d90a41a6f57773b912
[growth]: https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/main/docs/qa-context-growth-pattern.md

### WildChat-1M

使用 Zhao 等（ICLR 2024）的 [WildChat-1M][wild] 公开脱敏版，遵循 [ODC-BY][license]。
版本 `f12f35c1a0a6084770f68fa40a6167d36b1984e1`。用相同种子重新初始化随机数生成器，
先从 14 个分片中选编号 12，再从 60 个行组中选编号 58，编号均从零起算。
通过公开镜像按列读取 1,000 条记录，只取 `language`、`turn`、`toxic`、`redacted` 和
`conversation` 各消息的 `role`、`content`、`turn_identifier`、`toxic`、`redacted`。
不读取地区、请求头或 IP 相关列。

先排除有标记的 14 条，再排除中英文以外的 204 条、含敏感特征或空消息的 146 条、
可能依赖附件的 25 条。逐轮核对角色、轮标识和消息数，保留最长记录，按轮标识序列
或完整消息前缀去掉 21 条重复记录。规则只能筛选候选，使用正文前还须确认隐私和上下文。
按目标模板重新计数。输出只计可见回答的 ID，原平台的停止符未知。

按轮数和首条消息的关键词，改写、会议、资料问答、写作各得到 1、0、2、7 条候选。
这不足以覆盖规定的更新、修订和前后对照，因此四类主测仍采用自编脚本。
另留未经改写的中文闲聊和英文留样，分别是所选行组的第 477、80 行（从零起算）。
只沿用用户消息，历史回答用于长度统计。本机测试要生成自己的回答。

[wild]: https://huggingface.co/datasets/allenai/WildChat-1M
[license]: https://opendatacommons.org/licenses/by/1-0/

### 离线抽样结果

| 来源与筛选范围 | 会话数 | 轮数 | 输入 | 回答 | 前缀 | 剩余输入 | 超 C512 / C2048 |
|---|---:|---|---|---|---|---|---|
| Trace A 线性链 | 1,185 | 1/1/2 | 259/752/1804 | 183/336/486 | 160/752/2048 | 273/434/610 | 80.8% / 33.7% |
| Trace A 纯文本 | 851 | 1/1/2 | 118/571/866 | 190/340/471 | 96/512/896 | 261/429/610 | 79.7% / 17.3% |
| Trace A 多轮纯文本 | 310 | 2/2/3 | 216/743/1129 | 205/375/521 | 96/512/896 | 261/429/610 | 95.5% / 36.5% |
| WildChat 筛选后、去重前 | 611 | 1/1/1 | 50/147/763 | 159/381/535 | 24/69/407 | 147/470/696 | 71.5% / 6.9% |
| WildChat 去重后 | 590 | 1/1/1 | 49/151/763 | 208/385/544 | 24/69/407 | 147/470/696 | 74.1% / 7.1% |
| WildChat 多轮 | 147 | 2/2/4 | 32/135/615 | 72/364/573 | 24/69/407 | 147/470/696 | 81.6% / 28.6% |

去重后中文 35 段，其中 23 段多轮。英文 555 段，其中 124 段多轮。抽样窗口、来源平台、
语言及模板不同，两个分布分开使用。筛选前被排除的正文没有送入分词器。
本表未采用未经验证的设备速度，60 秒限制所影响的比例未知。

# SpecFerry 命令参考

由 `specferry help --format markdown` 生成。全局选项只列一次。

## `specferry`

```text
编译、测试和分析推理任务
用法 specferry [OPTIONS] <COMMAND>
子命令
  compile  为一个或多个目标编译
  bench    预览或执行有监护的测试
  analyze  离线检查定义、测量结果与数值证据
  manage   查看及管理环境、部署、负载和队列
  help     离线查看主题、命令、示例和指定命令路径
选项
      --location <LOCATION>  仓库、运行目录或支持的数据文件
      --compact  摘要及制表符分列，默认最多 10 行
      --json  输出单个 JSON 对象
      --verbose  包括全部已记录字段
      --fields <FIELDS>  分析或只读查询队列、任务、产物时按字段选列，逗号分隔，保留汇总和错误
      --limit <LIMIT>  筛选、汇总后限制明细行数
  -h, --help  显示帮助
  -V, --version  显示版本
```

## `specferry compile`

```text
为一个或多个目标编译
用法 specferry compile <COMMAND>
子命令
  model     导出整模、指定层或组件
  operator  用受信任的导出器编译独立算子
  program   构建执行器或最小编译测试
选项
  -h, --help  显示帮助
```

## `specferry compile model`

```text
导出整模、指定层或组件
用法 specferry compile model [OPTIONS]
选项
      --name <NAME>  目录中的名称，唯一产物能确定时可省略
      --target <TARGETS>  目标名，可重复或逗号分隔
      --on-compile-host <COMPILE_HOST>  [别名 --compile-host]
      --with-backend <BACKEND>  [别名 --backend]  [可选 specferry, llm-session]
      --on-device <DEVICES>  [别名 --device]
      --with-precision <PRECISION>  [别名 --precision]
      --layers <LAYERS>  含两端的层号或范围，如 0-3
      --component <COMPONENT>
      --shape-mode <SHAPE_MODE>  [可选 static, dynamic]
      --tokens-per-pass <TOKENS_PER_PASS>  静态每种尺寸各编一次，动态只编一次包含所有尺寸
      --context-capacity <CONTEXT_CAPACITY>
      --cores <CORES>  对比推理核数，与编译并行度无关
      --implementation <IMPLEMENTATION>  [可选 rust]
      --with-workload <WORKLOAD>  [别名 --workload]
      --mode <MODE>  [可选 grouped, independent, compare]
      --enable-profiling
      --plan <PLAN>  TOML 默认项，可用 [target-options.<target>] 覆盖
      --with-artifact <ARTIFACT>  [别名 --artifact]
      --build-tag <BUILD_TAG>
      --from-job <FROM_JOB>
      --output-name <OUTPUT_NAME>
      --tag <TAG>
      --job-name <JOB_NAME>
      --depends-on <DEPENDS_ON>
      --in-queue <QUEUE>  [别名 --queue]
      --position <POSITION>  待执行队列中的位置，从 1 开始
      --script <SCRIPT>  受信任的导出器，须在编译机生成 package/SHA256SUMS
      --export-request <EXPORT_REQUEST>  RK1828 内置导出请求 JSON，输出相对新包目录，与脚本互斥
      --memory-mib <MEMORY_MIB>
      --scratch-mib <SCRATCH_MIB>
      --package-mib <PACKAGE_MIB>
      --enqueue  仅提交，不启动执行进程
      --background  启动独立用户服务，返回任务名
      --dry-run  仅预览，不连接主机，不写队列
      --request-id <REQUEST_ID>
  -h, --help  显示帮助
```

## `specferry compile operator`

```text
用受信任的导出器编译独立算子
用法 specferry compile operator [OPTIONS]
选项同 specferry compile model
```

## `specferry compile program`

```text
构建执行器或最小编译测试
用法 specferry compile program [OPTIONS]
选项
      --name <NAME>  目录中的名称，唯一产物能确定时可省略  [可选 runtime, compiler-smoke]
      --target <TARGETS>  目标名，可重复或逗号分隔
      --on-compile-host <COMPILE_HOST>  [别名 --compile-host]
      --implementation <IMPLEMENTATION>  [可选 rust]
      --debug  执行器改用 Debug，默认 Release
      --plan <PLAN>  TOML 默认项，可用 [target-options.<target>] 覆盖
      --tag <TAG>
      --job-name <JOB_NAME>
      --depends-on <DEPENDS_ON>
      --in-queue <QUEUE>  [别名 --queue]
      --position <POSITION>  待执行队列中的位置，从 1 开始
      --enqueue  仅提交，不启动执行进程
      --background  启动独立用户服务，返回任务名
      --dry-run  仅预览，不连接主机，不写队列
      --request-id <REQUEST_ID>
  -h, --help  显示帮助
```

## `specferry bench`

```text
预览或执行有监护的测试
用法 specferry bench <COMMAND>
子命令
  model     测试模型、选定部分或已登记产物
  operator  测试已登记的独立算子
  program   测试已登记程序
  requests  按 TSV 或 TOML 计划预览分组，在监护下执行
选项
  -h, --help  显示帮助
```

## `specferry bench model`

```text
测试模型、选定部分或已登记产物
用法 specferry bench model [OPTIONS]
选项同 specferry compile model
```

## `specferry bench operator`

```text
测试已登记的独立算子
用法 specferry bench operator [OPTIONS]
选项同 specferry compile model
```

## `specferry bench program`

```text
测试已登记程序
用法 specferry bench program [OPTIONS]
选项同 specferry compile model
```

## `specferry bench requests`

```text
按 TSV 或 TOML 计划预览分组，在监护下执行
用法 specferry bench requests [OPTIONS] --profile <PROFILE>
选项
      --profile <PROFILE>  [可选 gemma12-w4, qwen4-w6, qwen4-w8-dialogue, qwen4-hybrid-w8, qwen4-shared-expert-w8, qwen35-9b-w4, qwen35-9b-w4-c2048, qwen35-9b-w4-c2048-m64, gemma4-e4b-w4, gemma4-14b-w6]
      --mode <MODE>  [默认 grouped]  [可选 grouped, independent, compare]
      --max-group <MAX_GROUP>  同一进程连续处理的最大请求数
      --budget <BUDGET>  单次启动的总预留秒数上限，含释放  [默认 900]
      --supervisor <SUPERVISOR>  受信任的同步监护程序，省略时只做条件预览
      --output <OUTPUT>  新的私有队列目录，不续跑旧任务
  -h, --help  显示帮助
```

## `specferry analyze`

```text
离线检查定义、测量结果与数值证据
用法 specferry analyze <COMMAND>
子命令
  codebase      统计源码文件和物理行数，可比较工作区与 Git 版本
  model         查看模型结构及生命周期
  operator      查看已登记算子
  compilation   按核查看编译证据目录中的静态内存估计
  performance   读历史记录、回放时间和主机跟踪，比较匹配的请求
  output        查看 token ID 和精度，或比较原始张量与快照
  coverage      汇总请求覆盖，或核对局部、扩大、整模三级验证证据
  runs          列出已归档来源和任务名
  context       汇总覆盖情况及已知恢复限制
  parity        从 --location 中已释放的任务重算实现差异和时间
  ledger        根据已释放的 RK1828 运行和已验证样本更新候选台账
  measurements  汇总生成记录，支持 JSON、数组或含 measured.*.json 的目录
  budget        按无跟踪的完整实测估计自然 Decode，不启动请求
  grouping      用已释放队列模拟本地 Gemma Session 独立启动的合组
  impact        建议复测范围，未知改动覆盖所有活跃用例
选项
  -h, --help  显示帮助
```

## `specferry analyze codebase`

```text
统计源码文件和物理行数，可比较工作区与 Git 版本
用法 specferry analyze codebase [OPTIONS]
选项
      --group-by <GROUP_BY>  按语言、平台或模块分组，逗号分隔  [默认 language]  [可选 language, platform, module]
      --revision <REVISION>  分支、标签或提交，默认取当前工作区  [别名 --branch]
      --baseline <BASELINE>  从指定 Git 版本到所选版本的净变化
      --platform <PLATFORM>  仅统计标明指定平台或未标明平台的源码  [可选 rk1828, np101, shared]
      --module <MODULE>  选取仓库内的目录，如 framework/models
  -h, --help  显示帮助
```

## `specferry analyze model`

```text
查看模型结构及生命周期
用法 specferry analyze model [OPTIONS]
选项
      --name <NAME>
      --target <TARGETS>
  -h, --help  显示帮助
```

## `specferry analyze operator`

```text
查看已登记算子
用法 specferry analyze operator [OPTIONS]
选项同 specferry analyze model
```

## `specferry analyze compilation`

```text
按核查看编译证据目录中的静态内存估计
用法 specferry analyze compilation [OPTIONS]
选项
      --of-job <JOB>  [别名 --job]
      --of-artifact <ARTIFACT>  含证据目录的产物或已完成的编译任务名  [别名 --artifact]
      --balance <BALANCE>  按 JSON 中的字节预算将单核图分配到卡和核
      --remote  在编译机上读已发布报告和权重大小，不复制权重
  -h, --help  显示帮助
```

## `specferry analyze performance`

```text
读历史记录、回放时间和主机跟踪，比较匹配的请求
用法 specferry analyze performance [OPTIONS]
选项
      --of-job <JOB>  [别名 --job]
      --of-artifact <ARTIFACT>  含证据目录的产物或已完成的编译任务名  [别名 --artifact]
      --of-model <MODEL>  [别名 --model]
      --of-operator <OPERATOR>  按算子筛选带标签任务  [别名 --operator]
      --of-program <PROGRAM>  按程序筛选带标签任务  [别名 --program]
      --target <TARGETS>
      --with-backend <BACKEND>  [别名 --backend]
      --with-precision <PRECISION>  [别名 --precision]
      --input <INPUT>
      --candidate <CANDIDATE>  在 --view compare 下比较第二份文件
      --vary <VARY>  两队列比较时允许变化的条件，可选 width、schedule，逗号分隔  [可选 width, schedule]
      --features  按执行路径拆分覆盖情况，validation 按功能统计各级通过数/实测数
      --tag <TAG>  请求标签或工作流任务组
      --format <FORMAT>  [默认 table]  [可选 markdown, table]
      --view <VIEW>  breakdown 读计时，compare 比较两次执行，timeline 统计并行与等待  [默认 summary]  [可选 summary, breakdown, compare, timeline]
      --in-queue <QUEUE>  按名称读取已登记观察的板测队列  [别名 --queue]
      --recompute  用原始计时及张量重算已释放的共享专家回放
      --reference <REFERENCE>  模型包不在运行目录时显式指定 FP32 回放参考
  -h, --help  显示帮助
```

## `specferry analyze output`

```text
查看 token ID 和精度，或比较原始张量与快照
用法 specferry analyze output [OPTIONS]
选项
      --of-job <JOB>  [别名 --job]
      --of-artifact <ARTIFACT>  含证据目录的产物或已完成的编译任务名  [别名 --artifact]
      --in-queue <QUEUE>  按名称读取已登记观察的板测队列  [别名 --queue]
      --view <VIEW>  [可选 tokens, error, numerics]
      --batch <BATCH>  逐行读取 JSON 张量或快照配对，路径相对清单
      --threads <THREADS>  本次离线分析复用的最大线程数，默认 1
      --kernel <KERNEL>  自动选择或指定标量、NEON、AVX2、AVX-512 实现  [可选 auto, scalar, avx2, avx512, neon]
      --reference <REFERENCE>  参考张量或快照目录
      --snapshots  比较两扁平目录中的同名张量，按扩展名推断类型
      --actual <ACTUAL>  实测张量或快照目录
      --dtype <DTYPE>  [可选 f16, bf16, f32, f64, i8, u8, i16, i32, u32]
      --elements <ELEMENTS>  每个张量必须恰含指定数量的值
      --row-elements <ROW_ELEMENTS>  另按连续行比较，每行含指定个元素，行列从 0 开始
      --atol <ATOL>
      --rtol <RTOL>
      --bitwise
      --check  不一致就失败，显式逐位或容差检查也有此效果
  -h, --help  显示帮助
```

## `specferry analyze coverage`

```text
汇总请求覆盖，或核对局部、扩大、整模三级验证证据
用法 specferry analyze coverage [OPTIONS]
选项
      --of-job <JOB>  [别名 --job]
      --of-artifact <ARTIFACT>  含证据目录的产物或已完成的编译任务名  [别名 --artifact]
      --of-model <MODEL>  [别名 --model]
      --of-operator <OPERATOR>  按算子筛选带标签任务  [别名 --operator]
      --of-program <PROGRAM>  按程序筛选带标签任务  [别名 --program]
      --target <TARGETS>
      --with-backend <BACKEND>  [别名 --backend]
      --with-precision <PRECISION>  [别名 --precision]
      --input <INPUT>
      --candidate <CANDIDATE>  在 --view compare 下比较第二份文件
      --vary <VARY>  两队列比较时允许变化的条件，可选 width、schedule，逗号分隔  [可选 width, schedule]
      --features  按执行路径拆分覆盖情况，validation 按功能统计各级通过数/实测数
      --tag <TAG>  请求标签或工作流任务组
      --format <FORMAT>  [默认 table]  [可选 markdown, table]
      --view <VIEW>  validation 只读核对 JSONL、台账或运行记录，列出各级缺失检查和下一步  [默认 summary]  [可选 summary, validation]
      --in-queue <QUEUE>  按名称读取已登记观察的板测队列  [别名 --queue]
  -h, --help  显示帮助
```

## `specferry analyze runs`

```text
列出已归档来源和任务名
用法 specferry analyze runs [OPTIONS]
选项
      --name <NAME>  精确来源 ID 或 --location 下的相对目录
      --search <SEARCH>  匹配来源 ID 或记录中的任务名
  -h, --help  显示帮助
```

## `specferry analyze context`

```text
汇总覆盖情况及已知恢复限制
用法 specferry analyze context
选项
  -h, --help  显示帮助
```

## `specferry analyze parity`

```text
从 --location 中已释放的任务重算实现差异和时间
用法 specferry analyze parity
选项
  -h, --help  显示帮助
```

## `specferry analyze ledger`

```text
根据已释放的 RK1828 运行和已验证样本更新候选台账
用法 specferry analyze ledger [OPTIONS] --fixtures <FIXTURES>... --output <OUTPUT>
选项
      --ledger <LEDGER>
      --in-queue <ALIAS> <DIR>  已核对的别名和队列目录，按选择顺序重复  [别名 --queue]
      --fixtures <FIXTURES>...
      --output <OUTPUT>
      --screens <SCREENS>  贪心生成的成对比较，显式指定样本和卡数
  -h, --help  显示帮助
```

## `specferry analyze measurements`

```text
汇总生成记录，支持 JSON、数组或含 measured.*.json 的目录
用法 specferry analyze measurements
选项
  -h, --help  显示帮助
```

## `specferry analyze budget`

```text
按无跟踪的完整实测估计自然 Decode，不启动请求
用法 specferry analyze budget [OPTIONS] --deployment <DEPLOYMENT>
选项
      --deployment <DEPLOYMENT>  精确部署标识，含后端、模型、精度、容量和配置
      --cap <CAP>  只估计该输出上限，省略时选最大的合格标准上限
      --seconds <SECONDS>  首个 token 后的乐观秒数预算，不含 TTFT  [默认 60]
      --prompt-tokens <PROMPT_TOKENS>  容量检查计入全部请求行，含最后一次预测
      --capacity <CAPACITY>
  -h, --help  显示帮助
```

## `specferry analyze grouping`

```text
用已释放队列模拟本地 Gemma Session 独立启动的合组
用法 specferry analyze grouping [OPTIONS] --prefix <PREFIX>
选项
      --prefix <PREFIX>  仅模拟一个历史任务标签系列
      --max-group <MAX_GROUP>  每个模拟进程的请求上限  [默认 3]
      --budget <BUDGET>  每个模拟进程预留的总秒数  [默认 900]
  -h, --help  显示帮助
```

## `specferry analyze impact`

```text
建议复测范围，未知改动覆盖所有活跃用例
用法 specferry analyze impact --change <CHANGE>
选项
      --change <CHANGE>  仓库路径或 deployment:MODEL:BACKEND:PRECISION，可重复
  -h, --help  显示帮助
```

## `specferry manage`

```text
查看及管理环境、部署、负载和队列
用法 specferry manage <COMMAND>
子命令
  env        初始化、查看和检查编译主机、目标与运行设备
  models     查看定义或修改模型在本机的可用性，保留数据
  artifacts  列出、获取、暂存或验证部署包，不打开设备
  workloads  查看登记负载或在使用设备前批量检查输入 ID
  queues     查看、暂停、恢复队列或调度符合条件的任务
  jobs       查看证据、调整任务顺序或为运行中的任务选择下一项
  reports    校验并写入独立实验报告，不修改队列和设备释放标记
  workspace  检查工作区或任务文件、格式化源码或运行离线测试
选项
  -h, --help  显示帮助
```

## `specferry manage env`

```text
初始化、查看和检查编译主机、目标与运行设备
用法 specferry manage env [OPTIONS] [-- <COMMAND>...]
位置参数
  [COMMAND]...
选项
      --shell  输出一个本地目标的 Shell 环境变量
      --exec  在选定目标环境中执行 -- 后的本地工具
      --paths  查看解析出的本机工具和 SDK 设置
      --set <KEY=PATH>  仅为 --shell、--paths 或 --exec 覆盖一条路径
      --init  补全未发现项，不动手动配置
      --show  离线读取配置和已有观察（默认）
      --check  本机 EP 只比对内核，SoC 和 RK1828 编译链接最小程序，不运行、不保存结果
      --refresh  成功时更新观察，标记过期项
      --retire  在本机停用所选目标，不改变运行中的任务
      --restore  恢复本机停用的目标，遵循目录限制
      --on-compile-host <HOST>  [默认 local]  [别名 --compile-host]
      --target <TARGETS>
      --on-device <DEVICE>  [别名 --device]
      --dry-run  只显示将执行的检查和写入
  -h, --help  显示帮助
```

## `specferry manage models`

```text
查看定义或修改模型在本机的可用性，保留数据
用法 specferry manage models [OPTIONS]
选项
      --name <NAME>
      --target <TARGETS>
      --retire  对指定目标停用，省略目标时全部停用
      --restore  撤销本地停用，项目排除项仍有效
      --dry-run
  -h, --help  显示帮助
```

## `specferry manage artifacts`

```text
列出、获取、暂存或验证部署包，不打开设备
用法 specferry manage artifacts [OPTIONS] [COMMAND]
子命令
  rk1828             读取 JSON 请求，处理 RK1828 的 ONNX 图、导出与参考检查
  pack-qwen4-inputs  核验分片、复制嵌入并组合旋转位置表
  pack-graphs        打包本地 RK1828 单核图，用于 Qwen3.5 或 Gemma4 四卡 M1
  pack-e4b-bank      打包 Gemma4-E4B 图组，可核对 M1 和 M128 一起常驻时的预算
  pack-12b-bank      组合 Gemma4-12B 的 M64 或 M128 宽图，支持 M128 与 M1 共享权重
  pack-qwen4         打包 Qwen4-9B-A3B C128 四卡通用图
  patch-qwen4        生成 Qwen4 扩容补丁，含替换文件及完整目标包清单，须配合原包使用
  pack-session       打包本地 C2048 M128 的 Gemma4-E4B 或分段 Qwen3.5-9B Session
  pack-gemma         打包 Gemma4-12B（W4 两段或三段）或确定性排名的 Gemma4-14B 四段
选项
      --name <NAME>
      --target <TARGETS>
      --of-model <MODEL>  [别名 --model]
      --deployed  只列已登记部署，离线检查执行配置和缺失条件
      --with-workload <WORKLOAD>  按指定负载检查已部署产物，不提交任务  [别名 --workload]
      --fetch <FETCH>  取回已验证的远端包
      --fetch-job <FETCH_JOB>  按任务名或 ID 取回远端成功编译的产物
      --stage <STAGE>
      --verify <VERIFY>
      --output <OUTPUT>
  -h, --help  显示帮助
```

## `specferry manage artifacts rk1828`

```text
读取 JSON 请求，处理 RK1828 的 ONNX 图、导出与参考检查
用法 specferry manage artifacts rk1828
选项
  -h, --help  显示帮助
```

## `specferry manage artifacts pack-qwen4-inputs`

```text
核验分片、复制嵌入并组合旋转位置表
用法 specferry manage artifacts pack-qwen4-inputs [OPTIONS] --source <SOURCE> --rotary <ROTARY> --output <OUTPUT>
选项
      --source <SOURCE>  已验证的 Qwen4-9B-A3B 检查点
      --rotary <ROTARY>  与目标容量匹配的旋转位置表目录
      --output <OUTPUT>  新包目录，图文件须与目标目录位于同一文件系统
      --capacity <CAPACITY>  [默认 128]
      --reuse-assets <REUSE_ASSETS>  复用已验证的 assets.json，只生成新容量的旋转位置表和元数据
  -h, --help  显示帮助
```

## `specferry manage artifacts pack-graphs`

```text
打包本地 RK1828 单核图，用于 Qwen3.5 或 Gemma4 四卡 M1
用法 specferry manage artifacts pack-graphs [OPTIONS] --converted <CONVERTED> --output <OUTPUT> --name <NAME>
选项
      --converted <CONVERTED>  已编译的图、编译报告和导出元数据目录
      --output <OUTPUT>  新包目录，图文件须与目标目录位于同一文件系统
      --name <NAME>  与导出图和词表匹配的模型名  [可选 qwen3.5-9b, gemma4-e4b, gemma4-12b, gemma4-14b-a4b]
      --capacity <CAPACITY>  [默认 128]
      --precision <PRECISION>  [默认 w4a16]  [可选 w4a16, w6a16, w8a16]
      --base <BASE>  已验证、同精度且容量更小的 M1 包
      --fixed-kv-budget  仅对 A4B M1 W6 C2048 或 W8 C1024 计一次固定 KV，仍须检查设备余量
  -h, --help  显示帮助
```

## `specferry manage artifacts pack-e4b-bank`

```text
打包 Gemma4-E4B 图组，可核对 M1 和 M128 一起常驻时的预算
用法 specferry manage artifacts pack-e4b-bank [OPTIONS] --converted <CONVERTED> --output <OUTPUT> --rows <ROWS>
选项
      --converted <CONVERTED>  已编译的图、编译报告和导出元数据目录
      --output <OUTPUT>  新包目录，图文件须与目标目录位于同一文件系统
      --rows <ROWS>  图的输入行数
      --capacity <CAPACITY>  [默认 128]
      --precision <PRECISION>  [默认 w4a16]  [可选 w4a16, w6a16, w8a16]
      --packed
      --packed-producers  只合并写入 KV 的层，读取共享 KV 的层保留独立端口
      --base <BASE>  已验证的 E4B C128 基础包
      --rotary <ROTARY>  与目标容量匹配的旋转位置表目录
      --paired-m1 <PAIRED_M1>  用此 M1 包检查与 M128 图组一起常驻时的逐核预算
      --ple-bank <PLE_BANK>  在 C1024 复用已验证的 C512 M128 逐层嵌入投影
  -h, --help  显示帮助
```

## `specferry manage artifacts pack-12b-bank`

```text
组合 Gemma4-12B 的 M64 或 M128 宽图，支持 M128 与 M1 共享权重
用法 specferry manage artifacts pack-12b-bank [OPTIONS] --converted <CONVERTED> --output <OUTPUT> --base <BASE> --rows <ROWS>
选项
      --converted <CONVERTED>  已编译的图、编译报告和导出元数据目录
      --output <OUTPUT>  新包目录，图文件须与目标目录位于同一文件系统
      --base <BASE>  已验证的同精度 C512 基础包
      --rows <ROWS>  图的输入行数
      --layers <LAYERS>...  选用宽图的各层编号，不重复，默认全部 48 层
      --packed
      --prefill-only  有宽图的层不再保留 M1，只允许预测一个 token
      --resident  按受监护的常驻方案检查 M128 与 M1，须另外检查设备余量
      --split-heads <SPLIT_HEADS>  按顺序导出的八份词表切片目录
      --pair-precision <PAIR_PRECISION>  启用 M128 和 M1 共用权重，指定编译精度  [可选 w4a16, w6a16, w8a16]
      --capacity <CAPACITY>  [默认 512]
      --rotary <ROTARY>  与目标容量匹配的旋转位置表目录
  -h, --help  显示帮助
```

## `specferry manage artifacts pack-qwen4`

```text
打包 Qwen4-9B-A3B C128 四卡通用图
用法 specferry manage artifacts pack-qwen4 [OPTIONS] --converted <CONVERTED> --output <OUTPUT> --precision <PRECISION>
选项
      --converted <CONVERTED>  已编译的图、编译报告和导出元数据目录
      --output <OUTPUT>  新包目录，图文件须与目标目录位于同一文件系统
      --precision <PRECISION>  解码器编译精度  [可选 w4a16, w6a16, w8a16]
      --devices <DEVICES> <DEVICES> <DEVICES> <DEVICES>  按执行顺序传入四张不同的 PCIe 卡的设备标识
  -h, --help  显示帮助
```

## `specferry manage artifacts patch-qwen4`

```text
生成 Qwen4 扩容补丁，含替换文件及完整目标包清单，须配合原包使用
用法 specferry manage artifacts patch-qwen4 [OPTIONS] --converted <CONVERTED> --output <OUTPUT> --base <BASE> --inputs <INPUTS>
选项
      --converted <CONVERTED>  扩容后的十个注意力核心图及元数据目录
      --output <OUTPUT>  新补丁目录，不能直接当作完整包验证或部署
      --base <BASE>  已验证的 Qwen4 C128 原包，保持不变
      --inputs <INPUTS>  匹配的旋转位置表及输入资源清单目录
      --capacity <CAPACITY>  [默认 512]
  -h, --help  显示帮助
```

## `specferry manage artifacts pack-session`

```text
打包本地 C2048 M128 的 Gemma4-E4B 或分段 Qwen3.5-9B Session
用法 specferry manage artifacts pack-session [OPTIONS] --tables <TABLES> --model <MODEL> --output <OUTPUT>
选项
      --tables <TABLES>  含匹配嵌入表的导出目录
      --model <MODEL>  首个或唯一编译模型，同目录需有配套 .weight 和 .safetensors
      --output <OUTPUT>
      --tail <TAIL>  分段 Gemma4-E4B 或 Qwen3.5-9B 的第二个模型
  -h, --help  显示帮助
```

## `specferry manage artifacts pack-gemma`

```text
打包 Gemma4-12B（W4 两段或三段）或确定性排名的 Gemma4-14B 四段
用法 specferry manage artifacts pack-gemma [OPTIONS] --embedding <EMBEDDING> --front <FRONT> --tail <TAIL> --output <OUTPUT>
选项
      --embedding <EMBEDDING>
      --front <FRONT>
      --tail <TAIL>
      --output <OUTPUT>
      --precision <PRECISION>  编译记录中的解码器精度，三段时必填  [可选 w4a16, w6a16, w8a16]
      --middle <MIDDLE>...  12B 的一个中间模型，或 14B W6 C2048 按顺序排列的两个中间模型
      --capacity <CAPACITY>  [默认 1024]  [可选 1024, 2048]
  -h, --help  显示帮助
```

## `specferry manage workloads`

```text
查看登记负载或在使用设备前批量检查输入 ID
用法 specferry manage workloads [OPTIONS]
选项
      --name <NAME>
      --target <TARGETS>
      --dialogue <DIALOGUE>  检查多轮对话脚本
      --tokenizer <TOKENIZER>  本地分词器与固定模板目录
      --answers <ANSWERS>  先前各轮真实输出，每行一组 ID 或一条 JSON 记录
      --show-answers  显示自编问题、判据和解码后的答案
      --export-input <EXPORT_INPUT>  把下一轮真实输入写入新文件
      --trace-a <TRACE_A>  统计公开 Trace A 样本的对话长度变化
      --wildchat <WILDCHAT>  按目标模板统计脱敏的 WildChat 多轮样本
      --decode-rate <DECODE_RATE>  用指定的首词后吞吐估算 60 秒内能完成的比例
      --inspect-input <INSPECT_INPUT>  每行一串空格分隔的无符号 token ID，检查时不打印 ID
      --context-capacity <CONTEXT_CAPACITY>  编译容量，含请求的输出
      --tokens-per-pass <TOKENS_PER_PASS>  所有请求共用一个宽度，或每行一个
      --request-caps <REQUEST_CAPS>  所有请求共用一个正输出上限，或每行一个
      --m1-tail-only <M1_TAIL_ONLY>  提示末尾最多逐步运行多少个 token
      --vocabulary-size <VOCABULARY_SIZE>  拒绝词表范围外的 ID
  -h, --help  显示帮助
```

## `specferry manage queues`

```text
查看、暂停、恢复队列或调度符合条件的任务
用法 specferry manage queues [OPTIONS]
选项
      --next <NEXT>  为 --location 的运行中监护程序选择下一条合格请求
      --name <NAME>
      --paths  按队列名列出运行目录、日志和已有报告，只读
      --log  按外部队列名查看控制器日志，单项日志用 manage jobs --log
      --errors  各日志末尾只保留错误
      --tail <TAIL>  取日志末尾 N 行，最多读取 64 KiB
      --type <KIND>  [可选 compile, bench]
      --state <STATES>  只读筛选队列状态，逗号分隔，如 running,in-progress  [可选 idle, paused, pending, running, blocked, safety-stop, planned, in-progress, done, partial, unverified, released-unverified, unknown]
      --observe <OBSERVE>  登记已有 RK1828 运行，只读查询进度，不调度
      --pause
      --resume  恢复调度资格，不解除安全停机
      --recover  调度器空闲时核对已验证的远端发布，重排依赖已成功的跳过项，不启动执行进程或解除停机
      --run  调度所有未暂停队列中的待执行任务
      --compile-slots <COMPILE_SLOTS>  仅覆盖本次并行编译数，仍查远端资源
      --background
      --if-version <IF_VERSION>
  -h, --help  显示帮助
```

## `specferry manage jobs`

```text
查看证据、调整任务顺序或为运行中的任务选择下一项
用法 specferry manage jobs [OPTIONS]
选项
      --attempt <ATTEMPT>  正在执行的尝试号
      --decision <DECISION>  本次尝试内的选择序号
      --choose-cap <CHOOSE_CAP>  在可选范围内指定下一条请求的输出上限
      --skip-next  跳过本次待选请求
      --finish-after-current  在本次选择时结束整组并检查释放
      --name <NAME>  稳定任务名或 ID，修改时必填  [别名 --id]
      --in-queue <QUEUE>  指定工作流或观察队列，可重复或逗号分隔，多队列只读  [别名 --queue]
      --all-queues  只读查询所有登记队列，包括外部观察队列
      --summary  按队列统计筛选后的任务，先统计再限制行数
      --state <STATE>  精确匹配任务状态，可重复或逗号分隔  [可选 pending, running, done, failed, invalid, safety-stop, skipped, blocked, excluded, cancelled, released, report-unverified, unverified]
      --batch <BATCH>
      --tag <TAG>
      --target <TARGET>
      --running
      --failed  包括 failed、invalid 和 safety-stop 三种状态
      --today  仅今天创建的任务（UTC）
      --latest  多队列查询时每个队列取最后一条匹配任务
      --log  查看持久保存的尝试记录
      --errors  各日志末尾只保留错误
      --tail <TAIL>  取日志末尾 N 行，最多读取 64 KiB
      --status  检查 --location 下记录的控制器或设备恢复状态
      --check-remote  显式查询远端最近一次编译，不重新提交
      --move-before <MOVE_BEFORE>
      --move-after <MOVE_AFTER>
      --move-to <MOVE_TO>
      --move-to-end
      --cancel
      --retry  为失败任务追加一次尝试，安全停机不重试
      --if-version <IF_VERSION>
  -h, --help  显示帮助
```

## `specferry manage reports`

```text
校验并写入独立实验报告，不修改队列和设备释放标记
用法 specferry manage reports [OPTIONS] --output <OUTPUT>
选项
      --output <OUTPUT>  已有目录，生成 NAME.experiment.json，不覆盖原文件
      --from <FROM>  完整实验 JSON 文件，- 表示标准输入
      --name <NAME>  实验名称，供外部队列读取时与任务名一致
      --target <TARGET>  单个执行目标
      --scope <SCOPE>  测量范围，如 operator、prefill 或 generation
      --metric <METRIC>  公共指标，例如 wall_s=0.25，可重复
      --execution <EXECUTION>  [可选 completed, failed, skipped, stopped, unknown]
      --numerics <NUMERICS>  [可选 passed, mismatch, not-applicable, unknown]
      --release <RELEASE>  [可选 verified, failed, not-applicable, unknown]
      --dry-run  校验格式与输出位置，不写文件
  -h, --help  显示帮助
```

## `specferry manage workspace`

```text
检查工作区或任务文件、格式化源码或运行离线测试
用法 specferry manage workspace [OPTIONS]
选项
      --of-job <JOB>  [别名 --job]
      --test  离线测试执行器，默认 Release。CLI 测试用 make test-cli
      --debug  仅本次离线测试使用 Debug
      --filter <FILTER>  按测试名子串筛选本机离线测试，零匹配报错
      --check-format  只检查格式和行宽，不改文件
      --format <PATH>...  选取仓库内的源码文件或目录进行格式化
      --check  只检查所选源码，不写入修改
      --target <TARGET>
      --dry-run
  -h, --help  显示帮助
```

## `specferry help`

```text
离线查看主题、命令、示例和指定命令路径
用法 specferry help [OPTIONS] [TOPIC]...
位置参数
  [TOPIC]...  命令路径、targets 或 profiles，省略时列顶层命令
选项
      --target <TARGET>  按执行目标筛选配置或实验
      --format <FORMAT>  向标准输出写入完整参考  [可选 markdown, man]
  -h, --help  显示帮助
```

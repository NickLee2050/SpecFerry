# SpecFerry 命令参考

由 `specferry help --format markdown` 生成。全局选项在定义它的命令下列出，子命令可沿用。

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
      --on-compile-host <COMPILE_HOST>  指定编译主机，仅编译时使用  [别名 --compile-host]
      --with-backend <BACKEND>  指定推理后端  [别名 --backend]  [可选 specferry, llm-session]
      --on-device <DEVICES>  测试时使用的设备名，多个用逗号分隔  [别名 --device]
      --with-precision <PRECISION>  指定精度组合，例如 w6a16  [别名 --precision]
      --layers <LAYERS>  模型层号或含两端的范围，如 0-3
      --component <COMPONENT>  仅选择模型中的指定组件
      --shape-mode <SHAPE_MODE>  对 --tokens-per-pass 所列尺寸使用静态图或动态图  [可选 static, dynamic]
      --tokens-per-pass <TOKENS_PER_PASS>  静态每种尺寸各编一次，动态只编一次包含所有尺寸
      --context-capacity <CONTEXT_CAPACITY>  编译容量，含请求的输出
      --cores <CORES>  对比推理核数，与编译并行度无关
      --implementation <IMPLEMENTATION>  选择程序实现，仅适用于 compile program  [可选 rust]
      --with-workload <WORKLOAD>  测试所用的已登记负载  [别名 --workload]
      --mode <MODE>  测试时合组执行、独立启动或对比两种方式  [可选 grouped, independent, compare]
      --enable-profiling  测试时启用性能分析
      --plan <PLAN>  TOML 默认项，可用 [target-options.<target>] 覆盖
      --with-artifact <ARTIFACT>  测试时直接使用已登记的产物  [别名 --artifact]
      --build-tag <BUILD_TAG>  测试时按构建标签选择已登记的产物
      --from-job <FROM_JOB>  测试时使用指定编译任务的输出
      --output-name <OUTPUT_NAME>  从 --from-job 的多个输出中选定一个
      --tag <TAG>  给新任务添加标签，可重复指定
      --job-name <JOB_NAME>  指定便于查询和引用的任务名
      --depends-on <DEPENDS_ON>  依赖的前置任务，可重复指定
      --in-queue <QUEUE>  将任务提交至指定工作流队列  [别名 --queue]
      --position <POSITION>  待执行队列中的位置，从 1 开始
      --script <SCRIPT>  编译时使用的可信导出器，须在编译机生成 package/payload.tsv
      --export-request <EXPORT_REQUEST>  compile model 的 RK1828 导出请求 JSON，输出相对新包目录，与脚本互斥
      --memory-mib <MEMORY_MIB>  导出任务的内存预算（MiB）
      --scratch-mib <SCRATCH_MIB>  导出任务的临时空间预算（MiB）
      --package-mib <PACKAGE_MIB>  导出任务的持久包空间预算（MiB）
      --enqueue  仅提交，不启动执行进程
      --background  启动独立用户服务，返回任务名
      --dry-run  仅预览，不连接主机，不写队列
      --request-id <REQUEST_ID>  提交请求标识，同一标识用于避免重复提交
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
      --name <NAME>  要构建的程序或测试组  [可选 runtime, device-checks, compiler-smoke]
      --target <TARGETS>  目标名，可重复或逗号分隔
      --on-compile-host <COMPILE_HOST>  指定编译主机，仅编译时使用  [别名 --compile-host]
      --implementation <IMPLEMENTATION>  选择程序实现，仅适用于 compile program  [可选 rust]
      --debug  执行器改用 Debug，默认 Release
      --plan <PLAN>  TOML 默认项，可用 [target-options.<target>] 覆盖
      --tag <TAG>  给新任务添加标签，可重复指定
      --job-name <JOB_NAME>  指定便于查询和引用的任务名
      --depends-on <DEPENDS_ON>  依赖的前置任务，可重复指定
      --in-queue <QUEUE>  将任务提交至指定工作流队列  [别名 --queue]
      --position <POSITION>  待执行队列中的位置，从 1 开始
      --enqueue  仅提交，不启动执行进程
      --background  启动独立用户服务，返回任务名
      --dry-run  仅预览，不连接主机，不写队列
      --request-id <REQUEST_ID>  提交请求标识，同一标识用于避免重复提交
  -h, --help  显示帮助
```

## `specferry bench`

```text
预览或执行有监护的测试
用法 specferry bench <COMMAND>
子命令
  np101     执行受监护的 EP 测试或管理 SoC 部署、运行和恢复
  model     测试模型、选定部分或已登记产物
  operator  测试已登记的独立算子
  program   测试已登记程序
  requests  按 TSV 或 TOML 计划预览分组，在监护下执行
选项
  -h, --help  显示帮助
```

## `specferry bench np101`

```text
执行受监护的 EP 测试或管理 SoC 部署、运行和恢复
用法 specferry bench np101 <COMMAND>
子命令
  check     在 EP 上执行一项限时检查。每个子命令都要指定 --output，可先用 --prepare-only 预览
  ep        核对已准备的生成请求并在 EP 监护下执行
  deploy    部署或重新核对 NP101 SoC 包，不运行模型
  run       在 NP101 SoC 上提交一次限时运行并收集证据
  collect   继续收集既有 SoC 运行的结果，不重复提交
  watchdog  检查 SoC 看门狗，或按恢复条件尝试一次复位
选项
  -h, --help  显示帮助
```

## `specferry bench np101 check`

```text
在 EP 上执行一项限时检查。每个子命令都要指定 --output，可先用 --prepare-only 预览
用法 specferry bench np101 check [OPTIONS] <COMMAND>
子命令
  lookup             核对按索引读取的嵌入向量
  projection         检查线性投影或映射回读
  fp16-preservation  检查运算后 FP16 值的保留情况
  sampling           检查多项分布采样的输出范围和频率
  kv                 检查键值缓存的读写
  cache-append       检查向缓存追加数据的结果
  memory             检查设备内存分配和释放
  opt                用独立参考检查 OPT 解码层、整模、输入输出或选词
  compiled-graph     用固定输入和预期输出检查编译图
  compiled-model     检查 OPT C64 整模的公开端口，用 17 个输入 token 验证 16 个生成 token 和末层状态
选项
      --output <OUTPUT>  保存原始输出和监护证据的新目录
      --timeout <TIMEOUT>  EP 子进程总时限（秒），范围 1 到 300  [默认 120]
      --sudo-read-only  只在读取受限的系统诊断信息时使用 sudo
      --prepare-only  只检查输入并预览运行器参数，不打开设备
      --sdk-timing  逐次记录 SDK 调用时间
      --trace-driver  记录驱动调用，跟踪结果仅供诊断
  -h, --help  显示帮助
```

## `specferry bench np101 check lookup`

```text
核对按索引读取的嵌入向量
用法 specferry bench np101 check lookup --operator <OPERATOR>
选项
      --operator <OPERATOR>  本次只测指定的算子或回读方式  [可选 gather, embedding]
  -h, --help  显示帮助
```

## `specferry bench np101 check projection`

```text
检查线性投影或映射回读
用法 specferry bench np101 check projection --operator <OPERATOR>
选项
      --operator <OPERATOR>  本次只测指定的算子或回读方式  [可选 matmul-add, mapped-readback]
  -h, --help  显示帮助
```

## `specferry bench np101 check fp16-preservation`

```text
检查运算后 FP16 值的保留情况
用法 specferry bench np101 check fp16-preservation --operator <OPERATOR>
选项
      --operator <OPERATOR>  本次只测指定的算子或回读方式  [可选 add, select]
  -h, --help  显示帮助
```

## `specferry bench np101 check sampling`

```text
检查多项分布采样的输出范围和频率
用法 specferry bench np101 check sampling [OPTIONS]
选项
      --dtype <DTYPE>  采样输入类型，F16_TO_F32 表示先从 FP16 转到 FP32  [默认 F16_TO_F32]  [可选 F16, F32, F16_TO_F32]
      --classes <CLASSES>  采样类别数，8 到 50272 之间的 8 的倍数  [默认 8]
      --samples <SAMPLES>  采样次数，范围 1 到 8192  [默认 4096]
  -h, --help  显示帮助
```

## `specferry bench np101 check kv`

```text
检查键值缓存的读写
用法 specferry bench np101 check kv
选项
  -h, --help  显示帮助
```

## `specferry bench np101 check cache-append`

```text
检查向缓存追加数据的结果
用法 specferry bench np101 check cache-append
选项
  -h, --help  显示帮助
```

## `specferry bench np101 check memory`

```text
检查设备内存分配和释放
用法 specferry bench np101 check memory
选项
  -h, --help  显示帮助
```

## `specferry bench np101 check opt`

```text
用独立参考检查 OPT 解码层、整模、输入输出或选词
用法 specferry bench np101 check opt [OPTIONS] --fixture <FIXTURE>
选项
      --fixture <FIXTURE>  prepare-components 生成的输入和参考目录
      --deployment <DEPLOYMENT>  真实检查点的权重目录，合成选词检查不需要
  -h, --help  显示帮助
```

## `specferry bench np101 check compiled-graph`

```text
用固定输入和预期输出检查编译图
用法 specferry bench np101 check compiled-graph [OPTIONS] --fixture <FIXTURE>
选项
      --fixture <FIXTURE>  含编译图及配套测试数据的目录
      --repeat  在同一进程中重复执行编译图 12 次
  -h, --help  显示帮助
```

## `specferry bench np101 check compiled-model`

```text
检查 OPT C64 整模的公开端口，用 17 个输入 token 验证 16 个生成 token 和末层状态
用法 specferry bench np101 check compiled-model --deployment <DEPLOYMENT> --request <REQUEST>
选项
      --deployment <DEPLOYMENT>  已核对的 NP101 权重目录
      --request <REQUEST>  含执行配置、生成规则和参考结果的请求目录
  -h, --help  显示帮助
```

## `specferry bench np101 ep`

```text
核对已准备的生成请求并在 EP 监护下执行
用法 specferry bench np101 ep [OPTIONS] --family <FAMILY> --deployment <DEPLOYMENT> --request <REQUEST> --output <OUTPUT>
选项
      --family <FAMILY>  请求所用的模型系列  [可选 opt, qwen3_5]
      --deployment <DEPLOYMENT>  已核对的 NP101 权重目录
      --request <REQUEST>  含执行配置、生成规则和参考结果的请求目录
      --package <PACKAGE>  Qwen 的图包目录。OPT 在请求中指定相对路径，不传此项
      --output <OUTPUT>  保存原始输出和监护证据的新目录
      --prepare-only  只检查输入并预览运行器参数，不打开设备
      --timeout <TIMEOUT>  EP 子进程总时限（秒），范围 1 到 300  [默认 120]
      --sudo-read-only  只在读取受限的系统诊断信息时使用 sudo
      --sdk-timing  逐次记录 SDK 调用时间
      --sdk-summary  按类别汇总 SDK 调用时间，与 --sdk-timing 互斥
      --trace-driver  记录驱动调用，跟踪结果仅供诊断
      --board-power-cycled  已确认 EP 断电重启，仅用于恢复对照，仍须检查设备和保留的故障记录
      --numerical-diagnostic  针对已记录的数值异常执行诊断，不能绕过硬件停机
      --profiler-output <PROFILER_OUTPUT>  保存性能分析器输出的新文件，须单独运行
  -h, --help  显示帮助
```

## `specferry bench np101 deploy`

```text
部署或重新核对 NP101 SoC 包，不运行模型
用法 specferry bench np101 deploy [OPTIONS] <BUNDLE>
位置参数
  <BUNDLE>  本机已准备的 SoC 部署包目录
选项
      --host <HOST>  已配置的 SoC 连接名  [默认 np101]
      --remote <REMOTE>  板端部署目录，省略时用本机包目录名确定
      --verify-only  复核已有部署并更新核对记录，不重新上传模型
      --reuse-from <REUSE_FROM>  复用同级目录中已核对的板端部署，可重复指定
  -h, --help  显示帮助
```

## `specferry bench np101 run`

```text
在 NP101 SoC 上提交一次限时运行并收集证据
用法 specferry bench np101 run [OPTIONS] --output <OUTPUT> <BUNDLE>
位置参数
  <BUNDLE>  本机已准备的 SoC 部署包目录
选项
      --host <HOST>  已配置的 SoC 连接名  [默认 np101]
      --remote <REMOTE>  板端部署目录，省略时用本机包目录名确定
      --output <OUTPUT>  保存原始输出和监护证据的新目录
      --timeout <TIMEOUT>  就绪后整批推理时限（秒）。OPT 最多 300，Qwen 可预先指定至 600  [默认 300]
      --prepare-timeout <PREPARE_TIMEOUT>  加载、建图、验证及预热的总时限（秒），最多 240  [默认 240]
      --diagnostic-baseline <DIAGNOSTIC_BASELINE>  与当前故障标记和部署包绑定的显式诊断授权 JSON
  -h, --help  显示帮助
```

## `specferry bench np101 collect`

```text
继续收集既有 SoC 运行的结果，不重复提交
用法 specferry bench np101 collect --output <OUTPUT> <BUNDLE>
位置参数
  <BUNDLE>  本机已准备的 SoC 部署包目录
选项
      --output <OUTPUT>  原运行留下的结果目录，须含 session.json
  -h, --help  显示帮助
```

## `specferry bench np101 watchdog`

```text
检查 SoC 看门狗，或按恢复条件尝试一次复位
用法 specferry bench np101 watchdog <ACTION> <FOLDER>
位置参数
  <ACTION>  inspect 仅检查，reset-once 在满足恢复条件后尝试一次复位  [可选 inspect, reset-once]
  <FOLDER>  inspect 使用新证据目录，reset-once 使用同次检查的目录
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
      --profile <PROFILE>  选用与模型、设备、精度和容量匹配的运行配置  [可选 gemma12-w4, qwen4-w6, qwen4-w8-dialogue, qwen4-hybrid-w8, qwen4-shared-expert-w8, qwen35-9b-w4, qwen35-9b-w4-c2048, qwen35-9b-w4-c2048-m64, gemma4-e4b-w4, gemma4-14b-w6]
      --mode <MODE>  同进程合组、逐请求独立启动或比较两种方式  [默认 grouped]  [可选 grouped, independent, compare]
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
      --name <NAME>  选择已登记的模型名
      --target <TARGETS>  目标名，可重复或逗号分隔
  -h, --help  显示帮助
```

## `specferry analyze operator`

```text
查看已登记算子
用法 specferry analyze operator [OPTIONS]
选项
      --name <NAME>  选择已登记的算子名
      --target <TARGETS>  目标名，可重复或逗号分隔
  -h, --help  显示帮助
```

## `specferry analyze compilation`

```text
按核查看编译证据目录中的静态内存估计
用法 specferry analyze compilation [OPTIONS]
选项
      --of-job <JOB>  按任务名或 ID 选择要检查的任务  [别名 --job]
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
      --of-job <JOB>  按任务名或 ID 选择要检查的任务  [别名 --job]
      --of-artifact <ARTIFACT>  含证据目录的产物或已完成的编译任务名  [别名 --artifact]
      --of-model <MODEL>  按模型筛选  [别名 --model]
      --of-operator <OPERATOR>  按算子筛选带标签任务  [别名 --operator]
      --of-program <PROGRAM>  按程序筛选带标签任务  [别名 --program]
      --target <TARGETS>  目标名，可重复或逗号分隔
      --with-backend <BACKEND>  指定推理后端  [别名 --backend]
      --with-precision <PRECISION>  指定精度组合，例如 w6a16  [别名 --precision]
      --input <INPUT>  按实际输入 token 数筛选
      --candidate <CANDIDATE>  在 --view compare 下比较第二份文件
      --vary <VARY>  两队列比较时允许变化的条件，可选 width、schedule，逗号分隔  [可选 width, schedule]
      --features  此项仅用于 analyze coverage 的功能统计
      --tag <TAG>  请求标签或工作流任务组
      --format <FORMAT>  以 Markdown 或终端表格显示结果  [默认 table]  [可选 markdown, table]
      --view <VIEW>  breakdown 读计时，compare 比较两次执行，timeline 统计并行与等待，sdk 从 JSON 分析 NP101 计时  [默认 summary]  [可选 summary, breakdown, compare, timeline, sdk]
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
      --of-job <JOB>  按任务名或 ID 选择要检查的任务  [别名 --job]
      --of-artifact <ARTIFACT>  含证据目录的产物或已完成的编译任务名  [别名 --artifact]
      --in-queue <QUEUE>  按名称读取已登记观察的板测队列  [别名 --queue]
      --view <VIEW>  查看生成 ID、误差或数值检查记录  [可选 tokens, error, numerics]
      --batch <BATCH>  逐行读取 JSON 张量或快照配对，路径相对清单
      --threads <THREADS>  本次离线分析复用的最大线程数，默认 1
      --kernel <KERNEL>  自动选择或指定标量、NEON、AVX2、AVX-512 实现  [可选 auto, scalar, avx2, avx512, neon]
      --reference <REFERENCE>  参考张量或快照目录，NP101 Qwen 传含 request.json、reference.json 及张量的目录
      --snapshots  比较两扁平目录中的同名张量，按扩展名推断类型
      --np101-qwen  按参考目录中的请求和参考记录，用固定容差核对隐藏值、递归状态和每头有效 KV
      --actual <ACTUAL>  实测张量或快照目录
      --dtype <DTYPE>  原始参考和实测张量的数据类型  [可选 f16, bf16, f32, f64, i8, u8, i16, i32, u32]
      --elements <ELEMENTS>  每个张量必须恰含指定数量的值
      --row-elements <ROW_ELEMENTS>  另按连续行比较，每行含指定个元素，行列从 0 开始
      --atol <ATOL>  允许的绝对误差
      --rtol <RTOL>  相对参考值允许的误差比例
      --bitwise  要求逐位相同
      --check  不一致就失败，显式逐位或容差检查也有此效果
  -h, --help  显示帮助
```

## `specferry analyze coverage`

```text
汇总请求覆盖，或核对局部、扩大、整模三级验证证据
用法 specferry analyze coverage [OPTIONS]
选项
      --of-job <JOB>  按任务名或 ID 选择要检查的任务  [别名 --job]
      --of-artifact <ARTIFACT>  含证据目录的产物或已完成的编译任务名  [别名 --artifact]
      --of-model <MODEL>  按模型筛选  [别名 --model]
      --of-operator <OPERATOR>  按算子筛选带标签任务  [别名 --operator]
      --of-program <PROGRAM>  按程序筛选带标签任务  [别名 --program]
      --target <TARGETS>  目标名，可重复或逗号分隔
      --with-backend <BACKEND>  指定推理后端  [别名 --backend]
      --with-precision <PRECISION>  指定精度组合，例如 w6a16  [别名 --precision]
      --input <INPUT>  按实际输入 token 数筛选
      --candidate <CANDIDATE>  此项仅用于 analyze performance --view compare
      --vary <VARY>  此项仅用于 analyze performance --view compare  [可选 width, schedule]
      --features  按执行路径拆分覆盖情况，validation 按功能统计各级通过数/实测数
      --tag <TAG>  请求标签或工作流任务组
      --format <FORMAT>  以 Markdown 或终端表格显示结果  [默认 table]  [可选 markdown, table]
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
      --ledger <LEDGER>  作为更新起点的台账文件
      --in-queue <ALIAS> <DIR>  已核对的别名和队列目录，按选择顺序重复  [别名 --queue]
      --fixtures <FIXTURES>...  用于核对样本和请求的一个或多个测试数据目录
      --output <OUTPUT>  保存候选台账和异常记录的目录，须与队列分开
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
      --capacity <CAPACITY>  与 --prompt-tokens 配合检查总容量（token 数）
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
  [COMMAND]...  在 --exec 后用 -- 分隔本地命令及其参数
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
      --on-compile-host <HOST>  需要查看、配置或检查的编译主机  [默认 local]  [别名 --compile-host]
      --target <TARGETS>  目标名，可重复或逗号分隔
      --on-device <DEVICE>  需要查看或检查的运行设备  [别名 --device]
      --dry-run  只显示将执行的检查和写入
  -h, --help  显示帮助
```

## `specferry manage models`

```text
查看定义或修改模型在本机的可用性，保留数据
用法 specferry manage models [OPTIONS]
选项
      --name <NAME>  选择已登记的模型名
      --target <TARGETS>  目标名，可重复或逗号分隔
      --retire  对指定目标停用，省略目标时全部停用
      --restore  撤销本地停用，项目排除项仍有效
      --dry-run  预览模型可用性变更，不写入配置
  -h, --help  显示帮助
```

## `specferry manage artifacts`

```text
列出、获取、暂存或验证部署包，不打开设备
用法 specferry manage artifacts [OPTIONS] [COMMAND]
子命令
  download           下载指定修订的 OPT-350M 检查点，支持离线预览
  evaluate           用独立参考核对 NP101 的生成结果、状态及释放记录
  opt                离线准备和检查 NP101 的 OPT-350M 权重、请求及图
  qwen               离线准备和检查 NP101 的 Qwen3.5-0.8B 文本模型
  rk1828             读取 JSON 请求，处理 RK1828 的 ONNX 图、导出与参考检查
  pack-qwen4-inputs  核验分片、复制嵌入并组合旋转位置表
  bundle             用准备配置、权重和请求离线组装 NP101 SoC 部署包
  check-preparation  离线检查 NP101 SoC 准备配置和执行选项
  verify-weights     单次读取核验 NP101 权重包、张量、行块和原生索引
  pack-graphs        打包本地 RK1828 单核图，用于 Qwen3.5 或 Gemma4 四卡 M1
  pack-e4b-bank      打包 Gemma4-E4B 图组，可核对 M1 和 M128 一起常驻时的预算
  pack-12b-bank      组合 Gemma4-12B 的 M64 或 M128 宽图，支持 M128 与 M1 共享权重
  pack-qwen4         打包 Qwen4-9B-A3B C128 四卡通用图
  patch-qwen4        生成 Qwen4 扩容补丁，含替换文件及完整目标包清单，须配合原包使用
  pack-session       打包本地 C2048 M128 导出或指定厂商的 RK1828 Session
  pack-gemma         打包 Gemma4-12B 的两段 W4 或三段模型，或按顺序打包 Gemma4-14B-A4B 的四段 W6
选项
      --name <NAME>  按登记的产物名筛选
      --target <TARGETS>  目标名，可重复或逗号分隔
      --of-model <MODEL>  按模型筛选  [别名 --model]
      --deployed  只列已登记部署，离线检查执行配置和缺失条件
      --with-workload <WORKLOAD>  按指定负载检查已部署产物，不提交任务  [别名 --workload]
      --fetch <FETCH>  取回已验证的远端包
      --fetch-job <FETCH_JOB>  按任务名或 ID 取回远端成功编译的产物
      --stage <STAGE>  核对已有部署包并复制到 --output 指定的新目录
      --verify <VERIFY>  按清单核对指定包的文件集合和长度，不复制文件
      --output <OUTPUT>  取回或暂存部署包的新目录
  -h, --help  显示帮助
```

## `specferry manage artifacts download`

```text
下载指定修订的 OPT-350M 检查点，支持离线预览
用法 specferry manage artifacts download [OPTIONS]
选项
      --output <OUTPUT>  模型存储根目录，按所有者和模型名分层  [默认 .cache/models]
      --dry-run  显示已固定的仓库、修订和目的地，不访问网络
      --workers <WORKERS>  下载并行数，范围 1 到 80  [默认 4]
      --http-only  禁用 Xet 传输，改用直接 HTTPS
  -h, --help  显示帮助
```

## `specferry manage artifacts evaluate`

```text
用独立参考核对 NP101 的生成结果、状态及释放记录
用法 specferry manage artifacts evaluate --family <FAMILY> --target <TARGET> --request <REQUEST> --actual <ACTUAL>
选项
      --family <FAMILY>  实测请求的模型系列  [可选 qwen3_5, opt]
      --target <TARGET>  产生实测数据的 NP101 平台  [可选 ep, soc]
      --request <REQUEST>  准备阶段生成的请求及独立参考目录
      --actual <ACTUAL>  设备实际输出目录，包含运行和释放记录
  -h, --help  显示帮助
```

## `specferry manage artifacts opt`

```text
离线准备和检查 NP101 的 OPT-350M 权重、请求及图
用法 specferry manage artifacts opt <COMMAND>
子命令
  export-weights       从本地检查点导出 FP16 权重包或只查元数据
  verify-weights       核对 OPT 权重来源、索引、形状和共享词表权重
  prepare              按检查点的生成规则准备常驻或图执行器的请求
  conversation         准备 EP 的 C256 三轮对话和独立 CPU 参考
  reference            对比 OPT 的缓存推理和前缀重算，保留 CPU 中间值
  prepare-components   生成解码层、强制输入、嵌入或合成选词测试的输入和参考
  evaluate-components  对比受监护的 OPT 组件输出和独立 CPU 参考
  export-graphs        导出固定形状的 OPT ONNX 图，可选编译为设备二进制图（NBG）
  package              核对 OPT 编译结果，仅发布运行所需的图和清单
  verify-package       按本地权重及 SDK 文件核对 OPT 运行包
选项
  -h, --help  显示帮助
```

## `specferry manage artifacts opt export-weights`

```text
从本地检查点导出 FP16 权重包或只查元数据
用法 specferry manage artifacts opt export-weights [OPTIONS] --model <MODEL>
选项
      --model <MODEL>  含原始配置、分词器及权重的本地检查点目录
      --output <OUTPUT>  新权重目录，检查模式不发布文件
      --capacity <CAPACITY>  上下文容量，单位为 token  [默认 512]
      --inspect  只检查源文件元数据，不读张量内容或发布权重包
  -h, --help  显示帮助
```

## `specferry manage artifacts opt verify-weights`

```text
核对 OPT 权重来源、索引、形状和共享词表权重
用法 specferry manage artifacts opt verify-weights --deployment <DEPLOYMENT>
选项
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
  -h, --help  显示帮助
```

## `specferry manage artifacts opt prepare`

```text
按检查点的生成规则准备常驻或图执行器的请求
用法 specferry manage artifacts opt prepare [OPTIONS] --model <MODEL> --deployment <DEPLOYMENT> --output <OUTPUT>
选项
      --model <MODEL>  含原始配置、分词器及权重的本地检查点目录
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --output <OUTPUT>  发布输入和请求配置的新目录
      --capacity <CAPACITY>  上下文容量，单位为 token  [默认 512]
      --layers <LAYERS>  仅取前 N 层用于诊断，完整模型有 24 层
      --prompt <PROMPT>  一条纯文本提示，由检查点的分词器插入起始符 BOS
      --prompt-tokens <PROMPT_TOKENS>  只取编码后提示的前 N 个 token，计入 BOS
      --requests <REQUESTS>  已分词的请求文件，每行一组 ID，须包含所需的特殊 token
      --graph-options <GRAPH_OPTIONS>  启用图执行器，读取此 JSON 文件中的选项
      --cpu-reference  用 CPU 独立计算贪心输出及所需状态快照
      --cache-dtype <CACHE_DTYPE>  整模原生 KV 精度，可选 F16 或 F32
      --reference <REFERENCE>  导入格式版本 2 的参考 JSON 及配套快照
      --expected <EXPECTED>  逐行给出预期输出 ID，须和独立参考完全一致
      --max-new-tokens <MAX_NEW_TOKENS>  单次请求的最大生成 token 数
      --warmups <WARMUPS>  正式测量前的预热次数
      --repeats <REPEATS>  请求的正式测量次数
      --sample  在常驻执行器上显式启用未过滤的多项分布采样
      --seed <SEED>  常驻执行器的采样随机种子
  -h, --help  显示帮助
```

## `specferry manage artifacts opt conversation`

```text
准备 EP 的 C256 三轮对话和独立 CPU 参考
用法 specferry manage artifacts opt conversation [OPTIONS] --model <MODEL> --deployment <DEPLOYMENT> --package <PACKAGE> --sdk-libraries <SDK_LIBRARIES> --output <OUTPUT>
选项
      --model <MODEL>  含原始配置、分词器及权重的本地检查点目录
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --package <PACKAGE>  与请求目录共用父目录的 C256 前馈网络图包
      --sdk-libraries <SDK_LIBRARIES>  用于核对目标 SDK 身份的动态库目录
      --output <OUTPUT>  发布输入和请求配置的新目录
      --history-mode <HISTORY_MODE>  reuse 复用历史，reset 每轮重置后重算  [默认 reuse]  [可选 reuse, reset]
      --max-new-tokens <MAX_NEW_TOKENS>  每轮最多生成的 token 数，范围 1 到 16  [默认 16]
  -h, --help  显示帮助
```

## `specferry manage artifacts opt reference`

```text
对比 OPT 的缓存推理和前缀重算，保留 CPU 中间值
用法 specferry manage artifacts opt reference [OPTIONS] --deployment <DEPLOYMENT> --model <MODEL> --output <OUTPUT>
选项
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --model <MODEL>  含原始配置、分词器及权重的本地检查点目录
      --output <OUTPUT>  保存 CPU 参考、状态快照和诊断结果的新目录
      --prompt <PROMPT>  可重复指定自选文本，替换默认的三条 CPU 测试提示
      --max-new-tokens <MAX_NEW_TOKENS>  单次请求的最大生成 token 数  [默认 20]
  -h, --help  显示帮助
```

## `specferry manage artifacts opt prepare-components`

```text
生成解码层、强制输入、嵌入或合成选词测试的输入和参考
用法 specferry manage artifacts opt prepare-components [OPTIONS] --output <OUTPUT>
选项
      --mode <MODE>  依次可选解码层片段、强制输入整模、真实嵌入与输出、合成共享权重选词  [默认 decoder]  [可选 decoder, teacher, io, selection]
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --reference <REFERENCE>  含 trace/manifest.json 和 reference.json 的参考目录
      --tokens <TOKENS>  单行强制输入 ID 文件，替换默认重复序列，与 --steps 互斥
      --output <OUTPUT>  写入组件检查输入和参考结果的新目录
      --first-layer <FIRST_LAYER>  检查的起始层编号，从 0 开始  [默认 0]
      --layers <LAYERS>  从起始层连续检查的层数
      --steps <STEPS>  按默认序列执行的步数
      --capacity <CAPACITY>  上下文容量，单位为 token
      --prompt <PROMPT>  参考目录中的提示编号，从 0 开始  [默认 0]
  -h, --help  显示帮助
```

## `specferry manage artifacts opt evaluate-components`

```text
对比受监护的 OPT 组件输出和独立 CPU 参考
用法 specferry manage artifacts opt evaluate-components --fixture <FIXTURE> --actual <ACTUAL> --evidence <EVIDENCE> --output <OUTPUT>
选项
      --fixture <FIXTURE>  prepare-components 生成的输入和参考目录
      --actual <ACTUAL>  本次组件检查的实际输出目录
      --evidence <EVIDENCE>  此次运行的进程监护证据文件
      --output <OUTPUT>  写入数值比较结果的新文件，失败也保留报告
  -h, --help  显示帮助
```

## `specferry manage artifacts opt export-graphs`

```text
导出固定形状的 OPT ONNX 图，可选编译为设备二进制图（NBG）
用法 specferry manage artifacts opt export-graphs [OPTIONS] --deployment <DEPLOYMENT> --scope <SCOPE> --capacity <CAPACITY>
选项
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --output <OUTPUT>  新的导出目录，转换失败时保留日志
      --validate-only  只在内存中构建并核对 ONNX 图，不保存或调用厂商工具
      --scope <SCOPE>  导出整图、各解码层，或前馈网络末段及选定的附加图  [可选 fullgraph, decoders, ffn-finish]
      --capacity <CAPACITY>  上下文容量，单位为 token
      --kv-update <KV_UPDATE>  scatter、select 或 narrow-select。仅 narrow-select 单独输出当前 KV 槽  [默认 scatter]
      --cache-dtype <CACHE_DTYPE>  整模原生 KV 精度，可选 F16 或 F32  [默认 F32]
      --prefill  除 M1 解码图外，另导出按 16 行对齐的预填充图
      --ordinary-layers <ORDINARY_LAYERS>  整图 M16 预填充中单独构建前馈网络的前 N 层
      --projections  导出前馈末段时包含 QKV 和输出投影图
      --head  导出前馈末段时包含与嵌入共享权重的词表头
      --rootfs <ROOTFS>  指定厂商根文件系统后隔离编译 NBG，省略时只导出 ONNX
      --jobs <JOBS>  并发执行的厂商转换进程数上限
      --sdk-libraries <SDK_LIBRARIES>  用于核对目标 SDK 身份的动态库目录
      --target <TARGET>  用于编译 NBG 的 NP101 SDK 目标  [可选 np101-ep, np101-soc]
  -h, --help  显示帮助
```

## `specferry manage artifacts opt package`

```text
核对 OPT 编译结果，仅发布运行所需的图和清单
用法 specferry manage artifacts opt package --deployment <DEPLOYMENT> --exports <EXPORTS> --output <OUTPUT> --sdk-libraries <SDK_LIBRARIES>
选项
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --exports <EXPORTS>  包含编译结果和导出元数据的目录
      --output <OUTPUT>  发布核对过的图包的新目录
      --sdk-libraries <SDK_LIBRARIES>  用于核对目标 SDK 身份的动态库目录
  -h, --help  显示帮助
```

## `specferry manage artifacts opt verify-package`

```text
按本地权重及 SDK 文件核对 OPT 运行包
用法 specferry manage artifacts opt verify-package --deployment <DEPLOYMENT> --package <PACKAGE> --sdk-libraries <SDK_LIBRARIES>
选项
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --package <PACKAGE>  待核对的运行图包目录
      --sdk-libraries <SDK_LIBRARIES>  用于核对目标 SDK 身份的动态库目录
  -h, --help  显示帮助
```

## `specferry manage artifacts qwen`

```text
离线准备和检查 NP101 的 Qwen3.5-0.8B 文本模型
用法 specferry manage artifacts qwen <COMMAND>
子命令
  export-weights  检查或导出 Qwen 文本权重并估算内存
  verify-weights  核对 Qwen 文本张量清单、轴顺序和精度规则
  prepare         套用单轮聊天模板并确定贪心生成规则，可生成 CPU 参考
  reference       对比逐行和分块 CPU 参考，保留第 0、3 层诊断数据
  export-graphs   导出单步或分块 ONNX 图，可选编译并检查整组 NBG
  import-prefill  核对权重来源和 VPMN 描述符，导入 M16 预填充图
  package         按请求组合单步图、前馈图和可选预填充图
  verify-package  离线核对完整 Qwen 图包、请求和 CPU 参考，不加载 SDK
选项
  -h, --help  显示帮助
```

## `specferry manage artifacts qwen export-weights`

```text
检查或导出 Qwen 文本权重并估算内存
用法 specferry manage artifacts qwen export-weights [OPTIONS] --model <MODEL> --output <OUTPUT>
选项
      --model <MODEL>  含原始配置、分词器及权重的本地检查点目录
      --output <OUTPUT>  新权重目录，检查模式不发布文件
      --inspect  只检查源文件元数据，不读张量内容或发布权重包
      --capacity <CAPACITY>  仅用于估算内存的容量，实际请求另选支持的容量  [默认 512]
      --pool-bytes <POOL_BYTES>  已知设备内存池大小（字节），不代表当前空闲量
      --sdk-overhead-bytes <SDK_OVERHEAD_BYTES>  预计 SDK 副本和打包所占的字节数
      --workspace-bytes <WORKSPACE_BYTES>  预计工作区和激活张量所占的字节数
      --estimate-second-layout  估算时另计一份嵌入布局，导出结果仍与输出头共享权重
  -h, --help  显示帮助
```

## `specferry manage artifacts qwen verify-weights`

```text
核对 Qwen 文本张量清单、轴顺序和精度规则
用法 specferry manage artifacts qwen verify-weights --deployment <DEPLOYMENT>
选项同 specferry manage artifacts opt verify-weights
```

## `specferry manage artifacts qwen prepare`

```text
套用单轮聊天模板并确定贪心生成规则，可生成 CPU 参考
用法 specferry manage artifacts qwen prepare [OPTIONS] --model <MODEL> --deployment <DEPLOYMENT> --output <OUTPUT> --prompt <PROMPT>
选项
      --model <MODEL>  含原始配置、分词器及权重的本地检查点目录
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --output <OUTPUT>  发布输入和请求配置的新目录
      --prompt <PROMPT>  单轮用户消息，模板关闭思考模式
      --capacity <CAPACITY>  上下文容量，单位为 token  [默认 128]
      --max-new-tokens <MAX_NEW_TOKENS>  单次请求的最大生成 token 数  [默认 16]
      --repeats <REPEATS>  请求的正式测量次数  [默认 1]
      --target <TARGET>  NP101 执行平台  [默认 soc]  [可选 soc, ep]
      --options <OPTIONS>  含 SoC 准备选项或 EP 执行选项的 JSON 文件
      --reference  生成独立 CPU 输出和隐藏、递推及键值缓存快照
  -h, --help  显示帮助
```

## `specferry manage artifacts qwen reference`

```text
对比逐行和分块 CPU 参考，保留第 0、3 层诊断数据
用法 specferry manage artifacts qwen reference [OPTIONS] --model <MODEL> --deployment <DEPLOYMENT> --output <OUTPUT>
选项
      --model <MODEL>  含原始配置、分词器及权重的本地检查点目录
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --output <OUTPUT>  保存 CPU 参考、状态快照和诊断结果的新目录
      --rows <ROWS>  逐行与分块比较的最大行数，依次检查不超过此值的 1、2、4、8 行  [默认 8]
      --jobs <JOBS>  此 CPU 诊断的最大并行任务数
  -h, --help  显示帮助
```

## `specferry manage artifacts qwen export-graphs`

```text
导出单步或分块 ONNX 图，可选编译并检查整组 NBG
用法 specferry manage artifacts qwen export-graphs [OPTIONS] --deployment <DEPLOYMENT> --output <OUTPUT>
选项
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --output <OUTPUT>  新的导出目录，转换失败时保留日志
      --rootfs <ROOTFS>  指定厂商根文件系统后隔离编译 NBG，省略时只导出 ONNX
      --sdk-dir <SDK_DIR>  用于核对目标 SDK 身份的动态库目录
      --target <TARGET>  NP101 执行平台  [默认 soc]  [可选 soc, ep]
      --capacity <CAPACITY>  上下文容量，单位为 token  [默认 128]
      --part <PART>  选择混合层或前馈网络  [默认 mixer]  [可选 mixer, feed-forward]
      --batch-tokens <BATCH_TOKENS>  图一次处理的 token 数，1 表示单步  [默认 1]
      --layer <LAYER>  仅导出指定层做诊断，从 0 编号，默认第 0 层
      --all-layers  导出所选图组适用的全部层
      --outer-product <OUTER_PRODUCT>  DeltaNet 外积实现，SoC 和分块预填充须用 multiply  [可选 matmul, multiply]
      --fuse-input-norm  在 EP 单步混合图中合入输入归一化。SoC 和预填充图始终合入
      --joint-state-reads  键和查询共用一次递推状态读取，分块预填充必须启用
      --reuse-first-layer <REUSE_FIRST_LAYER>  复用已验证的单步混合图包中的第 0 层
      --package-output <PACKAGE_OUTPUT>  在构建目录外发布核对过的完整 NBG 图组
      --jobs <JOBS>  并发执行的厂商转换进程数上限
  -h, --help  显示帮助
```

## `specferry manage artifacts qwen import-prefill`

```text
核对权重来源和 VPMN 描述符，导入 M16 预填充图
用法 specferry manage artifacts qwen import-prefill --source <SOURCE> --deployment <DEPLOYMENT> --package <PACKAGE> --output <OUTPUT>
选项
      --source <SOURCE>  标明权重来源、含 mixers.json 的 VPMN 1.17 预填充包
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --package <PACKAGE>  有匹配 SDK 记录的单步图包
      --output <OUTPUT>  发布核对过的图包的新目录
  -h, --help  显示帮助
```

## `specferry manage artifacts qwen package`

```text
按请求组合单步图、前馈图和可选预填充图
用法 specferry manage artifacts qwen package [OPTIONS] --deployment <DEPLOYMENT> --request <REQUEST> --mixers <MIXERS> --feed-forward <FEED_FORWARD> --output <OUTPUT>
选项
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --request <REQUEST>  含独立参考 ID 和状态快照的请求目录
      --mixers <MIXERS>  DeltaNet 单步混合图包目录
      --feed-forward <FEED_FORWARD>  配套的前馈网络图包目录
      --prefill <PREFILL>  单独导出的预填充混合图包，分块 DeltaNet 必填
      --output <OUTPUT>  发布核对过的图包的新目录
      --target <TARGET>  NP101 执行平台  [默认 soc]  [可选 soc, ep]
  -h, --help  显示帮助
```

## `specferry manage artifacts qwen verify-package`

```text
离线核对完整 Qwen 图包、请求和 CPU 参考，不加载 SDK
用法 specferry manage artifacts qwen verify-package [OPTIONS] --deployment <DEPLOYMENT> --package <PACKAGE> --request <REQUEST>
选项
      --deployment <DEPLOYMENT>  由 export-weights 发布的权重目录
      --package <PACKAGE>  待核对的运行图包目录
      --request <REQUEST>  含独立参考 ID 和状态快照的请求目录
      --target <TARGET>  NP101 执行平台  [默认 soc]  [可选 soc, ep]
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
      --output <OUTPUT>  保存嵌入和旋转位置表的新目录
      --capacity <CAPACITY>  编译时的上下文容量  [默认 128]
      --reuse-assets <REUSE_ASSETS>  复用已验证的 assets.json，只生成新容量的旋转位置表和元数据
  -h, --help  显示帮助
```

## `specferry manage artifacts bundle`

```text
用准备配置、权重和请求离线组装 NP101 SoC 部署包
用法 specferry manage artifacts bundle --config <CONFIG> --output <OUTPUT>
选项
      --config <CONFIG>  准备配置 JSON，其中的相对路径以配置文件所在目录为准
      --output <OUTPUT>  SoC 部署包的新目录，不覆盖既有包
  -h, --help  显示帮助
```

## `specferry manage artifacts check-preparation`

```text
离线检查 NP101 SoC 准备配置和执行选项
用法 specferry manage artifacts check-preparation [OPTIONS]
选项
      --config <CONFIG>  准备配置 JSON，省略则从标准输入读取
  -h, --help  显示帮助
```

## `specferry manage artifacts verify-weights`

```text
单次读取核验 NP101 权重包、张量、行块和原生索引
用法 specferry manage artifacts verify-weights --directory <DIRECTORY>
选项
      --directory <DIRECTORY>  含部署清单、权重和索引的目录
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
      --capacity <CAPACITY>  编译时的上下文容量  [默认 128]
      --precision <PRECISION>  解码器编译精度  [默认 w4a16]  [可选 w4a16, w6a16, w8a16]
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
      --capacity <CAPACITY>  编译时的上下文容量  [默认 128]
      --precision <PRECISION>  解码器编译精度  [默认 w4a16]  [可选 w4a16, w6a16, w8a16]
      --packed  合并端口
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
      --packed  合并端口
      --prefill-only  有宽图的层不再保留 M1，只允许预测一个 token
      --resident  按受监护的常驻方案检查 M128 与 M1，须另外检查设备余量
      --split-heads <SPLIT_HEADS>  按顺序导出的八份词表切片目录
      --pair-precision <PAIR_PRECISION>  启用 M128 和 M1 共用权重，指定编译精度  [可选 w4a16, w6a16, w8a16]
      --capacity <CAPACITY>  编译时的上下文容量  [默认 512]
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
      --capacity <CAPACITY>  新上下文容量，可选 512、1024 或 2048  [默认 512]
  -h, --help  显示帮助
```

## `specferry manage artifacts pack-session`

```text
打包本地 C2048 M128 导出或指定厂商的 RK1828 Session
用法 specferry manage artifacts pack-session [OPTIONS] --tables <TABLES> --output <OUTPUT>
选项
      --tables <TABLES>  本地导出的嵌入表目录，选 --vendor 时指定含全部原件的平铺目录
      --vendor <VENDOR>  厂商包类型，与 --model 和 --tail 互斥。Firefly 12B 仍禁止上板  [可选 firefly-e4b, firefly-12b, rknnai-9b]
      --model <MODEL>  本地首段或单段模型，同目录需有配套 .weight 和 .safetensors
      --output <OUTPUT>  新包目录
      --tail <TAIL>  本地分段 Gemma4-E4B 或 Qwen3.5-9B 的第二段模型
  -h, --help  显示帮助
```

## `specferry manage artifacts pack-gemma`

```text
打包 Gemma4-12B 的两段 W4 或三段模型，或按顺序打包 Gemma4-14B-A4B 的四段 W6
用法 specferry manage artifacts pack-gemma [OPTIONS] --embedding <EMBEDDING> --front <FRONT> --tail <TAIL> --output <OUTPUT>
选项
      --embedding <EMBEDDING>  与各段匹配的嵌入表文件
      --front <FRONT>  第 0 段编译模型文件
      --tail <TAIL>  最后一段编译模型文件
      --output <OUTPUT>  新包目录
      --precision <PRECISION>  编译记录中的解码器精度，三段时必填  [可选 w4a16, w6a16, w8a16]
      --middle <MIDDLE>...  12B 的一个中间模型，或 14B W6 C2048 按顺序排列的两个中间模型
      --capacity <CAPACITY>  两段 W4 选 1024 或 2048，其余配置须为 2048  [默认 1024]  [可选 1024, 2048]
  -h, --help  显示帮助
```

## `specferry manage workloads`

```text
查看登记负载或在使用设备前批量检查输入 ID
用法 specferry manage workloads [OPTIONS]
选项
      --name <NAME>  按登记的负载名筛选
      --target <TARGETS>  目标名，可重复或逗号分隔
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
      --name <NAME>  指定要查询、登记或修改的队列
      --paths  按队列名列出运行目录、日志和已有报告，只读
      --log  按外部队列名查看控制器日志，单项日志用 manage jobs --log
      --errors  各日志末尾只保留错误
      --tail <TAIL>  取日志末尾 N 行，最多读取 64 KiB
      --type <KIND>  按编译或测试队列筛选  [可选 compile, bench]
      --state <STATES>  只读筛选队列状态，逗号分隔，如 running,in-progress  [可选 idle, paused, pending, running, blocked, safety-stop, planned, in-progress, done, partial, unverified, released-unverified, unknown]
      --observe <OBSERVE>  登记已有 RK1828 运行，只读查询进度，不调度
      --pause  暂停该队列的后续调度，不终止运行中的任务
      --resume  恢复调度资格，不解除安全停机
      --recover  调度器空闲时核对已验证的远端发布，重排依赖已成功的跳过项，不启动执行进程或解除停机
      --run  调度所有未暂停队列中的待执行任务
      --compile-slots <COMPILE_SLOTS>  仅覆盖本次并行编译数，仍查远端资源
      --background  与 --run 配合，在后台服务中调度待执行任务
      --if-version <IF_VERSION>  仅在调度状态版本与指定值相同时修改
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
      --batch <BATCH>  按提交批次筛选
      --tag <TAG>  按任务标签筛选
      --target <TARGET>  按执行目标筛选任务
      --running  只列出正在执行的任务
      --failed  包括 failed、invalid 和 safety-stop 三种状态
      --today  仅今天创建的任务（UTC）
      --latest  多队列查询时每个队列取最后一条匹配任务
      --log  查看持久保存的尝试记录
      --errors  各日志末尾只保留错误
      --tail <TAIL>  取日志末尾 N 行，最多读取 64 KiB
      --status  检查 --location 下记录的控制器或设备恢复状态
      --check-remote  显式查询远端最近一次编译，不重新提交
      --move-before <MOVE_BEFORE>  移到同队列指定待执行任务之前
      --move-after <MOVE_AFTER>  移到同队列指定待执行任务之后
      --move-to <MOVE_TO>  移到待执行队列中的指定位置，从 1 开始
      --move-to-end  移到待执行队列末尾
      --cancel  取消尚未执行的任务
      --retry  为失败任务追加一次尝试，安全停机不重试
      --if-version <IF_VERSION>  仅在调度状态版本与指定值相同时修改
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
      --execution <EXECUTION>  执行状态，省略时未知  [可选 completed, failed, skipped, stopped, unknown]
      --numerics <NUMERICS>  数值检查结论，省略时未知  [可选 passed, mismatch, not-applicable, unknown]
      --release <RELEASE>  报告声明的释放状态，不能代替监护记录  [可选 verified, failed, not-applicable, unknown]
      --dry-run  校验格式与输出位置，不写文件
  -h, --help  显示帮助
```

## `specferry manage workspace`

```text
检查工作区或任务文件、格式化源码或运行离线测试
用法 specferry manage workspace [OPTIONS]
选项
      --of-job <JOB>  按任务名或 ID 选择要检查的任务  [别名 --job]
      --test  离线测试执行器，默认 Release。CLI 测试用 cmake --build --preset test-cli
      --debug  仅本次离线测试使用 Debug
      --filter <FILTER>  按测试名子串筛选本机离线测试，零匹配报错
      --check-format  只检查格式和行宽，不改文件
      --format <PATH>...  选取仓库内的源码文件或目录进行格式化
      --check  只检查所选源码，不写入修改
      --target <TARGET>  选择离线测试的单个目标
      --dry-run  预览测试或格式化命令，不执行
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

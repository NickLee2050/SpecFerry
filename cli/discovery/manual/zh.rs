// Keep user-facing manuals in Chinese. Runtime help and diagnostics stay in English.
pub(super) fn summary(path: &str) -> &'static str {
  match path {
    "specferry" => "编译、测试和分析推理任务",
    "specferry compile" => "为一个或多个目标编译",
    "specferry compile model" => "导出整模、指定层或组件",
    "specferry compile operator" => "用受信任的导出器编译独立算子",
    "specferry compile program" => "构建执行器或最小编译测试",
    "specferry bench" => "预览或执行有监护的测试",
    "specferry bench np101" => "执行受监护的 EP 测试或管理 SoC 部署、运行和恢复",
    "specferry bench np101 check" => {
      "在 EP 上执行一项限时检查。每个子命令都要指定 --output，可先用 --prepare-only 预览"
    }
    "specferry bench np101 check lookup" => "核对按索引读取的嵌入向量",
    "specferry bench np101 check projection" => "检查线性投影或映射回读",
    "specferry bench np101 check fp16-preservation" => "检查运算后 FP16 值的保留情况",
    "specferry bench np101 check sampling" => "检查多项分布采样的输出范围和频率",
    "specferry bench np101 check kv" => "检查键值缓存的读写",
    "specferry bench np101 check cache-append" => "检查向缓存追加数据的结果",
    "specferry bench np101 check memory" => "检查设备内存分配和释放",
    "specferry bench np101 check opt" => "用独立参考检查 OPT 解码层、整模、输入输出或选词",
    "specferry bench np101 check compiled-graph" => "用固定输入和预期输出检查编译图",
    "specferry bench np101 check compiled-model" => {
      "检查 OPT C64 整模的公开端口，用 17 个输入 token 验证 16 个生成 token 和末层状态"
    }
    "specferry bench np101 ep" => "核对已准备的生成请求并在 EP 监护下执行",
    "specferry bench np101 deploy" => "部署或重新核对 NP101 SoC 包，不运行模型",
    "specferry bench np101 run" => "在 NP101 SoC 上提交一次限时运行并收集证据",
    "specferry bench np101 collect" => "继续收集既有 SoC 运行的结果，不重复提交",
    "specferry bench np101 watchdog" => "检查 SoC 看门狗，或按恢复条件尝试一次复位",
    "specferry bench model" => "测试模型、选定部分或已登记产物",
    "specferry bench operator" => "测试已登记的独立算子",
    "specferry bench program" => "测试已登记程序",
    "specferry bench requests" => "按 TSV 或 TOML 计划预览分组，在监护下执行",
    "specferry analyze" => "离线检查定义、测量结果与数值证据",
    "specferry analyze model" => "查看模型结构及生命周期",
    "specferry analyze operator" => "查看已登记算子",
    "specferry analyze codebase" => "统计源码文件和物理行数，可比较工作区与 Git 版本",
    "specferry analyze compilation" => "按核查看编译证据目录中的静态内存估计",
    "specferry analyze performance" => "读历史记录、回放时间和主机跟踪，比较匹配的请求",
    "specferry analyze output" => "查看 token ID 和精度，或比较原始张量与快照",
    "specferry analyze coverage" => "汇总请求覆盖，或核对局部、扩大、整模三级验证证据",
    "specferry analyze runs" => "列出已归档来源和任务名",
    "specferry analyze context" => "汇总覆盖情况及已知恢复限制",
    "specferry analyze parity" => "从 --location 中已释放的任务重算实现差异和时间",
    "specferry analyze ledger" => "根据已释放的 RK1828 运行和已验证样本更新候选台账",
    "specferry analyze measurements" => "汇总生成记录，支持 JSON、数组或含 measured.*.json 的目录",
    "specferry analyze budget" => "按无跟踪的完整实测估计自然 Decode，不启动请求",
    "specferry analyze grouping" => "用已释放队列模拟本地 Gemma Session 独立启动的合组",
    "specferry analyze impact" => "建议复测范围，未知改动覆盖所有活跃用例",
    "specferry manage" => "查看及管理环境、部署、负载和队列",
    "specferry manage env" => "初始化、查看和检查编译主机、目标与运行设备",
    "specferry manage models" => "查看定义或修改模型在本机的可用性，保留数据",
    "specferry manage artifacts" => "列出、获取、暂存或验证部署包，不打开设备",
    "specferry manage artifacts check-preparation" => "离线检查 NP101 SoC 准备配置和执行选项",
    "specferry manage artifacts download" => "下载指定修订的 OPT-350M 检查点，支持离线预览",
    "specferry manage artifacts evaluate" => "用独立参考核对 NP101 的生成结果、状态及释放记录",
    "specferry manage artifacts bundle" => "用准备配置、权重和请求离线组装 NP101 SoC 部署包",
    "specferry manage artifacts opt" => "离线准备和检查 NP101 的 OPT-350M 权重、请求及图",
    "specferry manage artifacts opt export-weights" => "从本地检查点导出 FP16 权重包或只查元数据",
    "specferry manage artifacts opt verify-weights" => {
      "核对 OPT 权重来源、索引、形状和共享词表权重"
    }
    "specferry manage artifacts opt prepare" => "按检查点的生成规则准备常驻或图执行器的请求",
    "specferry manage artifacts opt conversation" => "准备 EP 的 C256 三轮对话和独立 CPU 参考",
    "specferry manage artifacts opt reference" => "对比 OPT 的缓存推理和前缀重算，保留 CPU 中间值",
    "specferry manage artifacts opt prepare-components" => {
      "生成解码层、强制输入、嵌入或合成选词测试的输入和参考"
    }
    "specferry manage artifacts opt evaluate-components" => {
      "对比受监护的 OPT 组件输出和独立 CPU 参考"
    }
    "specferry manage artifacts opt export-graphs" => {
      "导出固定形状的 OPT ONNX 图，可选编译为设备二进制图（NBG）"
    }
    "specferry manage artifacts opt package" => "核对 OPT 编译结果，仅发布运行所需的图和清单",
    "specferry manage artifacts opt verify-package" => "按本地权重及 SDK 文件核对 OPT 运行包",
    "specferry manage artifacts qwen" => "离线准备和检查 NP101 的 Qwen3.5-0.8B 文本模型",
    "specferry manage artifacts qwen export-weights" => "检查或导出 Qwen 文本权重并估算内存",
    "specferry manage artifacts qwen verify-weights" => "核对 Qwen 文本张量清单、轴顺序和精度规则",
    "specferry manage artifacts qwen prepare" => {
      "套用单轮聊天模板并确定贪心生成规则，可生成 CPU 参考"
    }
    "specferry manage artifacts qwen reference" => {
      "对比逐行和分块 CPU 参考，保留第 0、3 层诊断数据"
    }
    "specferry manage artifacts qwen export-graphs" => {
      "导出单步或分块 ONNX 图，可选编译并检查整组 NBG"
    }
    "specferry manage artifacts qwen import-prefill" => {
      "核对权重来源和 VPMN 描述符，导入 M16 预填充图"
    }
    "specferry manage artifacts qwen package" => "按请求组合单步图、前馈图和可选预填充图",
    "specferry manage artifacts qwen verify-package" => {
      "离线核对完整 Qwen 图包、请求和 CPU 参考，不加载 SDK"
    }
    "specferry manage artifacts verify-weights" => {
      "单次读取核验 NP101 权重包、张量、行块和原生索引"
    }
    "specferry manage artifacts pack-graphs" => {
      "打包本地 RK1828 单核图，用于 Qwen3.5 或 Gemma4 四卡 M1"
    }
    "specferry manage artifacts pack-12b-bank" => {
      "组合 Gemma4-12B 的 M64 或 M128 宽图，支持 M128 与 M1 共享权重"
    }
    "specferry manage artifacts pack-e4b-bank" => {
      "打包 Gemma4-E4B 图组，可核对 M1 和 M128 一起常驻时的预算"
    }
    "specferry manage artifacts rk1828" => "读取 JSON 请求，处理 RK1828 的 ONNX 图、导出与参考检查",
    "specferry manage artifacts pack-qwen4-inputs" => "核验分片、复制嵌入并组合旋转位置表",
    "specferry manage artifacts pack-qwen4" => "打包 Qwen4-9B-A3B C128 四卡通用图",
    "specferry manage artifacts patch-qwen4" => {
      "生成 Qwen4 扩容补丁，含替换文件及完整目标包清单，须配合原包使用"
    }
    "specferry manage artifacts pack-session" => {
      "打包本地 C2048 M128 导出或指定厂商的 RK1828 Session"
    }
    "specferry manage artifacts pack-gemma" => {
      "打包 Gemma4-12B 的两段 W4 或三段模型，或按顺序打包 Gemma4-14B-A4B 的四段 W6"
    }
    "specferry manage workloads" => "查看登记负载或在使用设备前批量检查输入 ID",
    "specferry manage queues" => "查看、暂停、恢复队列或调度符合条件的任务",
    "specferry manage jobs" => "查看证据、调整任务顺序或为运行中的任务选择下一项",
    "specferry manage reports" => "校验并写入独立实验报告，不修改队列和设备释放标记",
    "specferry manage workspace" => "检查工作区或任务文件、格式化源码或运行离线测试",
    "specferry help" => "离线查看主题、命令、示例和指定命令路径",
    _ => "",
  }
}

fn artifact(action: &str, flag: &str) -> Option<&'static str> {
  Some(match (action, flag) {
    ("download", "output") => "模型存储根目录，按所有者和模型名分层",
    ("download", "dry-run") => "显示已固定的仓库、修订和目的地，不访问网络",
    ("download", "workers") => "下载并行数，范围 1 到 80",
    ("download", "http-only") => "禁用 Xet 传输，改用直接 HTTPS",
    ("bundle", "config") => "准备配置 JSON，其中的相对路径以配置文件所在目录为准",
    ("bundle", "output") => "SoC 部署包的新目录，不覆盖既有包",
    ("evaluate", "family") => "实测请求的模型系列",
    ("evaluate", "actual") => "设备实际输出目录，包含运行和释放记录",
    ("evaluate", "target") => "产生实测数据的 NP101 平台",
    ("evaluate", "request") => "准备阶段生成的请求及独立参考目录",
    ("opt prepare", "prompt") => "一条纯文本提示，由检查点的分词器插入起始符 BOS",
    ("opt prepare", "prompt-tokens") => "只取编码后提示的前 N 个 token，计入 BOS",
    ("opt prepare", "requests") => "已分词的请求文件，每行一组 ID，须包含所需的特殊 token",
    ("opt prepare", "layers") => "仅取前 N 层用于诊断，完整模型有 24 层",
    ("opt prepare", "graph-options") => "启用图执行器，读取此 JSON 文件中的选项",
    ("opt prepare", "cpu-reference") => "用 CPU 独立计算贪心输出及所需状态快照",
    ("opt prepare", "reference") => "导入格式版本 2 的参考 JSON 及配套快照",
    ("opt prepare", "expected") => "逐行给出预期输出 ID，须和独立参考完全一致",
    ("opt prepare", "warmups") => "正式测量前的预热次数",
    ("opt prepare", "sample") => "在常驻执行器上显式启用未过滤的多项分布采样",
    ("opt prepare", "seed") => "常驻执行器的采样随机种子",
    ("opt conversation", "package") => "与请求目录共用父目录的 C256 前馈网络图包",
    ("opt conversation", "history-mode") => "reuse 复用历史，reset 每轮重置后重算",
    ("opt conversation", "max-new-tokens") => "每轮最多生成的 token 数，范围 1 到 16",
    ("opt reference", "prompt") => "可重复指定自选文本，替换默认的三条 CPU 测试提示",
    ("opt prepare-components", "mode") => {
      "依次可选解码层片段、强制输入整模、真实嵌入与输出、合成共享权重选词"
    }
    ("opt prepare-components", "tokens") => {
      "单行强制输入 ID 文件，替换默认重复序列，与 --steps 互斥"
    }
    ("opt prepare-components", "reference") => {
      "含 trace/manifest.json 和 reference.json 的参考目录"
    }
    ("opt prepare-components", "first-layer") => "检查的起始层编号，从 0 开始",
    ("opt prepare-components", "layers") => "从起始层连续检查的层数",
    ("opt prepare-components", "steps") => "按默认序列执行的步数",
    ("opt prepare-components", "prompt") => "参考目录中的提示编号，从 0 开始",
    ("opt evaluate-components", "fixture") => "prepare-components 生成的输入和参考目录",
    ("opt evaluate-components", "actual") => "本次组件检查的实际输出目录",
    ("opt evaluate-components", "evidence") => "此次运行的进程监护证据文件",
    ("opt evaluate-components", "output") => "写入数值比较结果的新文件，失败也保留报告",
    ("opt export-graphs", "validate-only") => "只在内存中构建并核对 ONNX 图，不保存或调用厂商工具",
    ("opt export-graphs", "scope") => "导出整图、各解码层，或前馈网络末段及选定的附加图",
    ("opt export-graphs", "kv-update") => {
      "scatter、select 或 narrow-select。仅 narrow-select 单独输出当前 KV 槽"
    }
    ("opt export-graphs", "prefill") => "除 M1 解码图外，另导出按 16 行对齐的预填充图",
    ("opt export-graphs", "ordinary-layers") => "整图 M16 预填充中单独构建前馈网络的前 N 层",
    ("opt export-graphs", "projections") => "导出前馈末段时包含 QKV 和输出投影图",
    ("opt export-graphs", "head") => "导出前馈末段时包含与嵌入共享权重的词表头",
    ("opt export-graphs", "target") => "用于编译 NBG 的 NP101 SDK 目标",
    ("opt package", "exports") => "包含编译结果和导出元数据的目录",
    ("qwen export-weights", "capacity") => "仅用于估算内存的容量，实际请求另选支持的容量",
    ("qwen export-weights", "pool-bytes") => "已知设备内存池大小（字节），不代表当前空闲量",
    ("qwen export-weights", "sdk-overhead-bytes") => "预计 SDK 副本和打包所占的字节数",
    ("qwen export-weights", "workspace-bytes") => "预计工作区和激活张量所占的字节数",
    ("qwen export-weights", "estimate-second-layout") => {
      "估算时另计一份嵌入布局，导出结果仍与输出头共享权重"
    }
    ("qwen prepare", "prompt") => "单轮用户消息，模板关闭思考模式",
    ("qwen prepare", "options") => "含 SoC 准备选项或 EP 执行选项的 JSON 文件",
    ("qwen prepare", "reference") => "生成独立 CPU 输出和隐藏、递推及键值缓存快照",
    ("qwen reference", "rows") => "逐行与分块比较的最大行数，依次检查不超过此值的 1、2、4、8 行",
    ("qwen reference", "jobs") => "此 CPU 诊断的最大并行任务数",
    ("qwen export-graphs", "part") => "选择混合层或前馈网络",
    ("qwen export-graphs", "batch-tokens") => "图一次处理的 token 数，1 表示单步",
    ("qwen export-graphs", "layer") => "仅导出指定层做诊断，从 0 编号，默认第 0 层",
    ("qwen export-graphs", "all-layers") => "导出所选图组适用的全部层",
    ("qwen export-graphs", "outer-product") => "DeltaNet 外积实现，SoC 和分块预填充须用 multiply",
    ("qwen export-graphs", "fuse-input-norm") => {
      "在 EP 单步混合图中合入输入归一化。SoC 和预填充图始终合入"
    }
    ("qwen export-graphs", "joint-state-reads") => {
      "键和查询共用一次递推状态读取，分块预填充必须启用"
    }
    ("qwen export-graphs", "reuse-first-layer") => "复用已验证的单步混合图包中的第 0 层",
    ("qwen export-graphs", "package-output") => "在构建目录外发布核对过的完整 NBG 图组",
    ("qwen import-prefill", "source") => "标明权重来源、含 mixers.json 的 VPMN 1.17 预填充包",
    ("qwen import-prefill", "package") => "有匹配 SDK 记录的单步图包",
    ("qwen package", "mixers") => "DeltaNet 单步混合图包目录",
    ("qwen package", "feed-forward") => "配套的前馈网络图包目录",
    ("qwen package", "prefill") => "单独导出的预填充混合图包，分块 DeltaNet 必填",
    ("pack-gemma", "embedding") => "与各段匹配的嵌入表文件",
    ("pack-gemma", "front") => "第 0 段编译模型文件",
    ("pack-gemma", "tail") => "最后一段编译模型文件",
    ("pack-gemma", "capacity") => "两段 W4 选 1024 或 2048，其余配置须为 2048",
    ("pack-session", "model") => "本地首段或单段模型，同目录需有配套 .weight 和 .safetensors",
    ("pack-session", "tail") => "本地分段 Gemma4-E4B 或 Qwen3.5-9B 的第二段模型",
    ("pack-qwen4-inputs", "output") => "保存嵌入和旋转位置表的新目录",
    ("opt export-graphs" | "qwen export-graphs", "output") => "新的导出目录，转换失败时保留日志",
    ("opt reference" | "qwen reference", "output") => "保存 CPU 参考、状态快照和诊断结果的新目录",
    ("opt prepare" | "opt conversation" | "qwen prepare", "output") => "发布输入和请求配置的新目录",
    ("opt export-weights" | "qwen export-weights", "output") => "新权重目录，检查模式不发布文件",
    ("opt prepare-components", "output") => "写入组件检查输入和参考结果的新目录",
    _ if action.starts_with("opt ") || action.starts_with("qwen ") => match flag {
      "model" => "含原始配置、分词器及权重的本地检查点目录",
      "deployment" => "由 export-weights 发布的权重目录",
      "package" => "待核对的运行图包目录",
      "request" => "含独立参考 ID 和状态快照的请求目录",
      "output" => "发布核对过的图包的新目录",
      "target" => "NP101 执行平台",
      "capacity" => "上下文容量，单位为 token",
      "inspect" => "只检查源文件元数据，不读张量内容或发布权重包",
      "cache-dtype" => "整模原生 KV 精度，可选 F16 或 F32",
      "max-new-tokens" => "单次请求的最大生成 token 数",
      "repeats" => "请求的正式测量次数",
      "rootfs" => "指定厂商根文件系统后隔离编译 NBG，省略时只导出 ONNX",
      "sdk-dir" | "sdk-libraries" => "用于核对目标 SDK 身份的动态库目录",
      "jobs" => "并发执行的厂商转换进程数上限",
      _ => return None,
    },
    _ => return None,
  })
}

pub(super) fn description(path: &str, flag: &str) -> &'static str {
  if path.starts_with("specferry bench np101") {
    match flag {
      "operator" => return "本次只测指定的算子或回读方式",
      "dtype" => return "采样输入类型，F16_TO_F32 表示先从 FP16 转到 FP32",
      "classes" => return "采样类别数，8 到 50272 之间的 8 的倍数",
      "samples" => return "采样次数，范围 1 到 8192",
      "fixture" if path.ends_with(" opt") => return "prepare-components 生成的输入和参考目录",
      "fixture" => return "含编译图及配套测试数据的目录",
      "repeat" => return "在同一进程中重复执行编译图 12 次",
      "deployment" if path.ends_with(" opt") => return "真实检查点的权重目录，合成选词检查不需要",
      "deployment" => return "已核对的 NP101 权重目录",
      "family" => return "请求所用的模型系列",
      "request" => return "含执行配置、生成规则和参考结果的请求目录",
      "package" => return "Qwen 的图包目录。OPT 在请求中指定相对路径，不传此项",
      "output" if path.ends_with(" collect") => return "原运行留下的结果目录，须含 session.json",
      "output" => return "保存原始输出和监护证据的新目录",
      "prepare-only" => return "只检查输入并预览运行器参数，不打开设备",
      "timeout" if path.ends_with(" run") => {
        return "就绪后整批推理时限（秒）。OPT 最多 300，Qwen 可预先指定至 600"
      }
      "timeout" => return "EP 子进程总时限（秒），范围 1 到 300",
      "prepare-timeout" => return "加载、建图、验证及预热的总时限（秒），最多 240",
      "sudo-read-only" => return "只在读取受限的系统诊断信息时使用 sudo",
      "sdk-timing" => return "逐次记录 SDK 调用时间",
      "sdk-summary" => return "按类别汇总 SDK 调用时间，与 --sdk-timing 互斥",
      "trace-driver" => return "记录驱动调用，跟踪结果仅供诊断",
      "board-power-cycled" => {
        return "已确认 EP 断电重启，仅用于恢复对照，仍须检查设备和保留的故障记录"
      }
      "numerical-diagnostic" => return "针对已记录的数值异常执行诊断，不能绕过硬件停机",
      "profiler-output" => return "保存性能分析器输出的新文件，须单独运行",
      "bundle" => return "本机已准备的 SoC 部署包目录",
      "host" => return "已配置的 SoC 连接名",
      "remote" => return "板端部署目录，省略时用本机包目录名确定",
      "verify-only" => return "复核已有部署并更新核对记录，不重新上传模型",
      "reuse-from" => return "复用同级目录中已核对的板端部署，可重复指定",
      "diagnostic-baseline" => return "与当前故障标记和部署包绑定的显式诊断授权 JSON",
      "action" => return "inspect 仅检查，reset-once 在满足恢复条件后尝试一次复位",
      "folder" => return "inspect 使用新证据目录，reset-once 使用同次检查的目录",
      _ => {}
    }
  }
  if let Some(action) = path.strip_prefix("specferry manage artifacts ") {
    if let Some(text) = artifact(action, flag) {
      return text;
    }
  }
  if path.ends_with("check-preparation") && flag == "config" {
    return "准备配置 JSON，省略则从标准输入读取";
  }
  if path.ends_with("verify-weights") && flag == "directory" {
    return "含部署清单、权重和索引的目录";
  }
  if path.ends_with("patch-qwen4") {
    match flag {
      "base" => return "已验证的 Qwen4 C128 原包，保持不变",
      "converted" => return "扩容后的十个注意力核心图及元数据目录",
      "inputs" => return "匹配的旋转位置表及输入资源清单目录",
      "capacity" => return "新上下文容量，可选 512、1024 或 2048",
      "output" => return "新补丁目录，不能直接当作完整包验证或部署",
      _ => {}
    }
  }
  if path.starts_with("specferry manage artifacts pack-") {
    match flag {
      "vendor" if path.ends_with("pack-session") => {
        return "厂商包类型，与 --model 和 --tail 互斥。Firefly 12B 仍禁止上板"
      }
      "tables" if path.ends_with("pack-session") => {
        return "本地导出的嵌入表目录，选 --vendor 时指定含全部原件的平铺目录"
      }
      "converted" => return "已编译的图、编译报告和导出元数据目录",
      "output" if path.ends_with("pack-gemma") || path.ends_with("pack-session") => {
        return "新包目录"
      }
      "output" => return "新包目录，图文件须与目标目录位于同一文件系统",
      "name" => return "与导出图和词表匹配的模型名",
      "devices" => return "按执行顺序传入四张不同的 PCIe 卡的设备标识",
      "base" if path.ends_with("pack-12b-bank") => return "已验证的同精度 C512 基础包",
      "base" if path.ends_with("pack-e4b-bank") => return "已验证的 E4B C128 基础包",
      "base" => return "已验证、同精度且容量更小的 M1 包",
      "capacity" => return "编译时的上下文容量",
      "rows" => return "图的输入行数",
      "layers" => return "选用宽图的各层编号，不重复，默认全部 48 层",
      "packed" => return "合并端口",
      "packed-producers" => return "只合并写入 KV 的层，读取共享 KV 的层保留独立端口",
      "paired-m1" => return "用此 M1 包检查与 M128 图组一起常驻时的逐核预算",
      "ple-bank" => return "在 C1024 复用已验证的 C512 M128 逐层嵌入投影",
      "prefill-only" => return "有宽图的层不再保留 M1，只允许预测一个 token",
      "resident" => return "按受监护的常驻方案检查 M128 与 M1，须另外检查设备余量",
      "split-heads" => return "按顺序导出的八份词表切片目录",
      "pair-precision" => return "启用 M128 和 M1 共用权重，指定编译精度",
      "reuse-assets" => return "复用已验证的 assets.json，只生成新容量的旋转位置表和元数据",
      "source" if path.ends_with("pack-qwen4-inputs") => return "已验证的 Qwen4-9B-A3B 检查点",
      "rotary" => return "与目标容量匹配的旋转位置表目录",
      "fixed-kv-budget" => {
        return "仅对 A4B M1 W6 C2048 或 W8 C1024 计一次固定 KV，仍须检查设备余量"
      }
      "precision" if !path.ends_with("pack-gemma") => return "解码器编译精度",
      _ => {}
    }
  }
  match (path, flag) {
    ("specferry compile program", "name") => "要构建的程序或测试组",
    ("specferry bench requests", "profile") => "选用与模型、设备、精度和容量匹配的运行配置",
    ("specferry bench requests", "mode") => "同进程合组、逐请求独立启动或比较两种方式",
    ("specferry analyze model" | "specferry manage models", "name") => "选择已登记的模型名",
    ("specferry analyze operator", "name") => "选择已登记的算子名",
    ("specferry analyze performance" | "specferry analyze coverage", "format") => {
      "以 Markdown 或终端表格显示结果"
    }
    ("specferry analyze performance", "features") => "此项仅用于 analyze coverage 的功能统计",
    ("specferry analyze coverage", "candidate" | "vary") => {
      "此项仅用于 analyze performance --view compare"
    }
    ("specferry analyze output", "view") => "查看生成 ID、误差或数值检查记录",
    ("specferry analyze output", "dtype") => "原始参考和实测张量的数据类型",
    ("specferry analyze output", "atol") => "允许的绝对误差",
    ("specferry analyze output", "rtol") => "相对参考值允许的误差比例",
    ("specferry analyze output", "bitwise") => "要求逐位相同",
    ("specferry analyze ledger", "ledger") => "作为更新起点的台账文件",
    ("specferry analyze ledger", "fixtures") => "用于核对样本和请求的一个或多个测试数据目录",
    ("specferry analyze ledger", "output") => "保存候选台账和异常记录的目录，须与队列分开",
    ("specferry analyze budget", "capacity") => "与 --prompt-tokens 配合检查总容量（token 数）",
    ("specferry manage env", "argv") => "在 --exec 后用 -- 分隔本地命令及其参数",
    ("specferry manage env", "on-compile-host") => "需要查看、配置或检查的编译主机",
    ("specferry manage env", "on-device") => "需要查看或检查的运行设备",
    ("specferry manage models", "dry-run") => "预览模型可用性变更，不写入配置",
    ("specferry manage artifacts", "name") => "按登记的产物名筛选",
    ("specferry manage artifacts", "stage") => "核对已有部署包并复制到 --output 指定的新目录",
    ("specferry manage artifacts", "verify") => "按清单核对指定包的文件集合和长度，不复制文件",
    ("specferry manage artifacts", "output") => "取回或暂存部署包的新目录",
    ("specferry manage workloads", "name") => "按登记的负载名筛选",
    ("specferry manage queues", "name") => "指定要查询、登记或修改的队列",
    ("specferry manage queues", "type") => "按编译或测试队列筛选",
    ("specferry manage queues", "pause") => "暂停该队列的后续调度，不终止运行中的任务",
    ("specferry manage queues", "background") => "与 --run 配合，在后台服务中调度待执行任务",
    ("specferry manage queues" | "specferry manage jobs", "if-version") => {
      "仅在调度状态版本与指定值相同时修改"
    }
    ("specferry manage jobs", "batch") => "按提交批次筛选",
    ("specferry manage jobs", "target") => "按执行目标筛选任务",
    ("specferry manage jobs", "tag") => "按任务标签筛选",
    ("specferry manage jobs", "running") => "只列出正在执行的任务",
    ("specferry manage jobs", "move-before") => "移到同队列指定待执行任务之前",
    ("specferry manage jobs", "move-after") => "移到同队列指定待执行任务之后",
    ("specferry manage jobs", "move-to") => "移到待执行队列中的指定位置，从 1 开始",
    ("specferry manage jobs", "move-to-end") => "移到待执行队列末尾",
    ("specferry manage jobs", "cancel") => "取消尚未执行的任务",
    ("specferry manage workspace", "target") => "选择离线测试的单个目标",
    ("specferry manage workspace", "dry-run") => "预览测试或格式化命令，不执行",
    ("specferry analyze codebase", "group-by") => "按语言、平台或模块分组，逗号分隔",
    ("specferry analyze codebase", "revision") => "分支、标签或提交，默认取当前工作区",
    ("specferry analyze codebase", "baseline") => "从指定 Git 版本到所选版本的净变化",
    ("specferry analyze codebase", "platform") => "仅统计标明指定平台或未标明平台的源码",
    ("specferry analyze codebase", "module") => "选取仓库内的目录，如 framework/models",
    ("specferry analyze runs", "name") => "精确来源 ID 或 --location 下的相对目录",
    ("specferry compile program", "debug") => "执行器改用 Debug，默认 Release",
    ("specferry manage workspace", "debug") => "仅本次离线测试使用 Debug",
    ("specferry manage workspace", "format") => "选取仓库内的源码文件或目录进行格式化",
    ("specferry manage workspace", "check") => "只检查所选源码，不写入修改",
    ("specferry manage artifacts", "deployed") => "只列已登记部署，离线检查执行配置和缺失条件",
    ("specferry manage artifacts", "with-workload") => "按指定负载检查已部署产物，不提交任务",
    ("specferry manage queues", "state") => "只读筛选队列状态，逗号分隔，如 running,in-progress",
    ("specferry manage queues", "paths") => "按队列名列出运行目录、日志和已有报告，只读",
    ("specferry manage queues", "log") => {
      "按外部队列名查看控制器日志，单项日志用 manage jobs --log"
    }
    ("specferry manage queues" | "specferry manage jobs", "tail") => {
      "取日志末尾 N 行，最多读取 64 KiB"
    }
    ("specferry manage jobs", "in-queue") => "指定工作流或观察队列，可重复或逗号分隔，多队列只读",
    ("specferry manage jobs", "all-queues") => "只读查询所有登记队列，包括外部观察队列",
    ("specferry manage jobs", "state") => "精确匹配任务状态，可重复或逗号分隔",
    ("specferry manage jobs", "summary") => "按队列统计筛选后的任务，先统计再限制行数",
    ("specferry manage jobs", "latest") => "多队列查询时每个队列取最后一条匹配任务",
    ("specferry manage jobs", "failed") => "包括 failed、invalid 和 safety-stop 三种状态",
    ("specferry manage reports", "from") => "完整实验 JSON 文件，- 表示标准输入",
    ("specferry manage reports", "output") => "已有目录，生成 NAME.experiment.json，不覆盖原文件",
    ("specferry manage reports", "name") => "实验名称，供外部队列读取时与任务名一致",
    ("specferry manage reports", "target") => "单个执行目标",
    ("specferry manage reports", "scope") => "测量范围，如 operator、prefill 或 generation",
    ("specferry manage reports", "metric") => "公共指标，例如 wall_s=0.25，可重复",
    ("specferry manage reports", "execution") => "执行状态，省略时未知",
    ("specferry manage reports", "numerics") => "数值检查结论，省略时未知",
    ("specferry manage reports", "release") => "报告声明的释放状态，不能代替监护记录",
    ("specferry manage reports", "dry-run") => "校验格式与输出位置，不写文件",
    ("specferry manage jobs", "attempt") => "正在执行的尝试号",
    ("specferry manage jobs", "decision") => "本次尝试内的选择序号",
    ("specferry manage jobs", "choose-cap") => "在可选范围内指定下一条请求的输出上限",
    ("specferry manage jobs", "skip-next") => "跳过本次待选请求",
    ("specferry manage jobs", "finish-after-current") => "在本次选择时结束整组并检查释放",
    ("specferry manage workloads", "dialogue") => "检查多轮对话脚本",
    ("specferry manage workloads", "tokenizer") => "本地分词器与固定模板目录",
    ("specferry manage workloads", "answers") => "先前各轮真实输出，每行一组 ID 或一条 JSON 记录",
    ("specferry manage workloads", "show-answers") => "显示自编问题、判据和解码后的答案",
    ("specferry manage workloads", "export-input") => "把下一轮真实输入写入新文件",
    ("specferry manage workloads", "trace-a") => "统计公开 Trace A 样本的对话长度变化",
    ("specferry manage workloads", "wildchat") => "按目标模板统计脱敏的 WildChat 多轮样本",
    ("specferry manage workloads", "decode-rate") => "用指定的首词后吞吐估算 60 秒内能完成的比例",
    ("specferry manage jobs", "name") => "稳定任务名或 ID，修改时必填",
    ("specferry help", "target") => "按执行目标筛选配置或实验",
    ("specferry manage workloads", "tokens-per-pass") => "所有请求共用一个宽度，或每行一个",
    ("specferry manage env", "dry-run") => "只显示将执行的检查和写入",
    ("specferry bench requests", "max-group") => "同一进程连续处理的最大请求数",
    ("specferry analyze grouping", "max-group") => "每个模拟进程的请求上限",
    ("specferry bench requests", "budget") => "单次启动的总预留秒数上限，含释放",
    ("specferry analyze grouping", "budget") => "每个模拟进程预留的总秒数",
    ("specferry analyze ledger", "in-queue") => "已核对的别名和队列目录，按选择顺序重复",
    ("specferry analyze output", "reference") => {
      "参考张量或快照目录，NP101 Qwen 传含 request.json、reference.json 及张量的目录"
    }
    ("specferry analyze output", "actual") => "实测张量或快照目录",
    ("specferry analyze output", "check") => "不一致就失败，显式逐位或容差检查也有此效果",
    ("specferry analyze output", "batch") => "逐行读取 JSON 张量或快照配对，路径相对清单",
    ("specferry analyze output", "threads") => "本次离线分析复用的最大线程数，默认 1",
    ("specferry analyze output", "kernel") => "自动选择或指定标量、NEON、AVX2、AVX-512 实现",
    ("specferry manage env", "check") => {
      "本机 EP 只比对内核，SoC 和 RK1828 编译链接最小程序，不运行、不保存结果"
    }
    ("specferry manage env", "retire") => "在本机停用所选目标，不改变运行中的任务",
    ("specferry manage models", "retire") => "对指定目标停用，省略目标时全部停用",
    ("specferry manage env", "restore") => "恢复本机停用的目标，遵循目录限制",
    ("specferry manage models", "restore") => "撤销本地停用，项目排除项仍有效",
    (_, "location") => "仓库、运行目录或支持的数据文件",
    (_, "compact") => "摘要及制表符分列，默认最多 10 行",
    (_, "json") => "输出单个 JSON 对象",
    (_, "verbose") => "包括全部已记录字段",
    (_, "fields") => "分析或只读查询队列、任务、产物时按字段选列，逗号分隔，保留汇总和错误",
    (_, "limit") => "筛选、汇总后限制明细行数",
    (_, "help") => "显示帮助",
    (_, "version") => "显示版本",
    (_, "name") => "目录中的名称，唯一产物能确定时可省略",
    (_, "target") => "目标名，可重复或逗号分隔",
    (_, "on-compile-host") => "指定编译主机，仅编译时使用",
    (_, "with-backend") => "指定推理后端",
    (_, "on-device") => "测试时使用的设备名，多个用逗号分隔",
    (_, "with-precision") => "指定精度组合，例如 w6a16",
    (_, "layers") => "模型层号或含两端的范围，如 0-3",
    (_, "component") => "仅选择模型中的指定组件",
    (_, "shape-mode") => "对 --tokens-per-pass 所列尺寸使用静态图或动态图",
    (_, "tokens-per-pass") => "静态每种尺寸各编一次，动态只编一次包含所有尺寸",
    (_, "cores") => "对比推理核数，与编译并行度无关",
    (_, "implementation") => "选择程序实现，仅适用于 compile program",
    (_, "with-workload") => "测试所用的已登记负载",
    (_, "mode") => "测试时合组执行、独立启动或对比两种方式",
    (_, "enable-profiling") => "测试时启用性能分析",
    (_, "plan") => "TOML 默认项，可用 [target-options.<target>] 覆盖",
    (_, "with-artifact") => "测试时直接使用已登记的产物",
    (_, "build-tag") => "测试时按构建标签选择已登记的产物",
    (_, "from-job") => "测试时使用指定编译任务的输出",
    (_, "output-name") => "从 --from-job 的多个输出中选定一个",
    (_, "job-name") => "指定便于查询和引用的任务名",
    (_, "depends-on") => "依赖的前置任务，可重复指定",
    (_, "position") => "待执行队列中的位置，从 1 开始",
    (_, "export-request") => "compile model 的 RK1828 导出请求 JSON，输出相对新包目录，与脚本互斥",
    (_, "script") => "编译时使用的可信导出器，须在编译机生成 package/payload.tsv",
    (_, "memory-mib") => "导出任务的内存预算（MiB）",
    (_, "scratch-mib") => "导出任务的临时空间预算（MiB）",
    (_, "package-mib") => "导出任务的持久包空间预算（MiB）",
    (_, "request-id") => "提交请求标识，同一标识用于避免重复提交",
    (_, "in-queue")
      if path.starts_with("specferry compile ") || path.starts_with("specferry bench ") =>
    {
      "将任务提交至指定工作流队列"
    }
    (_, "tag")
      if path.starts_with("specferry compile ") || path.starts_with("specferry bench ") =>
    {
      "给新任务添加标签，可重复指定"
    }
    (_, "enqueue") => "仅提交，不启动执行进程",
    (_, "background") => "启动独立用户服务，返回任务名",
    (_, "dry-run") => "仅预览，不连接主机，不写队列",
    (_, "supervisor") => "受信任的同步监护程序，省略时只做条件预览",
    (_, "output") => "新的私有队列目录，不续跑旧任务",
    (_, "of-artifact") => "含证据目录的产物或已完成的编译任务名",
    (_, "of-job") => "按任务名或 ID 选择要检查的任务",
    (_, "of-model") => "按模型筛选",
    (_, "balance") => "按 JSON 中的字节预算将单核图分配到卡和核",
    (_, "remote") => "在编译机上读已发布报告和权重大小，不复制权重",
    (_, "of-operator") => "按算子筛选带标签任务",
    (_, "of-program") => "按程序筛选带标签任务",
    ("specferry analyze performance", "view") => {
      "breakdown 读计时，compare 比较两次执行，timeline 统计并行与等待，sdk 从 JSON 分析 NP101 计时"
    }
    (_, "vary") => "两队列比较时允许变化的条件，可选 width、schedule，逗号分隔",
    (_, "input") => "按实际输入 token 数筛选",
    ("specferry analyze coverage", "view") => {
      "validation 只读核对 JSONL、台账或运行记录，列出各级缺失检查和下一步"
    }
    (_, "candidate") => "在 --view compare 下比较第二份文件",
    (_, "features") => "按执行路径拆分覆盖情况，validation 按功能统计各级通过数/实测数",
    (_, "tag") => "请求标签或工作流任务组",
    (_, "in-queue") => "按名称读取已登记观察的板测队列",
    (_, "recompute") => "用原始计时及张量重算已释放的共享专家回放",
    (_, "reference") => "模型包不在运行目录时显式指定 FP32 回放参考",
    (_, "np101-qwen") => {
      "按参考目录中的请求和参考记录，用固定容差核对隐藏值、递归状态和每头有效 KV"
    }
    (_, "snapshots") => "比较两扁平目录中的同名张量，按扩展名推断类型",
    (_, "elements") => "每个张量必须恰含指定数量的值",
    (_, "row-elements") => "另按连续行比较，每行含指定个元素，行列从 0 开始",
    (_, "search") => "匹配来源 ID 或记录中的任务名",
    (_, "screens") => "贪心生成的成对比较，显式指定样本和卡数",
    (_, "deployment") => "精确部署标识，含后端、模型、精度、容量和配置",
    (_, "cap") => "只估计该输出上限，省略时选最大的合格标准上限",
    (_, "seconds") => "首个 token 后的乐观秒数预算，不含 TTFT",
    (_, "prompt-tokens") => "容量检查计入全部请求行，含最后一次预测",
    (_, "prefix") => "仅模拟一个历史任务标签系列",
    (_, "change") => "仓库路径或 deployment:MODEL:BACKEND:PRECISION，可重复",
    (_, "shell") => "输出一个本地目标的 Shell 环境变量",
    (_, "exec") => "在选定目标环境中执行 -- 后的本地工具",
    (_, "paths") => "查看解析出的本机工具和 SDK 设置",
    (_, "set") => "仅为 --shell、--paths 或 --exec 覆盖一条路径",
    (_, "init") => "补全未发现项，不动手动配置",
    (_, "show") => "离线读取配置和已有观察（默认）",
    (_, "refresh") => "成功时更新观察，标记过期项",
    (_, "fetch") => "取回已验证的远端包",
    (_, "fetch-job") => "按任务名或 ID 取回远端成功编译的产物",
    (_, "precision") => "编译记录中的解码器精度，三段时必填",
    (_, "middle") => "12B 的一个中间模型，或 14B W6 C2048 按顺序排列的两个中间模型",
    (_, "inspect-input") => "每行一串空格分隔的无符号 token ID，检查时不打印 ID",
    (_, "context-capacity") => "编译容量，含请求的输出",
    (_, "request-caps") => "所有请求共用一个正输出上限，或每行一个",
    (_, "m1-tail-only") => "提示末尾最多逐步运行多少个 token",
    (_, "vocabulary-size") => "拒绝词表范围外的 ID",
    (_, "next") => "为 --location 的运行中监护程序选择下一条合格请求",
    (_, "observe") => "登记已有 RK1828 运行，只读查询进度，不调度",
    (_, "resume") => "恢复调度资格，不解除安全停机",
    (_, "recover") => {
      "调度器空闲时核对已验证的远端发布，重排依赖已成功的跳过项，不启动执行进程或解除停机"
    }
    (_, "run") => "调度所有未暂停队列中的待执行任务",
    (_, "compile-slots") => "仅覆盖本次并行编译数，仍查远端资源",
    (_, "today") => "仅今天创建的任务（UTC）",
    (_, "log") => "查看持久保存的尝试记录",
    (_, "errors") => "各日志末尾只保留错误",
    (_, "status") => "检查 --location 下记录的控制器或设备恢复状态",
    (_, "check-remote") => "显式查询远端最近一次编译，不重新提交",
    (_, "retry") => "为失败任务追加一次尝试，安全停机不重试",
    (_, "test") => "离线测试执行器，默认 Release。CLI 测试用 cmake --build --preset test-cli",
    (_, "filter") => "按测试名子串筛选本机离线测试，零匹配报错",
    (_, "check-format") => "只检查格式和行宽，不改文件",
    (_, "topic") => "命令路径、targets 或 profiles，省略时列顶层命令",
    (_, "format") => "向标准输出写入完整参考",
    _ => "",
  }
}

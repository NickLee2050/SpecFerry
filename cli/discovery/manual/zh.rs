// Keep user-facing manuals in Chinese. Runtime help and diagnostics stay in English.
pub(super) fn summary(path: &str) -> &'static str {
  match path {
    "specferry" => "编译、测试和分析推理任务",
    "specferry compile" => "为一个或多个目标编译",
    "specferry compile model" => "导出整模、指定层或组件",
    "specferry compile operator" => "用受信任的导出器编译独立算子",
    "specferry compile program" => "构建执行器或最小编译测试",
    "specferry bench" => "预览或执行有监护的测试",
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
      "打包本地 C2048 M128 的 Gemma4-E4B 或分段 Qwen3.5-9B Session"
    }
    "specferry manage artifacts pack-gemma" => {
      "打包 Gemma4-12B（W4 两段或三段）或确定性排名的 Gemma4-14B 四段"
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

pub(super) fn description(path: &str, flag: &str) -> &'static str {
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
    ("specferry analyze output", "reference") => "参考张量或快照目录",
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
    (_, "layers") => "含两端的层号或范围，如 0-3",
    (_, "tokens-per-pass") => "静态每种尺寸各编一次，动态只编一次包含所有尺寸",
    (_, "cores") => "对比推理核数，与编译并行度无关",
    (_, "plan") => "TOML 默认项，可用 [target-options.<target>] 覆盖",
    (_, "position") => "待执行队列中的位置，从 1 开始",
    (_, "export-request") => "RK1828 内置导出请求 JSON，输出相对新包目录，与脚本互斥",
    (_, "script") => "受信任的导出器，须在编译机生成 package/SHA256SUMS",
    (_, "enqueue") => "仅提交，不启动执行进程",
    (_, "background") => "启动独立用户服务，返回任务名",
    (_, "dry-run") => "仅预览，不连接主机，不写队列",
    (_, "supervisor") => "受信任的同步监护程序，省略时只做条件预览",
    (_, "output") => "新的私有队列目录，不续跑旧任务",
    (_, "of-artifact") => "含证据目录的产物或已完成的编译任务名",
    (_, "balance") => "按 JSON 中的字节预算将单核图分配到卡和核",
    (_, "remote") => "在编译机上读已发布报告和权重大小，不复制权重",
    (_, "of-operator") => "按算子筛选带标签任务",
    (_, "of-program") => "按程序筛选带标签任务",
    ("specferry analyze performance", "view") => {
      "breakdown 读计时，compare 比较两次执行，timeline 统计并行与等待"
    }
    (_, "vary") => "两队列比较时允许变化的条件，可选 width、schedule，逗号分隔",
    ("specferry analyze coverage", "view") => {
      "validation 只读核对 JSONL、台账或运行记录，列出各级缺失检查和下一步"
    }
    (_, "candidate") => "在 --view compare 下比较第二份文件",
    (_, "features") => "按执行路径拆分覆盖情况，validation 按功能统计各级通过数/实测数",
    (_, "tag") => "请求标签或工作流任务组",
    (_, "in-queue") => "按名称读取已登记观察的板测队列",
    (_, "recompute") => "用原始计时及张量重算已释放的共享专家回放",
    (_, "reference") => "模型包不在运行目录时显式指定 FP32 回放参考",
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
    (_, "tables") => "含匹配嵌入表的导出目录",
    (_, "model") => "首个或唯一编译模型，同目录需有配套 .weight 和 .safetensors",
    (_, "tail") => "分段 Gemma4-E4B 或 Qwen3.5-9B 的第二个模型",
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
    (_, "test") => "离线测试执行器，默认 Release。CLI 测试用 make test-cli",
    (_, "filter") => "按测试名子串筛选本机离线测试，零匹配报错",
    (_, "check-format") => "只检查格式和行宽，不改文件",
    (_, "topic") => "命令路径、targets 或 profiles，省略时列顶层命令",
    (_, "format") => "向标准输出写入完整参考",
    _ => "",
  }
}

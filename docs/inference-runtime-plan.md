<a id="configurable-inference-runtime-plan"></a>

# 推理运行时与验证范围

NP101与RK1828共用Rust命令行、配置、生成循环和计时。设备适配器负责图、张量和资源释放。
代码入口见[开发指南](development.md)，设备检查见[测试指南](../tests/README.md)。

## 公共实现与设备差异

| 环节 | 实现与约束 |
|---|---|
| 输入 | [文本模型参数](../framework/inference/text.rs)定义层数、维度和层类型。主机和设备使用同一份定义，按检查点选择分词器、模板和停止条件 |
| 生成 | [生成循环](../framework/inference/generation.rs)区分真实输出与回放。[会话](../framework/inference/session.rs)核对历史前缀，最后一次预测只消费一次，出错后拒绝续接 |
| NP101 | Qwen的键值缓存与DeltaNet递归状态必须对应同一段历史。递归状态不支持任意回退。填充行不进入历史，逐词解码和尾部处理仍使用单行图 |
| RK1828 | 模型分别实现共享缓存读取、词表分片和专家路由。容量、精度与权重共享方式由[包头](../framework/inference/text/rk1828.rs)和实际图共同决定 |
| 设备接口 | 两平台用bindgen从对应SDK头文件生成绑定。NP101在[编译期](../framework/devices/np101/api/sdk.rs)检查关键结构的大小、对齐和字段偏移。图先于上下文释放 |

<a id="no-sha256"></a>

## 部署格式

- [清单读取](../framework/inference/artifacts.rs)拒绝重复键。只接受现行格式，旧包按来源重新准备。
  核对来源、版本、路径、文件集合、字节数、形状、精度和端口。遵守[项目规则](../AGENTS.md#no-sha256)。
  元数据无法识别所有同长度损坏，存储报错时按平台恢复流程检查。
- NP101的请求、部署及结果各有独立版本。更新程序或模型后重新发布并生成部署记录。
  RK1828的`payload.tsv`记录相对路径和长度，Qwen4的`package.tsv`还记录容量。局部更新需核对完整基包。

## 主机计算与并行

- [权重转换](../cli/deploy/weights.rs)用safetensors解析有界文件头，核对数据区长度。
  Rayon并行处理互不重叠的输出段。[CPU投影](../cli/deploy/reference.rs)在支持AVX-512F的
  x86_64主机上按输出通道并行执行单行投影，多行与通用路径交给faer。向量路径保留标量对照。
- [ONNX导出](../cli/deploy/onnx.rs)检查算子、形状与端口。Python用于厂商工具、上游模型和独立数值参考。
  [NP101离线编译](../cli/deploy/np101/compiled.rs)按层隔离输出目录，按CPU、内存和层数限制进程数。
  设备执行仍需独占，主机编译并行不代表可以同时验证多张设备图。

## 验证范围

- 迁移时已验证主机命令、请求与清单解析、会话重置、进程退出和超时处理。修改相关代码后，
  按[测试指南](../tests/README.md)选择离线用例。主机测试不会自动启动设备。
- NP101的EP与SoC执行器、监护和检查程序均可编译链接。SoC已完成部分
  [Qwen短请求检查](np101-status.md#rust-soc)。旧执行器的性能数字只适用于原实验。
- RK1828曾通过ARM64交叉链接、QEMU下的Qwen4参数与清单检查，以及连续两块递归状态的独立ONNX对照。
  具体型号和设备结果见[平台记录](rk1828/README.md)。混合执行路径只作诊断。
- 新版本的硬件验收分别核对输出、缓存、状态、停止原因、进程退出和延迟释放。
  待验证组合见[任务清单](../TODO.md#runtime-validation)。

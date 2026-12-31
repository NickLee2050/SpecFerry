# 第三方库与实际用途

依赖声明见[工作区](../Cargo.toml)、[CLI](../cli/Cargo.toml)和[版本锁定](../Cargo.lock)。
下文按源码中的调用说明用途。CLI 要求 Rust 1.89 或以上。主机工具与两种设备的依赖分别维护。
新增依赖、外部程序和构建脚本均须遵守[仓库禁令](../AGENTS.md#no-sha256)，
离线模式和本地缓存本身不能证明合规。

## 主机与部署

- [命令与手册](../cli/discovery/manual.rs)用 clap 生成参数、可选值和用法。
  终端帮助用英文，中文手册从同一命令树生成。配置和报告使用 Serde、JSON、TOML 和 CSV。
  [通用 JSON 读取](../framework/inference/artifacts.rs)在转换成键值表前拒绝重复键，
  各模型核对格式、来源、精度和版本。
- [权重读取](../cli/deploy/weights.rs)用 `safetensors::tensor::Metadata` 解析有界文件头，
  核对头部和数据区总长，再按偏移读取。NP101 权重、RK1828 Session 旋转位置表、
  Qwen4 输入和 RK 稠密模型共用该入口。[OPT 的 PyTorch 检查点](../cli/deploy/np101/opt/archive.rs)
  用 zip 读取，只解析受支持的张量描述符，不执行 pickle。
- [OPT](../cli/deploy/np101/opt/request.rs)和 [Qwen](../cli/deploy/np101/qwen/request.rs)
  用 tokenizers 分词。NP101 Qwen 用 MiniJinja 和 minijinja-contrib 渲染模板。
  [RK 对话](../cli/workflow/requests/checkpoint.rs)用模板核对固定的纯文本格式。
- [ONNX 静态建图](../cli/deploy/onnx.rs)使用 onnx-protobuf 和 protobuf，
  检查支持的算子、形状和端口。[NP101 转换](../cli/deploy/np101/compiled.rs)
  用 serde_yaml_ng 处理厂商配置，隔离调用 Pegasus。
  [RK 工作进程](../cli/deploy/rk1828/worker.rs)保留 RKNN3 转换、部分 PyTorch 导出及
  Transformers 独立参考，依赖见[参考环境](../requirements-reference.txt)和
  [厂商环境](../requirements-rk1828-converter.txt)。静态检查不能证明设备执行正确。
- [下载入口](../cli/deploy/np101/download.rs)只启用固定版本的 OPT-350M。
  Rust 选择文件并检查清单，联网分支调用 curl 和 hf。仅做离线预览，
  未验证外部客户端的实际传输与缓存路径。受限路径继续停用。

## 参考计算、设备与监护

[CPU 投影](../cli/deploy/reference.rs)用 faer 计算多行矩阵乘及通用单行投影。
支持 AVX-512F 的 x86_64 主机对单行投影按输出行并行。Rayon 还用于独立权重转换和图导出。
主机参考用 half 读写 FP16 和 BF16，[设备共用的半精度实现](../framework/inference/fp16.rs)
保留原有位级约定。[批量比较](../cli/validate/pool.rs)按内存和文件描述符限制工作线程，
保留有效区、非有限值、逐位和容差检查。未据此推断 CPU 或设备性能收益。

[NP101](../framework/devices/np101/build.rs)和 [RK1828](../framework/devices/rk1828/build.rs)
用外部 bindgen 和目标 SDK 头文件生成绑定。两者都关闭自动布局测试。
[NP101 接口](../framework/devices/np101/api/sdk.rs)另在编译期核对关键大小、对齐和字段偏移。
图、缓冲区、缓存提交、同步和释放仍由设备及模型代码管理。

[CLI 文件锁](../cli/common/storage.rs)使用 rustix 的阻塞和非阻塞独占锁。
[远程执行](../cli/remote/mod.rs)用标准库启动系统程序，shlex 处理命令参数。
[监护进程](../framework/supervision/process.rs)保留 libc 进程控制、期限和子进程回收。
[队列](../cli/scheduler/)负责设备独占、记录持久化、故障停机及恢复判断。

<a id="testing"></a>

## 测试工具

默认用 Rust 的 libtest。CLI 用 `cmake --build --preset test-cli`，
推理库和监护程序用 `specferry manage workspace --test`。筛选和目标限制见
[测试指南](../tests/README.md)。

- [CLI 测试](../tests/unit/tools/specferry_cli.rs)用 assert_cmd 启动实际程序，
  检查退出码和输出。tempfile 隔离各例的目录。rstest 分别列出 SoC、EP 的离线计时样本。
- [推理会话测试](../framework/inference/session.rs)用 rstest 检查预填充回放条件，
  用 proptest 生成起点、长度和宽度组合，检查块对齐、无遗漏及无额外填充。
- cargo-nextest 已试用同组短测试、进程隔离测试和空筛选，仅供离线隔离排查。
  默认测试入口和板卡队列保持不变。当前没有需要用重复采样支持的 CPU 性能结论，暂不用 Criterion。

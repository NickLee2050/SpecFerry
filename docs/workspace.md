# 构建产物与本地记录

`specferry manage workspace` 只查 `build/`、`.cache/`、`.cache/work/`、`.cache/specferry/scheduler/` 的直接子项。跳过不存在的目录。逐项审查报告，命令不删文件、不验证模型包或运行结果。

## 构建目录

按[首次构建](specferry.md#构建与试用)完成 Release 链接和发布，随后用 `./build/specferry`
或在已配置的终端直接用 `specferry`。禁止在源码和测试目录建 `bin/`。顶层只允许以下三项。

| `build/` 下的路径 | 内容 |
|---|---|
| `specferry` | 稳定入口，相对链接指向 `intermediate/cargo/release/specferry` |
| `runtime/<配置>/` | 正式执行程序和配套动态库 |
| `intermediate/` | Cargo 工作区用 `cargo/`，Ninja 构建树与 `build.json` 用 `cmake/<配置>/`，clangd 用 `compile_commands.json` |

配置固定为 `<目标>/<实现>/<模式>`。`native` 映射为 `host`，其余用 `rk1828`、`np101-ep`、`np101-soc`。RK1828 实现选 `cpp` 或 `rust`，其余 `default`。模式默认 `release`，显式 `--debug` 改用 `debug`。手动配置 CMake 时保持目标、实现和模式一致，勿在已有树内再建树。独立实验用 `.cache/build/` 下的独立树，程序留在该树的 `bin/`。

### 首次发布和旧入口迁移

先确认活动和待执行任务都已固定程序。默认 Cargo 构建将 CLI 放在
`build/intermediate/cargo/release/specferry`，原有 Release 链接会随该文件更新。
Cargo 构建脚本不创建或修改入口。首次发布以及从旧版升级都在链接成功后执行
`./build/intermediate/cargo/release/specferry manage workspace --publish-cli`。
重复发布保留正确链接。唯一可迁移的旧入口是指向 `intermediate/cargo/debug/specferry`
的相对链接。待旧程序退出后，发布命令用原子重命名切换，保留 Debug 文件。
旧程序正在执行、无法确认闲置、入口是普通文件或其他链接时，命令拒绝替换。

后续 `specferry compile program --name cli --target native` 在构建成功后自动发布。
Debug 程序直接用 `./build/intermediate/cargo/debug/specferry`。
旧入口还指向 Debug 时，先完成迁移再用 `--debug`。调试或独立目录构建不能发布默认入口。

### 何时覆盖和清理

- 同配置反复运行同一构建命令。Cargo 复用依赖，Ninja 只重建过期目标，Rust 自定义目标由 Cargo 判断，成品有变化才复制。工具链、SDK 或生成器不兼容时只重配受影响的树。CMake 缓存和 Cargo 测试程序都可能内嵌绝对路径。迁移目录时保留旧树，新路径重新配置和构建。若测试仍指向旧程序，单独重编受影响的包。
- 新实验优先复用已有配置。需要并行隔离或比较多个版本才另建目录。任务启动前固定所依赖的程序、动态库和配置，持久化日志与复现资料。未固定版本的在用路径禁止覆盖或移动。Ninja 不会处理模型包、实验记录或已移除目标留下的旧文件。
- 任务结束先确认结果有效、传输完成、相关进程退出，运行及排队任务均不再引用，再清理本次登记且可重建的临时文件，记录释放量、保留项和错误。失败、用途不明或复现仍需的文件保留。共享缓存不按日期或大小清空，空间不足时先报告候选及恢复方法，获准后处理。

## 缓存目录

忽略的 `.cache/` 也受保护。任务各用新目录，原始权重与保留包持久化，暂存前查[存储规则](rk1828/deployment/storage.md)。

| `.cache/` 下的路径 | 内容 |
|---|---|
| `build/` | 实验构建、手册及 `workflow/<任务>-<尝试>/` 的固定 CLI，保留到所有依赖任务结束 |
| `rk1828/<run>/` | 板测及实现对照，共用 `rk1828/board.lock` |
| `runs/`、`np101/` | NP101 运行、恢复标记及本机平台文件 |
| `recovery/` | 事故台账、恢复证据、停机标记 |
| `models/`、`deploy/`、`requests/` | 模型、验证过的部署、输入 |
| `transfers/<package>/` | 从编译机断点续传，与最终副本分开 |
| `reports/<purpose>-<id>/` | 离线检查、报告、日志，含失败尝试 |
| `specferry/`、`ruff/` | 工具依赖及缓存 |
| `specferry/scheduler/` | 队列快照、事件版本和锁，重启后保留 |
| `work/{plans,handoffs,archive}/` | 中文方案、交接、过期材料 |

用[队列命令](cli/workflows.md#提交查询与控制)查尝试。工作流在 `reports/`（离线）或 `rk1828/`（板测）下建 `workflow-<id>-<time>/`，板测请求放 `supervised/`。登记外部运行不移动原文件。

创建时分开 `scratch/` 与 `evidence/`，定长请求队列 `control/` 存计划和停机标记，`results/` 存输出。旧任务可能仍依赖临时目录。保留故障、日志、恢复记录，清理不跟随链接。只移动已授权且闲置的文件并记录新旧路径，禁止整树清空。主机路径和监护配置放忽略的 `.specferry/`，通用说明放 `docs/`。改规范同步更新本页和[检查器](../cli/config/layout.rs)。

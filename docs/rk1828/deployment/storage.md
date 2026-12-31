<a id="rk3588-storage-and-archival"></a>

# RK3588 存储与归档

按[空间和保留规则](../../../AGENTS.md#rk3588-disk-space)执行。每轮运行
`df -h . /tmp`，另查暂存目录和输出位置。家目录迁移后，工作区在 SSD 上，
`/tmp` 位于根文件系统。每次核对挂载点，同一文件系统只算一次。若板上同一分区
暂存 1 GiB、解包 2 GiB，加上 4 GiB 预留，至少需要 7 GiB 可用空间，
还需另外计入日志和构建产物。

按本机[离线编译约定](inference-roadmap.md#offline-compilation-on-fpga03)操作。
主机和灾备机均用 `~/models/SpecFerry/sources/` 保存检查点，
`~/models/SpecFerry/ranged/` 保存断点续传文件，下载日志和完成记录随文件保留。
两台机器的 `/tmp` 均不保证持久性。
[Gemma 恢复记录](../models/model-portfolio.md#larger-gemma-checkpoints)
说明了前两次下载恢复过程。

`.cache/work/` 下的 `plans/`、`handoffs/`、`archive/` 分存现行方案、
本机交接和过期说明。每次运行把可重建的临时文件放在 `scratch/`，受保护证据
放在 `evidence/`。保留原处的恢复台账与停机标记。不能凭缓存目录名决定删除。
归档本机方案前，先发布可复用的结论。重新检出仓库无法恢复被忽略的文件。

获准归档时，使用已挂载的外置 SSD 或约定的开发机持久目录。核对挂载和容量，
复制到新位置，不覆盖已有文件。按清单核对集合、大小与格式，记录恢复路径。
临时目录不得归档，删除受保护的原件须另获批准。

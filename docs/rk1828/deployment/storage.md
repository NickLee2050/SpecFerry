# RK3588 storage and archival

> **摘要**　先按实际文件系统核算空间，区分可丢弃的编译中间文件、需要保留的实验记录和原始权重。清理时保留设备故障记录和可复现依据。

Follow the [space and retention rules](../../../AGENTS.md#rk3588-disk-space).
Run `df -h . /tmp` and check any other staging and output paths.
After the home migration the checkout is on SSD and `/tmp` is on the
root filesystem. Verify mounts each round. Budget each filesystem once.
For example, staging 1 GiB and extracting 2 GiB on one board filesystem
requires at least 7 GiB free including the reserve, plus room for logs
and build products.

Follow the local host policy for [offline compilation](inference-roadmap.md#offline-compilation-on-fpga03).
On the primary and recovery hosts use `~/models/SpecFerry/sources/` for checkpoints and
`~/models/SpecFerry/ranged/` for resumable transfers. Keep download logs
and completion records alongside them. Treat `/tmp` as disposable on both.
The [Gemma recovery notes](../models/model-portfolio.md#larger-gemma-checkpoints)
describe the first two restored downloads.

Keep active plans, private handoffs and retired instructions in separate
subdirectories of `.cache/work/`. A run owns its disposable `scratch/` and
protected `evidence/`. Keep the recovery ledger and holds in place. A cache
directory name never authorizes deletion. Publish reusable conclusions
before archiving a local plan. A fresh checkout cannot recover ignored files.

For approved archives use a mounted external SSD or an agreed persistent
directory on the development host. Verify the mount and capacity, copy
without overwriting, check integrity once and record the restore path.
Temporary directories are unsuitable for archival. Removing protected
originals requires separate approval.

# RK3588 storage and archival

Follow the [space and retention rules](../AGENTS.md#rk3588-disk-space).
The checkout and `/tmp` share eMMC on this board. For example, staging a 1 GiB
archive and extracting 2 GiB beside it requires at least 7 GiB free including
the reserve, plus room for logs and build products. Prefer building on the
development host and staging one model at a time.

For approved archives use a mounted external SSD or an agreed persistent
directory on the development host. Verify the mount and capacity, copy
without overwriting, check integrity once and record the restore path.
Temporary directories are unsuitable for archival. Removing protected
originals requires separate approval.

<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 623. A default ACL overrides the umask, so a secret written under it is group-readable

**Lesson:** `umask 077` does not make a new file owner-only in a directory that carries a default ACL: the ACL's
entries replace the umask for files created there. A cluster's project directories are commonly group-shared that way.
The Slurm launcher (`samples/shell/cluster/slurm/train.sh`) wrote the job secret under `umask 077` into its work
directory on such a filesystem (Lustre, `drwxrws---+`). The file came out mode 660, and every rank refused it
(`JobSecret::read`: "readable by other users (mode 660)"), so the job stopped before any rank joined. `chmod 700` on
the work directory changes only the directory's own mode, not the default ACL its new files inherit.

**Fix:** a launcher that writes a secret sets the mode itself after writing (`chmod 600`), which also narrows the ACL
mask, rather than relying on the umask. `train.sh` does so for the job secret, `serve.sh` for the upstream and router
keys. The refusal in `JobSecret::read` is what caught it, and it stays. Spec: `tests/e2e/cluster_launch.bats` (a
secret left at 660 by an earlier attempt ends at 600; under a default ACL where `setfacl` exists).

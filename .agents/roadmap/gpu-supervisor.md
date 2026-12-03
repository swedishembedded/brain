<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# gpu-supervisor - roadmap

Scope: A killable supervisor for un-cancellable device operations.

## Status

A killable, supervised owner for the device operations that cannot be
cancelled: the successor to `backend_api::hardware::bounded`'s "time out
and abandon the worker thread" fallback, written down after the
cross-process device-init lock landed (`.agents/knowledge/` #73, #74) and
the question "what would an Erlang/OTP system have done here" was asked and
answered honestly.

**Status: the supervisor, the breaker and their executor integration are
built and verified, and `brain serve` runs its executor with them. The
decision models, the LFM2.5 encoders and the Qwen3 decoder with its
adapters can be served from a killable worker (`brain serve --worker-hosted
decision,lfm,qwen3`), which is `brain`
re-executing itself in an internal worker mode; that is off by default. Every
other served model still runs in process under `bounded`.** The table under "Milestones" says what is
done and what is open, with the reason.

The cross-process half of the device-init lock was reverted
(`.agents/knowledge/` #79): a host-wide lock made one process's ordinary
device work stall an unrelated process on unrelated, idle hardware.
`device_init_lock` is in-process only. The worker below does not
reintroduce cross-process serialisation: each worker takes the in-process
lock for its own threads only, so a process touching card A is never
blocked by a process touching card B.

---

## Finish for release

- [ ] Device watchdog for CUDA lanes (knowledge #602): the CUDA backend's
  waits (`cuStreamSynchronize`, `cuEventSynchronize`) do not honour
  `--gpu-wait-s`, so a kernel that never completes blocks the lane.

## Not started (outside this release)

- M4: worker hosting the default and the abandon-the-thread path deleted from
  `bounded`, once every served family is certified in a worker (decision,
  LFM2.5 and Qwen3 are).
- Windows: `TerminateProcess` and a job object behind a platform seam (no
  `SIGKILL` or process groups).

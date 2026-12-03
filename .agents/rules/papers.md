<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Research paper rules

Read this before you write or change anything under `papers/`, or make a
change that produces or invalidates a finding a paper states.

`papers/` holds research papers, not plans. A paper is a proper paper in the
style of an arXiv submission (abstract, method, evaluation, results,
limitations, references) that builds to PDF. A final paper contains only
findings that are measured and verified. While a paper is a draft
(`status.txt` says `draft`) it may also hold registered measurements whose
results are not in yet, stated as such. Roadmaps, intentions and next steps
belong in `.agents/roadmap/`; a paper that reads like a ledger is wrong.

- **Route by scope.** Every paper states its scope in its introduction, and
  `papers/README.md` lists the scopes. A new finding goes into the paper whose
  scope it falls in.
- **Keep papers current.** A change that produces a new verified finding, or
  invalidates a stated one (a corrected defect, a re-measured result, a
  changed method), updates the affected paper in the same change.
- **Numbers come from records.** Every number in a paper's tables is generated
  from a committed result record under the paper's `data/` directory by the
  paper's own scripts, never typed by hand. A record names the commit, the
  command, the seeds and the device that produced it.
- **Verified means reproducible.** Every number traces to a measurement that
  can be rerun with the commands the paper documents, comes with its sample
  size and uncertainty, and is labelled a pilot when underpowered. A result
  that was not measured is absent, never zero; a result that did not hold is
  reported as such.
- **No speculation as findings.** Claims the evidence does not support stay
  out or are stated as limitations. Every citation is checked to exist
  against its primary source.
- **The paper must build.** `make papers/<name>/pdf` produces the PDF with no
  undefined references or citations before the change is committed. Output
  goes to `build/papers/` (`papers/paper.mk`); nothing is written into the
  paper's directory. The same build writes and clean-room-checks the arXiv
  source archive (`build/papers/<name>-arxiv.tar.gz`); a paper that does not
  compile as arXiv would is not finished.
- **Scope rule applies.** A paper names only projects brain depends on
  (`make check/scope`).

## Technical reports

A technical report (`papers/reports/<name>/`) is a paper that documents one
engineering campaign end to end (how a workload was made to run, how it was
validated, where the time and memory went). The rules above apply unchanged,
plus:

- **One record contract.** Every measurement is a record under the report's
  `data/` validated by `papers/scripts/records.py`: the brain commit, exact
  command, hardware, configuration, timing method, raw artifacts by sha256,
  what it does not establish, and the report brain wrote as its payload (never
  a second accounting of the same numbers). `make papers/<name>/check` gates it.
- **Records are immutable.** A re-measurement is a new record whose
  `supersedes` names the old one, which becomes `superseded` or
  `invalidated`; nothing is overwritten. Status is `registered`, `pilot` (one
  run or underpowered), `verified` (its protocol met, at least three runs),
  `superseded`, `invalidated` or `negative`, and the text states it.
- **No number typed by hand.** `records.py claims` fails on a quantity with a
  unit in the sources; a stated constant (a threshold, a datasheet value with
  its citation) is wrapped in `\fixed{}`.
- **Code and evidence land together.** A change that produces, alters or
  invalidates a finding updates the report, its records and its generated
  figures in the same commit; a negative result that disproves a reasonable
  hypothesis is kept.
- **Independent review at milestones.** At each phase gate of the campaign's
  ledger, specialised reviewers read a frozen snapshot read-only and file
  findings (location, evidence, severity); a separate adjudication resolves
  them by evidence. Review artifacts stay outside the report (`results/`).

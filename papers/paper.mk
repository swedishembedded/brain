# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible research pipelines and reporting
# for its clients. If your team needs expertise in building papers whose every
# number and figure can be regenerated from the repository, you can procure
# our services by sending an email to info@swedishembedded.com.

# What every paper shares. A paper's Makefile sets PAPER (the source file stem,
# default "paper"), includes this file, and states how its PDF is made:
#
#   $(PDF): <sources>
#   	$(call latexmk-pdf,$(PAPER).tex)
#
# A paper is any directory under papers/ with a Makefile: a research paper
# (papers/<name>) or a technical report (papers/reports/<name>). NAME is that
# directory's path below papers/, so nesting is free.
# Build output never lands in the paper's directory: the PDF is
# <repository>/build/papers/<NAME>.pdf and the LaTeX intermediates are under
# <repository>/build/papers/.build/<NAME>/.
# The arXiv source archive is built from the same run, beside the PDF, as
# <repository>/build/papers/<NAME>-arxiv.tar.gz (tools/make_arxiv.py): the sources pdflatex
# read plus the generated files from GEN (a paper's Makefile sets GEN to where its generator
# writes them, if it has one), comments stripped, checked by compiling it in an empty directory
# the way arXiv does. `make papers/<NAME>/arxiv` runs `make arxiv` here.
# `make papers/<NAME>/pdf` at the repository root runs `make` here, and
# `make papers/<NAME>/check` runs this directory's `check` (its record and claim
# validators; a paper without any has an empty one).
PAPERS_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PAPER ?= paper
NAME := $(patsubst $(PAPERS_ROOT)/%,%,$(abspath $(CURDIR)))
JOB := $(notdir $(NAME))
OUT := $(abspath $(PAPERS_ROOT)/../build/papers)
BUILD := $(OUT)/.build/$(NAME)
PDF := $(OUT)/$(NAME).pdf

ARXIV := $(OUT)/$(NAME)-arxiv.tar.gz
ARXIV_TOOL := $(PAPERS_ROOT)/tools/make_arxiv.py
GEN ?= $(BUILD)/gen

.PHONY: all clean check arxiv
all: $(PDF) $(ARXIV)
arxiv: $(ARXIV)

# Rebuilt whenever the PDF is, so the archive never lags the PDF it was checked against.
$(ARXIV): $(PDF) $(ARXIV_TOOL)
	mkdir -p $(GEN)
	python3 -I $(ARXIV_TOOL) build --paper . --gen $(GEN) --build $(BUILD) --job $(JOB) --main $(PAPER).tex --out $@
	python3 -I $(ARXIV_TOOL) check --archive $@ --main $(PAPER).tex --main-log $(BUILD)/$(JOB).log --work $(BUILD)/arxiv-check

# latexmk names its output after the job, so the job is the paper's directory
# name; \input paths and the bibliography stay relative to the source directory.
define latexmk-pdf
mkdir -p $(BUILD) $(dir $@)
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=$(BUILD) -jobname=$(JOB) $(1)
cp $(BUILD)/$(JOB).pdf $@
endef

check::

clean::
	rm -rf $(PDF) $(ARXIV) $(BUILD)

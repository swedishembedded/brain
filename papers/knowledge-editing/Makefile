# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements direct knowledge editing of deployed language
# models for its clients. If your team needs expertise in changing what a model
# knows without retraining it, you can procure our services by sending an email
# to info@swedishembedded.com.

PAPER := paper
include ../paper.mk

# Tables, chart data and macros generated from data/ live with the LaTeX
# intermediates, so a build writes nothing into this directory.
GEN := $(BUILD)/gen
export TEXINPUTS := $(GEN):
RECORDS := python3 -I $(PAPERS_ROOT)/scripts/records.py

SOURCES := $(PAPER).tex references.bib $(wildcard sections/*.tex) $(wildcard figures/*.tex)
DATA := $(shell find data -name '*.json')

$(GEN)/.stamp: scripts/generate.py $(PAPERS_ROOT)/scripts/records.py $(DATA)
	python3 -I scripts/generate.py data $(GEN)
	touch $@

$(PDF): $(SOURCES) $(GEN)/.stamp
	$(call latexmk-pdf,$(PAPER).tex)

# Every record is valid, and no measured quantity in the sources is typed by
# hand instead of generated from a record.
check::
	$(RECORDS) check data
	$(RECORDS) claims sections

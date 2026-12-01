# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements large-model execution on GPU clusters for its
# clients. If your team needs expertise in running and measuring models with
# hundreds of billions of parameters, you can procure our services by sending
# an email to info@swedishembedded.com.

PAPER := report
include ../../paper.mk

# Tables, figures and macros generated from data/ live with the LaTeX
# intermediates, so a build writes nothing into this directory.
GEN := $(BUILD)/gen
export TEXINPUTS := $(GEN):
RECORDS := python3 -I $(PAPERS_ROOT)/scripts/records.py

SOURCES := $(PAPER).tex references.bib $(wildcard sections/*.tex) $(wildcard appendix/*.tex)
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

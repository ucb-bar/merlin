OUT ?= ../../out/figures
NAMES = design scheduling agent-workflow
PDFS = $(addprefix $(OUT)/,$(addsuffix .pdf,$(NAMES)))

.PHONY: all preview
all: $(PDFS)

$(OUT)/%.pdf: %.tex common.tex
	mkdir -p "$(OUT)"
	pdflatex -halt-on-error -interaction=batchmode -output-directory="$(OUT)" "$<"

preview: all
	pdfunite $(PDFS) "$(OUT)/merlin.pdf"
	for name in $(NAMES); do \
	    pdftoppm -singlefile -r 160 -png "$(OUT)/$$name.pdf" "$(OUT)/$$name" || exit 1; \
	done

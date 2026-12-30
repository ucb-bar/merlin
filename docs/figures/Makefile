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

.PHONY: web
web: all
	mkdir -p ../assets/figures
	for name in $(NAMES); do \
	    pdftocairo -svg "$(OUT)/$$name.pdf" "$(OUT)/$$name.svg" || exit 1; \
	    sed -e 's/ width="[^"]*pt" height="[^"]*pt" viewBox=/ viewBox=/' \
	        -e '/^<svg /a <rect width="100%" height="100%" fill="white"/>' \
	        "$(OUT)/$$name.svg" > "../assets/figures/$$name.svg" || exit 1; \
	done

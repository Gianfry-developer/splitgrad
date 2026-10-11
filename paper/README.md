# Bozza del paper (splitgrad)

- `main.tex`: testo (inglese, terza persona, forma passiva).
- `references.bib`: bibliografia (fonti verificate online a ottobre 2026; ricontrollare
  autori e venue prima dell'invio).
- `make_figures.py`: rigenera figure (`figures/*.pdf|png`) e tabelle (`figures/*.tex`)
  da `data/runs.json` (export di `mlflow.db`, suite `standard`).

## Compilare

Su questa macchina non c'è LaTeX. Due strade:

1. **Overleaf**: carica la cartella `paper/` (main.tex, references.bib, figures/) e
   compila con pdfLaTeX + BibTeX.
2. In locale con MiKTeX o TeX Live: `latexmk -pdf main.tex`.

## Da fare prima di arXiv

- Rimuovere tutti i riquadri arancioni `\soanote{...}` (note per te sul confronto
  con lo stato dell'arte) e la definizione `soabox` nel preambolo.
- Decidere se rieseguire le run ResNet-18 con il nuovo percorso delle convoluzioni
  (oggi la Tabella "after" usa misure a regime su 100 batch).
- Aggiungere più seed (almeno 3) per le configurazioni principali.
- Misure di energia a batteria.
- Rendere pubblico il repository e aggiornare "Code availability".
- Categoria arXiv suggerita: cs.LG (secondaria cs.AR / cs.DC).

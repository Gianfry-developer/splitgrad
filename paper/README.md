# Bozza del paper (splitgrad)

- `main.tex`: testo (inglese, terza persona, forma passiva).
- `references.bib`: bibliografia (fonti verificate online a ottobre 2026).
- `make_figures.py`: rigenera figure (`figures/*.pdf|png`) e tabelle (`figures/*.tex`).
- `data/runs.json`: campagna A, suite `standard` (percorso generico, 108 combinazioni).
- `data/runs_conv_v2.json`: campagna B, percorso convoluzioni streamed zero-copy (30 run,
  commit `4a8c477`). I risultati "finali" usano B dove esiste, A altrove.

## Compilare

Su questa macchina non c'è LaTeX:

1. **Overleaf**: carica la cartella `paper/` e compila con pdfLaTeX + BibTeX.
2. In locale con MiKTeX o TeX Live: `latexmk -pdf main.tex`.

## Renderlo tuo (prima di qualsiasi invio)

1. **Leggilo tutto e riscrivi con la tua voce** le parti che non senti tue, soprattutto
   abstract, introduzione, discussione e conclusioni: devi saperlo difendere frase per frase.
2. **Verifica ogni numero**: rigenera figure e tabelle (`python paper/make_figures.py`),
   apri MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`) e confronta i valori
   citati nel testo con quelli delle run.
3. **Riproduci almeno un risultato chiave in prima persona**, per esempio una run
   `npu+gpu` di ResNet-18 su CIFAR-10 (circa 1,3 ore):
   `python -m splitgrad.bench.run --dataset cifar10 --model resnet18 --config npu+gpu --epochs 15`
4. **Controlla la bibliografia** sulle fonti originali (autori, titoli, venue, anno) e
   leggi almeno Rösti & Franz 2025 e Taka et al. 2025, che sono il confronto principale.
5. **Rimuovi i riquadri arancioni** `\soanote{...}` e la definizione `soabox` nel preambolo:
   sono note per te.
6. **Uso di strumenti di AI**: arXiv e le conferenze chiedono che gli autori si assumano
   la piena responsabilità del contenuto e, in molti casi, che dichiarino l'uso di
   strumenti generativi. Verifica la policy attuale della sede scelta e, se richiesto,
   aggiungi una frase negli Acknowledgments (per esempio: assistenza di un modello
   linguistico nello sviluppo del software e nella stesura, con verifica integrale da
   parte dell'autore).
7. **Rendi pubblico il repository** e aggiorna "Code and data availability" con l'URL.

Categoria arXiv suggerita: cs.LG (secondarie cs.AR, cs.DC).

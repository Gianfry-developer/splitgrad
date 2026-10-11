# Timeline — passo per passo

Ogni passo è **una sola azione** da **5-30 minuti**, con una **verifica**
che non lascia dubbi. Il perché delle scelte è in
[`PIANO_SVILUPPO.md`](./PIANO_SVILUPPO.md).

## Come si usa

- Esegui i passi **in ordine**, spunta `[x]` e aggiorna **PROSSIMO PASSO**.
- Un passo è chiuso solo quando la **Verifica** è vera.
- Legenda:
  - **⏱** tempo stimato
  - **📍** dove: `Win` (PowerShell), `DevPS` ("Developer PowerShell for VS",
    dal menu Start) o `DevCmd` (il suo equivalente in cmd), `Web` (browser),
    `USB` (Ubuntu dalla chiavetta)
  - **🌐** serve internet
- Ambiente Python del progetto: `.venv` nella cartella del repository, con
  Python **3.13** (lo richiede IRON). Attivazione:
  `.venv\Scripts\Activate.ps1`.
- Da F5 in poi, prima di ogni commit esegui `scripts\check-local.ps1`. Ogni
  fase si sviluppa su un branch e si chiude con una PR (`gh pr create --fill`,
  poi `gh pr merge --squash --delete-branch` quando la CI è verde).

---

## PROSSIMO PASSO

**F0.01** — Leggere `PIANO_SVILUPPO.md` §1-§2. Poi **F0.02** (confermare
il nome `splitgrad`) e **F0.05** (email noreply): senza l'email non si
possono fare commit.

---

## Stato implementazione (2026-10-07, eseguito da Claude)

Già fatto: i passi corrispondenti sotto sono spuntati o indicati come
"sostituito".

| Fatto | Passi |
|---|---|
| Cartella organizzata (`src/`, `tests/`, `docs/`, `examples/`, `experiments/`, `scripts/`, `.github/`); piani in `docs/it/` | F1.03 |
| `.gitattributes`, `.gitignore`, `.editorconfig`, `LICENSE` (Apache-2.0, provvisoria), `README.md` | F1.05-F1.08 |
| `.venv` con Python 3.13 e PyTorch 2.14 CPU (`--system-site-packages`) | F2.02-F2.03 |
| `pyproject.toml` (puro Python per ora, ADR 0003), ruff, pytest, `scripts\check-local.ps1`, CI GitHub | F5.01-F5.02, F5.06-F5.09 |
| `docs/architecture.md`, `docs/precision.md`, ADR 0001-0004, `CONTRIBUTING.md`, `CHANGELOG.md` | F5.11, F5.13-F5.14 |
| Backend `sim` + `reference`, `OffloadMode` (al posto di `NpuLinear`), `DecomposedRNN`, `SplitTrainer`, 53 test | F6 (fase intera, con un design più generale) |
| MNIST: MLP/CNN/LSTM/Transformer, `reference` contro `sim` | parte di F3 (versione automatica) |

**Ancora da fare a mano**: F0 (decisioni), F1.01-F1.02 e F1.04
(`gh`, git config, `git init`), F1.09-F1.10 (primo commit e GitHub). Le fasi
F2-F3 restano **esercizi di studio consigliati**: il framework le automatizza,
ma rifarle a mano è il modo per capire cosa fa.

**Aggiornamento 2026-10-08 — NPU reale funzionante**

| Fatto | Passi |
|---|---|
| Toolchain IRON su Windows, SAXPY e matmul PASS (driver XRT 2.19 sufficiente) | F4 (tranne F4.10 e F4.12) |
| Backend `npu`: design IRON `whole_array` incorporato (`kernels/_vendor`), `NpuMatmul` (cache per forma, padding, blocchi ≤ 2048×2048×4096, ripiego su CPU se la compilazione fallisce) | F7-F8 (in Python con le API IRON/`pyxrt`; il runtime C++ diventa un'ottimizzazione) |
| 15 test `pytest -m npu` sull'hardware, NPU = emulazione `sim` entro 1e-5 | F8.05, F9.01 |
| MNIST addestrato con forward sulla NPU: MLP, CNN, LSTM, Transformer | 🎯 Checkpoint 3 e 4 (F9-F10) |
| `NOTICE`, `CITATION.cff`, autore in `pyproject.toml` e README | — |

**Aggiornamento 2026-10-08 (sera) — ottimizzazione, GPU, pipeline, guida**

| Fatto | Fase |
|---|---|
| Profilazione: il costo stava nel lancio via runtime IRON (0,7 ms) → lancio diretto con `pyxrt` (0,13 ms), buffer mappati, LRU di 16 kernel (limite NPU: 30 contesti), distruzione ordinata all'uscita (ADR 0005). Il runtime C++ non serve più | F7, F12 |
| Cache dei pesi (contatore di versione PyTorch) + `weights_updated()`; conversione bf16 sul device d'origine | F12 |
| Soglia `min_flops` = pareggio misurato con la CPU (5·10⁸ FLOP, `benchmarks/matmul_crossover.py`) | F12, F13.3 |
| **GPU 860M**: DirectML impossibile (Python ≤ 3.12); PyTorch ROCm `gfx1152` per Windows funziona nello stesso processo della NPU (ADR 0006) | F11 ✅ |
| **Forward NPU + backward GPU** testato su MLP, CNN, LSTM, Transformer | 🎯 l'idea completa |
| `PipelinedSplitTrainer` (forward k+1 sovrapposto al backward k, weight stashing) con test di semantica esatta; trovati e corretti due bug di concorrenza (ADR 0007) | F12 ✅ |
| Benchmark end-to-end `benchmarks/train_speed.py` e risultati in `docs/precision.md` | F12 ✅ |
| `splitgrad.models`, `examples/template.py`, guida completa `docs/it/README.md` | — |
| Test: 79 senza NPU, 112 con NPU+GPU, ripetuti più volte senza instabilità | — |

**Cosa ho imparato dalle misure (da tenere a mente)**:
- la 860M è il dispositivo più veloce per il training su questo PC;
- la NPU accelera il forward rispetto alla CPU e, per le moltiplicazioni
  grandi, rispetto alla GPU;
- NPU e GPU attive insieme si rallentano a vicenda (potenza e banda condivise
  del SoC).

**Aggiornamento 2026-10-08 (pomeriggio) — kernel nuovi, monitor, banco di prova**

| Fatto | Fase |
|---|---|
| Kernel `batched_matmul` (derivato da `whole_array`): `bmm` e attention in un solo lancio per gruppo; esatto al primo tentativo (errore ~1e-7) | F13.1 ✅ |
| Kernel GELU, softmax e LayerNorm sulla NPU, attivabili su richiesta; gestiti anche `_safe_softmax` dell'attention e il "fast path" fuso dei transformer in inferenza (bug trovato da un test sull'NPU) | F13.4 ✅ |
| Runtime XRT generico condiviso da tutti i kernel | F12 |
| Monitor risorse: utilizzo CPU/GPU/NPU sempre; potenza ed energia solo a batteria (Windows non espone la potenza della NPU né quella di sistema sotto rete) | F12 ✅ (con limiti) |
| Backend `cpu` (NumPy/OpenBLAS) per "forward CPU + backward GPU" | — |
| Ambiente `ironenv-cpu` (IRON + PyTorch MKL) per i confronti NPU + CPU | — |
| Banco di prova `splitgrad.bench`: 4 dataset pubblici, 7 modelli (incl. ResNet-18), 10 configurazioni, MLflow con errori/crash/timeout, suite riprendibili, report | — |
| Test: 114 (`.venv`), 154 (`ironenv-cpu`), 166 (`ironenv`) | — |

**Prossimo lavoro possibile**:
1. Git + GitHub privato: serve l'email noreply (F1.02, F1.09-F1.10).
2. Analizzare i risultati della suite `standard` e intervenire dove emergono
   errori o lentezze.
3. Suite a batteria per misurare l'energia.
4. Linux sulla chiavetta USB (F14).
5. Backend `torch.compile` (F15).

---

## Vista d'insieme

| Fase | Contenuto | Ore | Esito |
|---|---|---|---|
| F0 | Decisioni | ~1 | Nome, licenza, account |
| F1 | Repository minimo + GitHub privato | ~1,5 | Primo push |
| F2 | Fondamenti: backprop, bf16, autograd | ~5 | Gradienti scritti a mano verificati |
| F3 | Simulazione dell'intuizione (solo CPU) | ~4 | 🎯 **Checkpoint 1: l'idea regge numericamente** |
| F4 | Ambiente NPU su Windows + primi esempi IRON | ~4 | 🎯 **Checkpoint 2: "PASS!" sulla NPU** |
| F5 | Scheletro del package, build C++, CI, documentazione | ~6 | `import <nome>` funziona, CI verde |
| F6 | Backend `sim` + `NpuLinear` (simulato) | ~6 | MLP addestrato col backend `sim` |
| F7 | Runtime XRT: prototipo `pyxrt`, poi C++ | ~10 | Buffer e kernel lanciati da Python |
| F8 | Kernel matmul bf16 del progetto | ~10 | Matmul NPU = PyTorch (entro le tolleranze) |
| F9 | `NpuLinear` sulla NPU vera (inferenza) | ~5 | 🎯 **Checkpoint 3: MLP in inferenza sulla NPU** |
| F10 | Training separato: forward NPU, backward CPU | ~8 | 🎯 **Checkpoint 4: la tua intuizione gira sull'hardware** |
| F11 | Prova GPU: DirectML (Windows) vs ROCm (Linux) | ~8 | Backward sulla GPU, o decisione motivata |
| F12 | Profiling e pipelining | ~10 | Misure e sovrapposizione forward/backward |
| F13 | Altre operazioni + DistilGPT2 in inferenza | ~15 | Un transformer sulla NPU |
| F14 | Linux, community, rilascio `v0.1.0` pubblico | ~10 | Repository pubblico + contributi |
| F15 | Backend `torch.compile` | aperta | Offload automatico |
| F16 | Ricerca (int8, pesi "stale", modelli più grandi) | aperta | — |

A ~3 h/settimana:
- Checkpoint 1 in ~4 settimane;
- Checkpoint 2 in ~5 settimane;
- Checkpoint 4 in ~5-6 mesi.

Conta l'ordine, non il calendario.

---

## F0 — Decisioni

- [ ] **F0.01** · ⏱ 30 min · 📍 Win — Leggere `PIANO_SVILUPPO.md` §1-§2
  - **Verifica**: sai spiegare con parole tue perché i pesi master devono
    restare fp32 e perché la NPU deve restituire le attivazioni.

- [x] **F0.02** · ⏱ 10 min · 📍 Win — Scegliere il nome
  - **Verifica**: nel *Registro decisioni*; `github.com/<utente>/<nome>` e
    `pypi.org/project/<nome>` risultano liberi.

- [ ] **F0.03** · ⏱ 5 min · 📍 Win — Rinominare la cartella
  - `C:\percorso\splitgrad` → `...\Testing\<nome>`
  - **Verifica**: la cartella contiene `PIANO_SVILUPPO.md` e `TIMELINE.md`.

- [x] **F0.04** · ⏱ 5 min · 📍 Win — Scegliere la licenza
  - Proposta: Apache-2.0 (§7 del piano).
  - **Verifica**: nel *Registro decisioni*.

- [ ] **F0.05** · ⏱ 15 min · 📍 Web 🌐 — Preparare l'account GitHub
  - Attiva la 2FA e copia l'email noreply (*Settings → Emails*, con "Keep my
    email addresses private" attivo).
  - **Verifica**: email nel *Registro decisioni*.

---

## F1 — Repository minimo e GitHub privato

- [ ] **F1.01** · ⏱ 10 min · 📍 Win 🌐 — Installare `gh` e autenticarsi
  - `winget install GitHub.cli`, riapri PowerShell, poi `gh auth login`.
  - **Verifica**: `gh auth status` dice "Logged in".

- [ ] **F1.02** · ⏱ 5 min · 📍 Win — Configurare git
  - ```powershell
    git config --global user.name "Il Tuo Nome"
    git config --global user.email "NNNN+utente@users.noreply.github.com"
    git config --global init.defaultBranch main
    git config --global core.autocrlf false
    ```
  - **Verifica**: `git config --global --list`.

- [x] **F1.03** · ⏱ 5 min · 📍 Win — Spostare i documenti in `docs\it\`
  - **Verifica**: alla radice resta solo la cartella `docs\`.

- [ ] **F1.04** · ⏱ 2 min · 📍 Win — `git init`
  - **Verifica**: `git status` dice "No commits yet".

- [x] **F1.05** · ⏱ 5 min · 📍 Win — Creare `.gitattributes`
  - ```
    * text=auto eol=lf
    *.ps1 text eol=crlf
    *.cmd text eol=crlf
    *.bat text eol=crlf
    *.png binary
    ```
  - **Verifica**: il file esiste.

- [x] **F1.06** · ⏱ 10 min · 📍 Win — Creare `.gitignore`
  - ```
    # Python
    .venv/
    __pycache__/
    *.egg-info/
    .pytest_cache/
    .ruff_cache/
    # Build
    build/
    dist/
    *.pyd
    *.so
    # Artefatti NPU, dati e modelli (si rigenerano o si scaricano)
    *.xclbin
    insts*.bin
    data/
    *.pt
    *.safetensors
    # Editor
    .vscode/
    ```
  - **Verifica**: il file esiste.

- [x] **F1.07** · ⏱ 10 min · 📍 Win 🌐 — Aggiungere la licenza
  - Copia il testo integrale di Apache-2.0 da apache.org in `LICENSE`.
  - **Verifica**: la prima riga è "Apache License".

- [x] **F1.08** · ⏱ 15 min · 📍 Win — README minimo (in inglese)
  - Contenuto: titolo, l'idea in una frase ("Heterogeneous training:
    forward pass on the AMD NPU, backward pass on GPU/CPU, on top of
    PyTorch"), *Status: research / early development*, disclaimer (non
    affiliato ad AMD), licenza.
  - **Verifica**: si legge in un minuto.

- [ ] **F1.09** · ⏱ 5 min · 📍 Win — Primo commit
  - `git add .; git commit -s -m "chore: initial repository"`
  - **Verifica**: `git log --format='%ae'` mostra l'email noreply.

- [ ] **F1.10** · ⏱ 5 min · 📍 Win 🌐 — Creare il repository GitHub privato
  - `gh repo create <nome> --private --source . --remote origin --push`
  - **Verifica**: `gh repo view --web` mostra il README.

---

## F2 — Fondamenti (Python puro, nessun hardware)

- [ ] **F2.01** · ⏱ 15 min · 📍 Win 🌐 — Installare Python 3.13
  - `winget install -e --id Python.Python.3.13`
  - **Verifica**: `py -3.13 --version` stampa 3.13.x.

- [x] **F2.02** · ⏱ 5 min · 📍 Win — Creare l'ambiente virtuale
  - `py -3.13 -m venv .venv`, poi `.venv\Scripts\Activate.ps1`.
  - **Verifica**: `python --version` dice 3.13 e `where.exe python` indica
    `.venv`.

- [x] **F2.03** · ⏱ 10 min · 📍 Win 🌐 — Installare le librerie di studio
  - `pip install torch torchvision numpy matplotlib pytest`
  - **Verifica**: `python -c "import torch; print(torch.__version__)"`.

- [ ] **F2.04** · ⏱ 30 min · 📍 Win — MLP in NumPy: forward
  - In `experiments/01_mlp_numpy.py` scrivi una rete 4 → 8 → 3 con ReLU e
    softmax + cross-entropy, solo forward.
  - **Verifica**: la loss iniziale è vicina a `ln(3) ≈ 1.10`.

- [ ] **F2.05** · ⏱ 30 min · 📍 Win — MLP in NumPy: backward a mano
  - Calcola ∂L/∂W e ∂L/∂b per i due layer, salvando nel forward `z` e `a`.
  - **Verifica**: lo script gira senza errori di forma.

- [ ] **F2.06** · ⏱ 25 min · 📍 Win — Gradient check numerico
  - Per ogni peso, confronta il gradiente con
    `(L(w+ε) − L(w−ε)) / 2ε`, con `ε = 1e-5`.
  - **Verifica**: errore relativo massimo < `1e-6`.

- [ ] **F2.07** · ⏱ 15 min · 📍 Win — Confronto con l'autograd di PyTorch
  - Stessi pesi in `torch.float64`, `loss.backward()`.
  - **Verifica**: `np.allclose` tra i tuoi gradienti e quelli di PyTorch.

- [ ] **F2.08** · ⏱ 20 min · 📍 Win — Esperimento: precisione bf16
  - In `experiments/02_bf16.py`, per 1 milione di numeri casuali calcola
    l'errore relativo di `x.to(torch.bfloat16).float()`.
  - **Verifica**: errore massimo ≤ `2⁻⁸ ≈ 0.0039`; annota il valore medio.

- [ ] **F2.09** · ⏱ 15 min · 📍 Win — Esperimento: swamping
  - Calcola `w + 1e-4` con `w = 1.0`, in bf16 e in fp32.
  - **Verifica**: in bf16 il risultato è ancora `1.0`, in fp32 no. Hai visto
    con i tuoi occhi perché servono i pesi master fp32.

- [ ] **F2.10** · ⏱ 30 min · 📍 Win — Una `autograd.Function` scritta da te
  - In `experiments/03_my_linear.py`: `MyLinear.forward(ctx, x, W, b)` salva
    `x` e `W`; `backward` restituisce `grad_x = g @ W`, `grad_W = gᵀ @ x`,
    `grad_b = g.sum(0)`.
  - **Verifica**: `torch.autograd.gradcheck` in float64 restituisce `True`.

- [ ] **F2.11** · ⏱ 5 min · 📍 Win 🌐 — Commit
  - `git commit -s -m "docs(experiments): backprop and bf16 fundamentals"`, poi push.
  - **Verifica**: su GitHub si vede `experiments/`.

---

## F3 — Simulazione dell'intuizione (solo CPU)

- [ ] **F3.01** · ⏱ 15 min · 📍 Win — Funzione `round_bf16(t)`
  - In `experiments/04_split_sim.py`: `t.to(torch.bfloat16).to(torch.float32)`.
  - **Verifica**: `round_bf16(torch.tensor([1.0 + 2**-10]))` restituisce `1.0`.

- [ ] **F3.02** · ⏱ 30 min · 📍 Win — `SimNpuLinear` (autograd.Function)
  - Il forward arrotonda **input e pesi** a bf16, calcola, arrotonda
    l'output a bf16 e salva per il backward l'input già arrotondato.
  - Il backward lavora in fp32 normale.
  - **Verifica**: `gradcheck` non vale per via del bf16. Controlla invece che
    i gradienti differiscano da quelli fp32 per meno del 2%.

- [ ] **F3.03** · ⏱ 20 min · 📍 Win 🌐 — Caricare MNIST
  - `torchvision.datasets.MNIST(root="data", download=True)` con un
    DataLoader a batch 64.
  - **Verifica**: un batch ha forma `[64, 1, 28, 28]`.

- [ ] **F3.04** · ⏱ 30 min · 📍 Win — Baseline fp32
  - MLP 784 → 256 → 10 (ReLU), SGD con `lr = 0.05`, 3 epoche, seme fisso.
  - **Verifica**: accuratezza sul test set ≥ 96%; annota il valore.

- [ ] **F3.05** · ⏱ 20 min · 📍 Win — Variante "intuizione"
  - Stessa rete con `SimNpuLinear`, pesi master fp32, stesso seme.
  - **Verifica**: accuratezza annotata.

- [ ] **F3.06** · ⏱ 20 min · 📍 Win — Variante "sbagliata"
  - Pesi tenuti **solo** in bf16 (dopo ogni `step()`, i pesi si arrotondano).
  - **Verifica**: accuratezza annotata. Ti aspetti che sia peggiore.

- [ ] **F3.07** · ⏱ 20 min · 📍 Win — Grafico delle tre curve di loss
  - **Verifica**: `experiments/split_sim_loss.png` contiene tre curve
    leggibili.

- [ ] **F3.08** · ⏱ 20 min · 📍 Win — Scrivere i risultati
  - In `experiments/RISULTATI.md`: tabella con le tre accuratezze, grafico e
    3-5 righe di conclusione.
  - **Verifica**: la variante "intuizione" è entro 0,5 punti dalla baseline.
    Se non lo è, **fermati e analizza** prima di proseguire.

- [ ] **F3.09** · ⏱ 5 min · 📍 Win 🌐 — Commit
  - `feat(experiments): simulate NPU-forward/CPU-backward training`
  - **Verifica**: push fatto.

> 🎯 **Checkpoint 1.** Hai la prova numerica che l'idea funziona, prima di
> scrivere una riga di codice per la NPU.

---

## F4 — Ambiente NPU su Windows e primi esempi IRON

**Cosa c'è già sul PC (verificato il 2026-10-07)**

| Pezzo | Stato |
|---|---|
| Driver NPU (`kipudrv`) + runtime XRT (`xrt_coreutil.dll`) | ✅ installati: XRT **2.19.0**, driver 32.0.203.329, firmware 1.0.21.43 |
| La NPU risponde | ✅ `xrt-smi examine` vede "NPU Krackan"; FLM la usa (~61 tok/s) |
| Kernel di AMD in `System32\AMD\*.xclbin` | ⚠️ presenti, ma sono "overlay" chiusi usati da Ryzen AI/ONNX: non si possono programmare da noi |
| XRT SDK (header C++ + `pyxrt` per Python) | ❌ mancante: senza, il nostro codice non può parlare col runtime |
| Compilatore di kernel IRON (`mlir_aie` + Peano) | ❌ mancante: senza, non abbiamo kernel nostri da eseguire |
| Visual Studio (C++/Clang) e CMake | ❌ mancanti |
| Python 3.13 | ✅ 3.13.11 (Miniconda, va bene secondo la guida IRON) |

I test ONNX di aprile (`test_06`) giravano **solo su CPU**: in quell'ambiente
c'erano soltanto i provider `CPUExecutionProvider` e
`AzureExecutionProvider`.

**In sintesi**: la NPU è già utilizzabile da programmi che portano kernel
propri, come FLM. Per eseguirci **i nostri** mancano l'SDK e il compilatore.
L'unico dubbio è il driver: la guida IRON per Windows chiede **XRT ≥ 2.21**
(driver ≥ 32.0.20101.3760) e noi abbiamo la 2.19. Per questo i passi
installano prima gli strumenti, poi **provano col driver attuale** e lo
aggiornano solo se l'esempio fallisce.

- [x] **F4.01** · 📍 Win — Verificare lo stato attuale
  - Fatto da Claude: vedi la tabella qui sopra.

- [x] **F4.02** · ⏱ 30-45 min · 📍 Win 🌐 (admin) — Installare Visual Studio Community
  - `winget install -e --id Microsoft.VisualStudio.Community` (richiede la
    conferma UAC), poi dal Visual Studio Installer → *Modifica* aggiungi:
    - il carico di lavoro "Sviluppo di applicazioni desktop con C++";
    - nei componenti singoli: Windows 11 SDK, "Strumenti CMake C++ per
      Windows", "Compilatore C++ Clang per Windows", "Supporto MSBuild per il
      set di strumenti LLVM (clang-cl)".
  - Occupa circa 10 GB.
  - **Verifica**: dal menu Start apri "Developer PowerShell for VS"; lì
    `cl` e `clang-cl --version` rispondono.

- [x] **F4.03** · ⏱ 5 min · 📍 Win 🌐 — Installare CMake
  - `winget install -e --id Kitware.CMake`
  - **Verifica**: `cmake --version` ≥ 3.28 (in un terminale nuovo).

- [x] **F4.04** · ⏱ 10 min · 📍 Win 🌐 — Installare l'XRT SDK per Windows
  - Scarica `https://github.com/Xilinx/XRT/releases/download/2.21.75/xrt_windows_sdk.zip`
    ed estrailo in `C:\Xilinx\XRT`. Non serve l'admin: è solo una cartella.
  - **Verifica**: esistono `C:\Xilinx\XRT\include\xrt\xrt_device.h` e un
    file `pyxrt*.pyd`.

- [x] **F4.05** · ⏱ 15 min · 📍 Win 🌐 — Clonare `mlir-aie`
  - `mkdir C:\dev; cd C:\dev; git clone --recurse-submodules https://github.com/Xilinx/mlir-aie.git`
  - **Verifica**: `C:\dev\mlir-aie\programming_examples` esiste.

- [x] **F4.06** · ⏱ 20 min · 📍 DevPS 🌐 — Setup di IRON
  - In "Developer PowerShell for VS", con il Python 3.13 di Miniconda (non
    il `.venv` di splitgrad):
    ```powershell
    cd C:\dev\mlir-aie
    python utils\iron_setup.py
    .\iron_env.ps1
    ```
  - **Verifica**: nessun errore; `python -c "import aie; import pyxrt"`
    funziona.

- [x] **F4.07** · ⏱ 15 min · 📍 DevPS — **Primo programma sulla NPU: SAXPY (col driver attuale)**
  - `cd programming_examples\getting_started\01_SAXPY` e `python saxpy.py`
  - Se stampa **PASS!**, il driver 2.19 basta: salta F4.08. 🎉
  - Se fallisce *in compilazione*, il problema è la toolchain: rivedi F4.02-F4.06.
  - Se fallisce *all'esecuzione* (errori di caricamento xclbin o di
    hw_context, oppure "unsupported"), serve il driver nuovo: vai a F4.08.
  - **Verifica**: annota nel *Registro decisioni* l'esito e l'eventuale
    messaggio d'errore.

- [x] **F4.08** · 📍 Win — Aggiornare il driver NPU — **non necessario**: SAXPY passa con XRT 2.19
  - Prima esegui `flm validate` e annota l'esito: dopo l'aggiornamento
    serve a controllare che FLM funzioni ancora.
  - Scegli una delle due fonti:
    - **AMD Software: Adrenalin Edition** (già installato) → *Driver e
      software* → cerca aggiornamenti dei driver di chipset/NPU;
    - la pagina d'installazione di Ryzen AI Software
      (ryzenai.docs.amd.com → *Installation* → *Install NPU Drivers*):
      scarica il pacchetto del driver NPU (serve un account AMD), estrailo
      ed esegui l'installer da un terminale amministratore.
  - Riavvia.
  - **Verifica**: `C:\Windows\System32\AMD\xrt-smi.exe examine` mostra
    XRT ≥ 2.21 e "NPU Krackan", e `flm validate` è ancora OK. Poi ripeti F4.07.

- [x] **F4.09** · ⏱ 30 min · 📍 DevPS — Esempio di moltiplicazione di matrici
  - Entra in `programming_examples\basic\matrix_multiplication\` e leggi il
    README della variante per XDNA 2 / npu2 (dtype bf16); eseguila come
    indicato.
  - **Verifica**: PASS; annota tempo e GFLOPS per almeno 2 dimensioni.

- [ ] **F4.10** · ⏱ 30 min · 📍 Win — Leggere il codice dell'esempio matmul
  - Rispondi per iscritto in `docs/it/appunti-matmul.md`:
    - quali forme sono supportate e che vincoli hanno;
    - dove si trovano xclbin e insts dopo la build;
    - quali argomenti riceve il kernel lato host;
    - che dtype ha l'output.
  - **Verifica**: tutte e quattro le risposte sono scritte.

- [x] **F4.11** · ⏱ 30 min · 📍 Win — `docs/it/setup-windows.md`
  - Tutti i comandi di F4.02-F4.09, con le versioni esatte usate.
  - **Verifica**: seguendo solo il file, potresti rifare il setup da zero.

- [ ] **F4.12** · ⏱ 5 min · 📍 Win 🌐 — Commit
  - **Verifica**: push fatto.

> 🎯 **Checkpoint 2.** Il tuo PC compila ed esegue codice tuo sulla NPU.

---

## F5 — Scheletro del package, build C++, CI e documentazione

*(branch `feat/skeleton`)*

- [x] **F5.01** · ⏱ 20 min · 📍 Win — `pyproject.toml`
  - Usa `build-backend = "scikit_build_core.build"`, con `nanobind` e
    `scikit-build-core` in `build-system.requires`. Dipendenze: `torch`,
    `numpy`. Extra `dev`: `pytest`, `ruff`, `pre-commit`.
  - **Verifica**: il file esiste.

- [x] **F5.02** · ⏱ 10 min · 📍 Win — Package Python minimo
  - `src/<nome>/__init__.py` con `__version__ = "0.1.0"` e
    `from . import _C`.
  - **Verifica**: il file esiste.

- [ ] **F5.03** · ⏱ 30 min · 📍 Win — `CMakeLists.txt` + modulo `_C` vuoto
  - `option(<NOME>_WITH_XRT "Build NPU runtime" ON)`. Il modulo nanobind `_C`
    espone `version()` e `has_xrt()`. Con l'opzione `OFF`, non compila nulla
    di XRT.
  - **Verifica**: il file esiste.

- [ ] **F5.04** · ⏱ 15 min · 📍 DevCmd — Prima build con XRT disattivato
  - `pip install -e ".[dev]" -Ccmake.define.<NOME>_WITH_XRT=OFF`
  - **Verifica**: `python -c "import <nome>; print(<nome>._C.has_xrt())"`
    stampa `False`.

- [ ] **F5.05** · ⏱ 20 min · 📍 DevCmd — Build con XRT attivo
  - `find_path`/`find_library` cercano XRT in `$ENV{XILINX_XRT}` (default
    `C:/Xilinx/XRT`, su Linux `/opt/xilinx/xrt`). Collega `xrt_coreutil`.
  - **Verifica**: `has_xrt()` stampa `True`.

- [x] **F5.06** · ⏱ 15 min · 📍 Win — `.clang-format`, `ruff` e pre-commit
  - `.clang-format` con `BasedOnStyle: LLVM`; regole ruff in `pyproject.toml`;
    `.pre-commit-config.yaml` con ruff e clang-format.
  - **Verifica**: `pre-commit run --all-files` è verde.

- [x] **F5.07** · ⏱ 15 min · 📍 Win — Primo test
  - `tests/test_import.py` verifica `__version__` e `has_xrt()`. In
    `pyproject.toml` registra il marker `npu`.
  - **Verifica**: `pytest -m "not npu"` passa.

- [x] **F5.08** · ⏱ 20 min · 📍 Win — `scripts\check-local.ps1`
  - Esegue in sequenza: `ruff check`, `ruff format --check`, `clang-format`
    (dry-run), `pytest -m "not npu"`. Si ferma al primo errore.
  - **Verifica**: stampa "All local checks passed."

- [x] **F5.09** · ⏱ 30 min · 📍 Win — CI `.github/workflows/ci.yml`
  - Matrice `windows-latest` + `ubuntu-latest`, Python 3.13, build con
    XRT disattivato, ruff e pytest con `-m "not npu"`.
  - **Verifica**: il file esiste.

- [ ] **F5.10** · ⏱ 10 min · 📍 Win 🌐 — PR e prima CI
  - **Verifica**: entrambi i job sono verdi; merge fatto.

- [x] **F5.11** · ⏱ 30 min · 📍 Win — `docs/architecture.md` + `docs/precision.md` (inglese)
  - Traduci §2 e §4 del piano.
  - **Verifica**: i file esistono.

- [ ] **F5.12** · ⏱ 20 min · 📍 Win — `docs/setup-windows.md` (inglese)
  - Parti da `docs/it/setup-windows.md` (F4.10).
  - **Verifica**: il file esiste.

- [x] **F5.13** · ⏱ 15 min/ADR · 📍 Win — ADR in `docs/adr/`
  - [ ] `0001-forward-npu-backward-gpu.md`
  - [ ] `0002-iron-and-xrt.md`
  - [ ] `0003-python-cpp-nanobind.md`
  - [ ] `0004-sim-backend-for-testing.md`
  - [ ] `0005-license-apache-2.md`
  - **Verifica**: 5 file con le sezioni Context, Decision, Consequences.

- [x] **F5.14** · ⏱ 20 min · 📍 Win — `CONTRIBUTING.md` e `CHANGELOG.md`
  - **Verifica**: i file esistono.

- [ ] **F5.15** · ⏱ 10 min · 📍 Win 🌐 — PR della documentazione
  - **Verifica**: CI verde e merge fatto.

---

## F6 — Backend `sim` e `NpuLinear` (simulato) — ✅ SOSTITUITO

> Fatto con un design più generale: `OffloadMode` intercetta le matmul di
> qualsiasi modello invece di sostituire solo `nn.Linear` (ADR 0002). I passi
> sotto restano come riferimento; il codice corrispondente è in
> `src/splitgrad/` e `tests/`.

*(branch `feat/sim-backend`)*

- [ ] **F6.01** · ⏱ 20 min · 📍 Win — `precision/bf16.py`
  - Funzioni `to_bf16(t)` e `bf16_roundtrip(t)` (da F3.01), più
    `relative_error(a, b)`.
  - **Verifica**: test con i casi di F2.08-F2.09.

- [ ] **F6.02** · ⏱ 25 min · 📍 Win — Interfaccia `backends/base.py`
  - Classe astratta `Backend` con:
    - `name`
    - `linear_forward(x, w, b) -> y`
    - `upload_weights(key, w)`
    - `supports(op, shape)`
  - **Verifica**: la classe ha docstring e type hints completi.

- [ ] **F6.03** · ⏱ 20 min · 📍 Win — `backends/sim.py`
  - Implementa il comportamento di F3.02: arrotonda a bf16 input, pesi e
    output.
  - **Verifica**: test contro `torch.nn.functional.linear` con `rtol=1.6e-2`.

- [ ] **F6.04** · ⏱ 15 min · 📍 Win — Scelta del backend
  - `get_backend("sim" | "npu" | "auto")`: con `auto` usa `npu` se
    disponibile, altrimenti `sim` con un warning.
  - **Verifica**: test con `npu` non disponibile → restituisce `sim`.

- [ ] **F6.05** · ⏱ 30 min · 📍 Win — `ops/linear.py`: `NpuLinearFn`
  - Il forward chiama `backend.linear_forward`, salva `x` (arrotondato) e i
    pesi master. Il backward è puro PyTorch sul device di backward.
  - **Verifica**: i gradienti sono entro il 2% di quelli di
    `nn.functional.linear` (test).

- [ ] **F6.06** · ⏱ 20 min · 📍 Win — `nn/layers.py`: `NpuLinear(nn.Module)`
  - Pesi master `nn.Parameter` fp32; il backend arriva dal costruttore.
  - **Verifica**: test con `in = 784, out = 256`, forme corrette.

- [ ] **F6.07** · ⏱ 25 min · 📍 Win — `nn/convert.py`: `convert(model)`
  - Sostituisce ricorsivamente ogni `nn.Linear` con un `NpuLinear`,
    copiandone i pesi.
  - **Verifica**: test: modello convertito con `sim`, output entro le
    tolleranze del modello originale.

- [ ] **F6.08** · ⏱ 30 min · 📍 Win — `train/split_trainer.py` (versione 1)
  - `SplitTrainer(model, optimizer, loss_fn, backward_device="cpu")`.
    `step(x, y)` fa forward, loss, backward e `optimizer.step()`, poi
    `upload_weights` dei pesi aggiornati.
  - **Verifica**: test con 10 passi su dati sintetici; la loss scende.

- [ ] **F6.09** · ⏱ 20 min · 📍 Win — `examples/mlp_mnist.py --backend sim`
  - Rifà F3.05 usando la libreria.
  - **Verifica**: accuratezza uguale a F3.05 (± 0,2).

- [ ] **F6.10** · ⏱ 10 min · 📍 Win 🌐 — PR e merge
  - **Verifica**: CI verde su Windows e Ubuntu.

---

## F7 — Runtime XRT: prima `pyxrt`, poi C++

*(branch `feat/runtime`)*

- [ ] **F7.01** · ⏱ 30 min · 📍 Win — Studiare l'host code dell'esempio matmul
  - Individua in quale ordine l'esempio crea device, carica l'xclbin, crea
    hw_context e kernel, alloca le bo (istruzioni, A, B, C), le sincronizza,
    esegue il run e attende.
  - **Verifica**: sequenza scritta in `docs/it/appunti-xrt.md`.

- [ ] **F7.02** · ⏱ 30 min · 📍 DevCmd — Prototipo `pyxrt`
  - In `experiments/05_pyxrt_matmul.py` lancia il matmul compilato in F4.08
    con `pyxrt` (incluso nell'XRT SDK), usando input da `torch`.
  - **Verifica**: il risultato coincide con `torch.matmul` entro le
    tolleranze bf16.

- [ ] **F7.03** · ⏱ 15 min · 📍 DevCmd — Misurare i tempi del prototipo
  - Tempo di: copia verso la bo, `sync` verso il device, run, `sync` di
    ritorno, copia in uscita.
  - **Verifica**: tabella in `appunti-xrt.md`.

- [ ] **F7.04** · ⏱ 30 min · 📍 Win — C++: classe `Device`
  - In `csrc/runtime/device.{hpp,cpp}`: incapsula `xrt::device(0)`; il
    metodo `name()` legge il nome del device.
  - **Verifica**: compila.

- [ ] **F7.05** · ⏱ 30 min · 📍 Win — C++: classe `Kernel`
  - Carica `xclbin` + `insts.bin`, crea hw_context e `xrt::kernel`. Le
    risorse si liberano con RAII.
  - **Verifica**: compila.

- [ ] **F7.06** · ⏱ 30 min · 📍 Win — C++: classe `Buffer`
  - `xrt::bo` con `write`, `read`, `sync_to_device` e `sync_from_device`.
  - **Verifica**: compila.

- [ ] **F7.07** · ⏱ 25 min · 📍 Win — C++: `Kernel::run(buffers)`
  - Prende gli argomenti nello stesso ordine dell'esempio, avvia il kernel
    e attende la fine.
  - **Verifica**: compila.

- [ ] **F7.08** · ⏱ 30 min · 📍 Win — Binding nanobind
  - Espone `Device`, `Kernel` e `Buffer`. I buffer si scambiano con PyTorch
    tramite il protocollo DLPack / ndarray di nanobind, senza copie inutili.
  - **Verifica**: da Python, `Buffer.write(tensor)` funziona.

- [ ] **F7.09** · ⏱ 20 min · 📍 DevCmd — Test `npu` del runtime
  - `tests/test_runtime_npu.py` (marker `npu`) rifà F7.02 tramite `_C`.
  - **Verifica**: `pytest -m npu` passa sul tuo PC.

- [ ] **F7.10** · ⏱ 15 min · 📍 DevCmd — Confrontare C++ e `pyxrt`
  - **Verifica**: il runtime C++ non è più lento di `pyxrt` (tabella in
    `appunti-xrt.md`).

- [ ] **F7.11** · ⏱ 10 min · 📍 Win 🌐 — PR e merge
  - In CI il codice XRT non viene compilato: la CI deve restare verde.
  - **Verifica**: CI verde.

---

## F8 — Kernel matmul bf16 del progetto

*(branch `feat/kernel-matmul`)*

- [ ] **F8.01** · ⏱ 20 min · 📍 Win — Copiare il design nel repository
  - Copia il design matmul di F4.08 in `kernels/matmul_bf16/`, citando
    nel README provenienza e licenza (Apache-2.0 with LLVM exception).
  - **Verifica**: i file sono presenti con l'attribuzione.

- [ ] **F8.02** · ⏱ 30 min · 📍 Win — Script `scripts\build-kernels.ps1`
  - Compila un design per una lista di forme (M, K, N) e scrive in
    `build/kernels/matmul_bf16/<M>x<K>x<N>/`.
  - **Verifica**: lo script produce xclbin e insts per 784×256 (con le
    dimensioni arrotondate ai multipli richiesti).

- [ ] **F8.03** · ⏱ 25 min · 📍 Win — Registro dei kernel
  - `KernelRegistry` (lato Python) associa ogni forma ai file compilati e
    carica ogni kernel una sola volta (cache).
  - **Verifica**: test: la stessa forma chiesta due volte viene caricata una
    volta sola.

- [ ] **F8.04** · ⏱ 30 min · 📍 Win — Padding automatico
  - Se M, K o N non sono multipli dei tile, aggiungi zeri all'ingresso e
    ritaglia l'uscita.
  - **Verifica**: test `sim` contro `npu` per le forme 1×784×256, 64×784×256
    e 63×785×257.

- [ ] **F8.05** · ⏱ 30 min · 📍 DevCmd — Test di correttezza sulla NPU
  - Prova almeno 6 forme, con valori casuali e casi limite (zeri, valori
    grandi). Tolleranze come in §7 del piano.
  - **Verifica**: `pytest -m npu tests/test_matmul_npu.py` è verde.

- [ ] **F8.06** · ⏱ 30 min · 📍 DevCmd — Benchmark
  - `benchmarks/matmul.py` misura NPU contro `torch` su CPU per 5 forme e
    salva un CSV.
  - **Verifica**: CSV e grafico salvati; annota il punto in cui la NPU
    diventa più veloce della CPU.

- [ ] **F8.07** · ⏱ 15 min · 📍 Win — `docs/kernels.md`
  - Per il kernel matmul: forme supportate, dtype, limiti e come
    ricompilarlo.
  - **Verifica**: il file esiste.

- [ ] **F8.08** · ⏱ 10 min · 📍 Win 🌐 — PR e merge
  - **Verifica**: CI verde.

---

## F9 — `NpuLinear` sulla NPU vera (inferenza)

*(branch `feat/npu-backend`)*

- [ ] **F9.01** · ⏱ 30 min · 📍 Win — `backends/npu.py`: `linear_forward`
  - Fa padding, chiama il kernel matmul tramite il registro e aggiunge il
    bias sulla CPU in fp32 (la prima versione resta semplice).
  - **Verifica**: test `npu` contro `sim` entro le tolleranze.

- [ ] **F9.02** · ⏱ 25 min · 📍 Win — `upload_weights` con cache
  - I pesi in bf16 restano in una bo della NPU; si ricaricano solo quando
    cambiano.
  - **Verifica**: test: due forward consecutivi non ricaricano i pesi.

- [ ] **F9.03** · ⏱ 15 min · 📍 Win — Attivazioni (ReLU) sulla CPU
  - La ReLU tra i layer resta sulla CPU per ora.
  - **Verifica**: il modello MLP completo funziona con `--backend npu`.

- [ ] **F9.04** · ⏱ 20 min · 📍 DevCmd — Inferenza MNIST sulla NPU
  - Carica i pesi addestrati in F6.09 ed esegui
    `examples/mlp_mnist.py --backend npu --eval-only`.
  - **Verifica**: accuratezza uguale a quella del backend `sim` (± 0,1).
    Durante l'esecuzione, in Gestione attività la NPU risulta in uso.

- [ ] **F9.05** · ⏱ 10 min · 📍 Win 🌐 — PR e merge
  - **Verifica**: CI verde.

> 🎯 **Checkpoint 3.** Una rete PyTorch fa inferenza sulla NPU tramite il tuo
> framework.

---

## F10 — Training separato: forward NPU, backward CPU

*(branch `feat/split-training`)*

- [ ] **F10.01** · ⏱ 20 min · 📍 Win — Sincronizzare i pesi dopo `step()`
  - Dopo ogni `optimizer.step()`, `SplitTrainer` converte i pesi master in
    bf16 e chiama `upload_weights`.
  - **Verifica**: test `npu`: dopo uno step, i pesi nella bo coincidono con
    `to_bf16(W_master)`.

- [ ] **F10.02** · ⏱ 25 min · 📍 Win — Profiling per fase
  - `profiling/timers.py` misura `forward_npu`, `to_backward_device`,
    `backward`, `optimizer_step` e `weight_sync`, con esportazione in CSV.
  - **Verifica**: test con il backend `sim`: tutte e cinque le chiavi
    risultano presenti.

- [ ] **F10.03** · ⏱ 30 min · 📍 DevCmd — Primo training sulla NPU
  - `examples/mlp_mnist.py --backend npu --epochs 3`
  - **Verifica**: accuratezza entro 0,5 punti da F3.04 (baseline fp32).

- [ ] **F10.04** · ⏱ 20 min · 📍 DevCmd — Confronto dei tempi
  - Tre configurazioni: tutto su CPU fp32, `sim` e `npu`. Salva il CSV con i
    tempi per fase.
  - **Verifica**: il CSV è in `benchmarks/results/`.

- [ ] **F10.05** · ⏱ 30 min · 📍 Win — Analisi in `benchmarks/RISULTATI.md`
  - Quale fase domina? Quanto pesano `weight_sync` e i trasferimenti? Cosa
    ottimizzare per primo?
  - **Verifica**: almeno 5 righe di conclusioni basate sui numeri.

- [ ] **F10.06** · ⏱ 10 min · 📍 Win 🌐 — PR, merge e tag `v0.0.1` (interno)
  - **Verifica**: tag presente su GitHub.

> 🎯 **Checkpoint 4.** La tua intuizione gira sull'hardware vero, con numeri
> misurati.

---

## F11-F16 — Fasi successive

Prima di iniziare ognuna, va espansa in passi da 5-30 minuti con il formato
qui sopra (passo **F1x.00**, 30 min).

**F11 — La tua GPU per il backward (~8 h)**
Il framework accetta già qualsiasi device (`device="directml"`, `"cuda"`,
...). Resta da far funzionare la 860M:
1. Crea un `.venv-dml` separato: `torch-directml` richiede una versione di
   PyTorch precisa, più vecchia della 2.14.
2. Controlla che `splitgrad.resolve_device("directml")` restituisca il device.
3. Esegui `pytest` con il device DirectML. Nota: `TorchDispatchMode` con
   tensori DirectML (`privateuseone`) va verificato.
4. Esegui `examples/train_mnist.py --device directml` per le 4 architetture
   e annota velocità e accuratezza.
5. Sulla chiavetta Ubuntu, prova ROCm con override dell'architettura per
   `gfx1152`; misura.
6. Scrivi la decisione in `docs/adr/0005-gpu-for-860m.md`.
7. Aggiungi in CI un test che usa `device="meta"`/`"cpu"` per verificare che
   nessun tensore sia vincolato alla CPU.

**F12 — Profiling e pipelining (~10 h)**
1. Misura i watt (strumenti AMD o HWiNFO su Windows) per fase.
2. Sync dei pesi asincrona.
3. Pipelining: forward del batch *k+1* sulla NPU durante il backward del
   batch *k* (pesi vecchi di 1 passo).
4. Confronto di convergenza e velocità con la versione sequenziale.

**F13 — Architetture sull'hardware vero (~15 h)**
Con il backend `sim` MLP, CNN, LSTM e Transformer funzionano già (vedi la
tabella in `docs/precision.md`). Sulla NPU vera:
1. Kernel IRON per matmul batch (`bmm`), usato dall'attention.
2. Convoluzioni: misura se l'im2col sulla NPU conviene o se serve un kernel
   di convoluzione dedicato.
3. LSTM: le matmul ricorrenti sono piccole. Imposta `OffloadPolicy(min_flops=...)`
   misurando la soglia in cui la NPU conviene.
4. Kernel IRON per GELU, softmax e layernorm, per ridurre i trasferimenti.
5. Inferenza di DistilGPT2 sulla NPU; confronto con i tuoi numeri CPU di
   aprile (37,8 tok/s).

**F14 — Linux, community, `v0.1.0` (~10 h)**
1. Chiavetta Ubuntu: driver `amdxdna` + XRT (`libxrt-npu2`, `amdxdna-dkms`)
   e setup IRON per Linux.
2. `pytest -m npu` su Linux; scrivere `docs/setup-linux.md`.
3. CI con release dei wheel.
4. Checklist pre-pubblicazione (email, binari, segreti).
5. Repository pubblico.
6. Proporre i kernel o un esempio come PR a `mlir-aie`; post sulla community
   (forum AMD, Reddit r/LocalLLaMA).

**F15 — Backend `torch.compile`**
Un backend Dynamo che riceve il grafo FX e sostituisce in automatico i
`linear`/`matmul` compatibili, con ripiego sulla CPU.

**F16 — Ricerca**
Forward in int8, pesi "stale" per più passi, modelli più grandi, training di
un piccolo transformer.

---

## Registro decisioni

| Data | Decisione | Valore |
|---|---|---|
| 2026-10-07 | Direzione | Framework sopra PyTorch: forward su NPU (bf16), backward su GPU/CPU (fp32), pesi master fp32 |
| 2026-10-07 | Linguaggi | Python + C/C++ (nanobind, XRT, IRON) |
| 2026-10-07 | Hardware | NPU Krackan `1022:17f0`, Radeon 860M (`gfx1152`), 32 GB RAM condivisa |
| 2026-10-07 | Stato driver | XRT 2.19.0, driver NPU 32.0.203.329, firmware 1.0.21.43 (da aggiornare, F4.01) |
| 2026-10-07 | Nome (F0.02) | `splitgrad` |
| 2026-10-07 | Licenza (F0.04) | Apache-2.0: uso libero, anche commerciale, con obbligo di conservare copyright e file `NOTICE` (attribuzione al progetto e all'autore) |
| 2026-10-08 | Esito di SAXPY col driver XRT 2.19 (F4.07) | PASS, con XRT SDK 2.21.75 + mlir-aie v1.4.4. Matmul bf16→f32 1024³ su 8 colonne: 1,92 TFLOPS sulla NPU, 1,96 ms end-to-end (CPU: 4,89 ms). Dettagli in `setup-windows.md` |
| | Email noreply (F0.05) | |
| | Accuratezze simulazione F3 (fp32 / intuizione / sbagliata) | |
| | XRT dopo l'aggiornamento (F4.01) | |
| | Accuratezza training su NPU (F10.03) | |

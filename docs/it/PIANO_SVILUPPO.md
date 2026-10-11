# Piano di Sviluppo — Training eterogeneo NPU + GPU sopra PyTorch

> Nome provvisorio del package: **`splitgrad`** (confermalo o cambialo al
> passo F0.02). Nel documento, `<nome>` indica il nome definitivo.
> I passi operativi sono in [`TIMELINE.md`](./TIMELINE.md).

## Stato (2026-10-07)

| Cosa | Stato |
|---|---|
| Framework Python con intercettazione delle matmul per qualsiasi architettura | ✅ 53 test verdi |
| Backend `sim` (NPU emulata in bf16) e `reference` (fp32 esatto) | ✅ |
| MLP, CNN, RNN/LSTM/GRU, Transformer | ✅ addestrabili con il forward intercettato |
| MNIST: confronto fp32 esatto / bf16 emulato (1 epoca, 1 seed) | ✅ MLP 96,15 / 96,28%; CNN 98,10 / 98,11%; LSTM 96,77 / 96,85%; Transformer 91,27 / 90,72% (vedi `docs/precision.md`) |
| Backend NPU reale (XRT + kernel IRON) | ⏳ fasi F4, F7-F9 |
| Backward sulla GPU 860M | ⏳ fase F11 |

**Requisiti confermati dall'utente**
1. Usare almeno la propria GPU (Radeon 860M), con la possibilità di
   supportarne altre.
2. Addestrare qualsiasi architettura: MLP, reti piccole, RNN/LSTM, CNN,
   Transformer.

## 1. Obiettivo

Un framework Python/C++ che si aggancia a **PyTorch** e divide il lavoro tra
gli acceleratori del PC:

- **NPU** (XDNA 2): **forward pass**
- **GPU** (Radeon 860M, oppure CPU finché la GPU non è utilizzabile):
  **loss, backward e aggiornamento dei pesi**

All'utente basta cambiare due righe del proprio codice PyTorch:

```python
import <nome>
model = <nome>.convert(model)              # i nn.Linear diventano NpuLinear
trainer = <nome>.SplitTrainer(model, optimizer, backward_device="cpu")
for x, y in loader:
    loss = trainer.step(x, y)              # forward su NPU, backward su GPU/CPU
```

Obiettivi secondari:
- inferenza pura sulla NPU con lo stesso codice;
- contribuire kernel ed esempi aperti alla community (Linux in particolare).

---

## 2. La tua intuizione, analizzata

### 2.1 Il ciclo di un passo di training

```
          ┌─────────────────────── GPU / CPU (fp32) ───────────────────────┐
          │  W_master (fp32)                                               │
          │      │ (1) cast fp32 → bf16                                    │
          └──────┼─────────────────────────────────────────────────────────┘
                 ▼
          ┌─────────────────────── NPU (bf16) ─────────────────────────────┐
          │ (2) forward: z₁ = W₁x, a₁ = act(z₁), z₂ = W₂a₁, ...  → ŷ       │
          │     salva le attivazioni a_l (e z_l) di ogni layer            │
          └──────┼─────────────────────────────────────────────────────────┘
                 │ (3) ŷ, a_l, z_l   bf16 → fp32 (conversione esatta)
                 ▼
          ┌─────────────────────── GPU / CPU (fp32) ───────────────────────┐
          │ (4) loss(ŷ, y), backward: ∂L/∂W_l = δ_l · a_{l-1}ᵀ             │
          │ (5) optimizer.step() su W_master (fp32)                        │
          └──────┼─────────────────────────────────────────────────────────┘
                 └──► torna a (1)
```

L'idea è valida. È parente stretta del **mixed precision training**
(forward in bassa precisione, pesi "master" in fp32), che è lo standard
dell'industria. La novità è eseguire le due metà su **due acceleratori
diversi**. Su un APU questo è particolarmente interessante: NPU, GPU e CPU
**condividono la stessa RAM**, quindi i "trasferimenti" (punti 1 e 3) non
passano da un bus PCIe come su un PC con GPU dedicata.

### 2.2 Tre correzioni ai tipi di dato (importanti)

| Cosa pensavi | Com'è davvero | Conseguenza |
|---|---|---|
| NPU in float32 | La NPU XDNA 2 calcola nativamente in **bf16** e in interi (int8/int4), più formati a blocchi. **Non ha moltiplicazioni fp32 native** | Forward in **bf16**: mantiene il range dell'fp32 ma solo 8 bit di precisione (errore relativo ~0,4%) |
| GPU in float64 | La 860M (e qualsiasi GPU consumer) è lentissima in fp64. Il training PyTorch usa **fp32** | Backward in **fp32**. L'fp64 non serve |
| "Tagliamo i numeri, non fa niente" | Vero **solo per la copia dei pesi sulla NPU**. Se tagli anche i pesi master, gli aggiornamenti piccoli spariscono: in bf16, `1.0 + 0.0001 = 1.0`, il cosiddetto *swamping* | I pesi master **restano fp32** e si tagliano a bf16 solo quando si copiano sulla NPU (punto 1) |

La conversione bf16 → fp32 (punto 3) è **esatta**: si aggiungono zeri.
Quella fp32 → bf16 (punto 1) arrotonda, con *round-to-nearest-even*.

### 2.3 Cosa serve davvero perché funzioni

1. **Le attivazioni vanno salvate.** Il backward di ogni layer ha bisogno
   dell'input del layer (`a_{l-1}`) e, per le funzioni non lineari, del valore
   prima dell'attivazione (`z_l`). La NPU deve restituirli, non solo ŷ.
   Costo: memoria proporzionale a batch × larghezza × numero di layer.
2. **Il gradiente è quello del forward in bf16.** Il backward usa le
   attivazioni calcolate dalla NPU, quindi i conti tornano. Non ricalcolare il
   forward sulla GPU, altrimenti perdi il vantaggio.
3. **Le operazioni delicate restano in fp32.** Loss, softmax finale e
   normalizzazioni partono sulla GPU/CPU; si spostano sulla NPU solo dopo
   averne misurato l'errore.
4. **Si parte da modelli senza Dropout e BatchNorm** (casualità e statistiche
   complicano il forward separato): prima MLP, poi transformer piccoli.

### 2.4 Il limite di velocità da conoscere subito

Il backward costa circa **2 volte** il forward. Se forward e backward vanno in
sequenza, la NPU accelera al massimo ~1/3 del lavoro.

Il guadagno vero arriva con il **pipelining**: mentre la GPU fa il backward del
batch *k*, la NPU fa già il forward del batch *k+1*, con pesi vecchi di un
passo (la tecnica si chiama *stale weights* ed è nota in letteratura, per
esempio PipeDream). Il tempo di un passo diventa allora
`max(forward NPU, backward GPU)` invece della somma.

C'è anche un secondo vantaggio, misurabile: **energia**. La NPU consuma molto
meno della GPU per la stessa operazione.

**Il progetto deve misurare tutto questo**: tempi per fase, trasferimenti,
sincronizzazione dei pesi, watt. Se il risultato è "non conviene", è comunque
un risultato utile da pubblicare.

### 2.5 La GPU: la tua e quelle degli altri

Il backward è PyTorch puro, quindi **funziona su qualsiasi GPU supportata da
PyTorch senza codice aggiuntivo**:
- `cuda`: NVIDIA, e AMD tramite ROCm;
- `xpu`: Intel;
- `mps`: Apple;
- `directml`: qualsiasi GPU DirectX 12 su Windows.

`splitgrad.resolve_device("auto")` le prova in quest'ordine (ADR 0004).
Il problema riguarda solo **la tua** 860M.

La tua Radeon 860M è `gfx1152` e **non è supportata ufficialmente** da ROCm
per PyTorch su Windows: ROCm 7.2.1 supporta solo `gfx1150` e `gfx1151`.
Strategia:
1. **Fasi F1-F10**: il ruolo "GPU" lo fa la **CPU**. Tutta l'architettura è
   indipendente dal dispositivo (`backward_device="cpu"`).
2. **Fase F11**: una prova mirata di due strade, confrontate:
   - `torch-directml` su Windows (DirectX 12, funziona su qualsiasi GPU, ma
     è in manutenzione e non copre tutti gli operatori);
   - ROCm su Linux (chiavetta USB) con override non ufficiale dell'architettura.
3. Se nessuna delle due regge: CPU per il backward, oppure una GPU supportata
   in futuro. Il framework non cambia.

---

## 3. Stack tecnico

| Livello | Tecnologia | Note |
|---|---|---|
| API utente | **Python** + PyTorch | `torch.autograd.Function`, `nn.Module`, in seguito un backend `torch.compile` |
| Runtime host | **C++17** + **XRT** (`xrt::device`, `xrt::bo`, `xrt::kernel`), esposto a Python con **nanobind** | Prototipo prima con `pyxrt` (Python), poi C++ |
| Kernel NPU | **IRON / MLIR-AIE** (descrizione del design in Python, kernel per i core AIE in C++) | Compilati in `.xclbin` + file di istruzioni |
| Build | **CMake** + **scikit-build-core** (`pip install -e .`) | Opzione `WITH_XRT=OFF` per compilare senza NPU (CI) |
| Test | **pytest** (+ `torch.testing.assert_close` con tolleranze bf16) | Marker `npu` per i test che richiedono l'hardware |
| Qualità | **ruff** (Python), **clang-format** (C++), pre-commit, GitHub Actions | |

**Perché funziona su Windows.** `mlir-aie` ha una guida per **Windows 11
nativo**: compila ed esegue sulla NPU senza WSL. Requisiti:
- driver NPU con XRT ≥ 2.21;
- Visual Studio 2022/2026 con C++ e Clang;
- Python **3.13**;
- XRT SDK per Windows in `C:\Xilinx\XRT`.

**Stato attuale del PC (verificato il 2026-10-07):**
- XRT **2.19.0**, driver NPU 32.0.203.329, firmware 1.0.21.43: **va aggiornato** (passo F4.01);
- NPU "Krackan";
- Python di Miniconda presente;
- CMake e `gh` assenti.

---

## 4. Architettura del framework

```
 codice utente PyTorch
        │  <nome>.convert(model) / SplitTrainer
        ▼
┌─────────────────────────────────────────────────────────────────────┐
│ nn/         NpuLinear, NpuMLP, convert()        (sostituisce i layer)│
│ train/      SplitTrainer: sync pesi, step, pipelining (in seguito)   │
│ ops/        autograd.Function: forward → backend, backward → torch   │
│ precision/  cast fp32↔bf16 (RNE), misure d'errore                    │
│ profiling/  tempi per fase, export CSV                               │
├─────────────────────────────────────────────────────────────────────┤
│ backends/   interfaccia Backend                                     │
│   ├── sim   PyTorch su CPU che emula l'arrotondamento bf16          │
│   │         (default nei test e in CI: nessun hardware richiesto)   │
│   └── npu   runtime reale ─────────────┐                            │
└────────────────────────────────────────┼────────────────────────────┘
                                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│ csrc/  (C++)  Device, KernelRegistry (xclbin), BufferPool (xrt::bo), │
│               run(); binding nanobind → modulo Python <nome>._C      │
├─────────────────────────────────────────────────────────────────────┤
│ kernels/  design IRON per operazione: matmul_bf16, gelu, softmax...  │
│           → build/kernels/<op>/<forma>/{final.xclbin, insts.bin}     │
└─────────────────────────────────────────────────────────────────────┘
                     XRT  →  driver NPU (Windows / amdxdna su Linux)
```

**L'idea chiave (aggiornata: funziona con qualsiasi architettura).** Invece
di riscrivere ogni tipo di layer, `OffloadMode` (un `TorchDispatchMode`)
intercetta **sotto autograd** le operazioni che fanno quasi tutti i calcoli:
`mm`, `addmm` (layer lineari), `bmm`, `baddbmm` (attention) e `convolution`
(CNN, calcolata come im2col + matmul). Così:
- nel forward queste operazioni vanno al backend (la NPU);
- autograd registra il grafo come al solito, quindi `loss.backward()`
  (eseguito fuori dal mode) calcola i gradienti con le formule standard di
  PyTorch, sul dispositivo di backward;
- le operazioni elemento per elemento (attivazioni, norm, softmax), che
  pesano poco, restano sul dispositivo di backward.

Due casi richiedono un aiuto, perché usano kernel "fusi" che nascondono le
matmul:
- l'attention fusa (flash) viene forzata sul percorso "math";
- LSTM/GRU/RNN vengono sostituiti da `DecomposedRNN`, che usa gli stessi
  parametri (ADR 0002).

In questo modo PyTorch gestisce tutto il resto (autograd, optimizer,
scheduler) e il framework resta piccolo.

**Il backend `sim`** rende sviluppabile e testabile ovunque (CI, WSL, altri
PC) tutta la logica Python: arrotonda a bf16 come la NPU, ma calcola su CPU.
I test confrontano `sim` con `npu` per dimostrare che si comportano allo
stesso modo.

---

## 5. Struttura del repository

```
<nome>/
├── .github/workflows/ci.yml        Windows + Ubuntu: ruff, clang-format, build (WITH_XRT=OFF), pytest -m "not npu"
├── src/splitgrad/                  package Python (✅ esiste)
│   ├── __init__.py
│   ├── offload.py  OffloadMode: intercetta le matmul del forward
│   ├── backends/   (base.py, sim.py, reference.py, npu.py)
│   ├── nn/         (recurrent.py: DecomposedRNN, convert.py)
│   ├── train/      (trainer.py: SplitTrainer)
│   ├── precision.py  device.py  profiling.py
├── csrc/                           C++: runtime XRT + binding nanobind
│   ├── runtime/    (device.hpp/.cpp, buffer.hpp/.cpp, kernel.hpp/.cpp)
│   └── bindings.cpp
├── kernels/                        design IRON
│   └── matmul_bf16/  (design.py, README.md, test_kernel.py)
├── tests/                          pytest (sim sempre, npu con il marker)
├── experiments/                    script di studio e simulazione (F2-F3)
├── benchmarks/                     misure riproducibili (CSV + grafici)
├── examples/                       mlp_mnist.py, distilgpt2_infer.py
├── docs/
│   ├── architecture.md  precision.md  setup-windows.md  setup-linux.md  kernels.md
│   ├── adr/                        decisioni architetturali
│   └── it/                         piano, timeline, appunti (italiano)
├── scripts/  (check-local.ps1, build-kernels.ps1)
├── CMakeLists.txt  pyproject.toml  .clang-format  .pre-commit-config.yaml
├── .editorconfig  .gitattributes  .gitignore
├── README.md  CONTRIBUTING.md  CHANGELOG.md  LICENSE
```

---

## 6. Ambienti

| Ambiente | Ruolo |
|---|---|
| **Windows 11** (principale) | Tutto: sviluppo, compilazione dei kernel IRON, esecuzione sulla NPU, test, benchmark |
| **GitHub Actions** | Test col backend `sim` su Windows e Ubuntu (nessuna NPU) |
| **Chiavetta USB Ubuntu** | Verifica su Linux (driver `amdxdna` + XRT), prova ROCm per la GPU, contributi alla community Linux |
| WSL2 | Opzionale: utile solo per verificare che il package compili su Linux senza riavviare |

---

## 7. Best practice

- **Correttezza prima della velocità.** Ogni kernel NPU ha un test che lo
  confronta con PyTorch su CPU con tolleranze dichiarate (bf16:
  `rtol=1.6e-2`). Nessuna ottimizzazione entra senza il suo test.
- **Misurare sempre.** Ogni esperimento produce un CSV in `benchmarks/` con
  data, versione del driver, forme dei tensori e tempi per fase. Niente
  numeri "a memoria".
- **Python tipizzato** (type hints) e lint con `ruff`; C++17 con RAII e
  formattazione `clang-format`; nessun `new`/`delete` manuale.
- **Interfacce piccole.** Il `Backend` ha pochi metodi; aggiungere una
  operazione significa: kernel IRON + metodo del backend + test + autograd
  Function.
- **Git**: Conventional Commits, branch per funzionalità con PR e CI verde,
  SemVer, CHANGELOG, email noreply di GitHub. Repository **privato** fino
  al rilascio `v0.1.0`.
- **Niente binari nel repository**: niente `.xclbin` compilati, né modelli,
  né dataset. Si rigenerano con gli script.
- **Licenza**: proposta **Apache-2.0**, coerente con `mlir-aie` (Apache-2.0
  with LLVM exception) e compatibile con PyTorch (BSD-3). Include la
  protezione sui brevetti.

---

## 8. Rischi

| Rischio | Mitigazione |
|---|---|
| L'intuizione non converge in bf16 | Verificato **prima** di toccare l'hardware, con la simulazione (fase F3) |
| La GPU 860M non è utilizzabile per il backward | Architettura indipendente dal dispositivo; CPU come ripiego (§2.5) |
| Toolchain IRON su Windows fragile o in evoluzione | Versioni fissate in `docs/setup-windows.md`; chiavetta Linux come alternativa |
| Il kernel matmul IRON richiede forme multiple dei tile | Padding automatico nel backend e test sulle forme "scomode" |
| La sincronizzazione dei pesi (fp32 → bf16 → layout NPU) a ogni passo costa troppo | Misurata separatamente (F10); poi ottimizzata: conversione sulla GPU, sync ogni *k* passi |
| Nessun guadagno di velocità | Pipelining (F12), misura dell'energia; un risultato negativo ben documentato resta pubblicabile |
| Progetto troppo grande | Ogni fase chiude con un risultato a sé (4 checkpoint prima della GPU) |

---

## 9. Cosa studiare

| Argomento | Quando | Risorsa |
|---|---|---|
| Backpropagation a mano (MLP) | F2 | Capitoli su backprop di "Neural Networks and Deep Learning" (Nielsen, gratuito online) |
| Formati numerici: fp32, bf16, arrotondamento | F2 | Esperimenti in F2; articolo "A Study of BFLOAT16 for Deep Learning Training" |
| Mixed precision training | F3 | Articolo "Mixed Precision Training" (Micikevicius et al., 2017) |
| `torch.autograd.Function` | F2-F6 | Documentazione PyTorch, sezione "Extending PyTorch" |
| Architettura AIE e programmazione IRON | F4-F8 | `mlir-aie/programming_guide` + "architecture cheatsheet" |
| XRT (device, buffer object, kernel) | F7 | Documentazione XRT, host code degli esempi `mlir-aie` |
| C++ moderno + CMake + nanobind | F5-F7 | Documentazione di nanobind e scikit-build-core |
| Pipeline parallelism / stale weights | F12 | Articolo "PipeDream" (Narayanan et al., 2019) |

---

## 10. Glossario

- **Forward / backward**: calcolo dell'output / calcolo dei gradienti.
- **Attivazioni**: valori intermedi del forward, necessari al backward.
- **Pesi master**: copia fp32 dei pesi, l'unica che l'optimizer aggiorna.
- **bf16 (bfloat16)**: 16 bit, stesso range dell'fp32, 8 bit di precisione.
- **RNE**: arrotondamento al pari più vicino, quello usato nella conversione
  fp32→bf16.
- **Swamping**: un aggiornamento troppo piccolo rispetto al peso si perde
  nell'arrotondamento.
- **IRON / MLIR-AIE**: toolchain open source di AMD per programmare i core
  AIE della NPU.
- **xclbin / insts.bin**: binario di configurazione della NPU / sequenza di
  istruzioni per lanciarlo.
- **XRT**: runtime AMD per caricare xclbin, allocare buffer (`bo`) e lanciare
  kernel.
- **BO (buffer object)**: memoria condivisa tra CPU e NPU.
- **nanobind**: libreria per esporre codice C++ a Python.
- **autograd.Function**: classe PyTorch con `forward` e `backward` scritti da
  te.
- **Backend sim**: emulazione software della NPU (arrotondamento bf16 su CPU).
- **Pipelining**: sovrapporre forward e backward di batch diversi.
- **Stale weights**: forward eseguito con pesi vecchi di uno o più passi.

---

## Fonti (verificate il 2026-10-07)

- [mlir-aie / IRON](https://github.com/Xilinx/mlir-aie) e [guida Windows nativa](https://github.com/Xilinx/mlir-aie/blob/main/docs/buildHostWinNative.md)
- [Compatibilità ROCm per Ryzen su Windows](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html)
- [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM) (riferimento per le prestazioni LLM sulla NPU)

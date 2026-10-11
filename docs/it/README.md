# splitgrad — Guida completa

*splitgrad di Gianfranco Semeraro — Apache-2.0*

Questa guida spiega come installare splitgrad da zero, come usarlo per
addestrare **qualsiasi rete** (le tue future reti comprese) e come estenderlo.
Ogni comando è stato eseguito e verificato su un HP OmniBook 5 16 (Ryzen AI 7
350, NPU XDNA 2 "Krackan", Radeon 860M, Windows 11).

**Indice**
1. [Cos'è e come funziona](#1-cosè-e-come-funziona)
2. [I due ambienti](#2-i-due-ambienti)
3. [Installazione da zero](#3-installazione-da-zero)
4. [Verificare che tutto funzioni](#4-verificare-che-tutto-funzioni)
5. [Addestrare una nuova rete: la ricetta](#5-addestrare-una-nuova-rete-la-ricetta)
6. [Le opzioni, una per una](#6-le-opzioni-una-per-una)
7. [Cosa finisce sulla NPU e come controllarlo](#7-cosa-finisce-sulla-npu-e-come-controllarlo)
8. [Scegliere la configurazione più veloce](#8-scegliere-la-configurazione-più-veloce)
9. [Uso avanzato: ciclo di training scritto a mano](#9-uso-avanzato-ciclo-di-training-scritto-a-mano)
10. [Estendere splitgrad](#10-estendere-splitgrad)
11. [Test, qualità e benchmark](#11-test-qualità-e-benchmark)
12. [Risultati misurati e limiti noti](#12-risultati-misurati-e-limiti-noti)
13. [Risoluzione dei problemi](#13-risoluzione-dei-problemi)
14. [Mappa del repository](#14-mappa-del-repository)

---

## 1. Cos'è e come funziona

splitgrad divide ogni passo di training tra due dispositivi:

```
pesi master fp32 (GPU/CPU) ──copia bf16──► NPU
                                            │ forward: le moltiplicazioni di matrici
                                            ▼
loss + backward + optimizer (GPU/CPU, fp32) ◄── attivazioni
```

- **Forward**: le moltiplicazioni di matrici (layer lineari, convoluzioni,
  attention, gate delle LSTM) vanno al *backend*:
  - `npu`: la NPU vera;
  - `sim`: un'emulazione software dei suoi numeri;
  - `reference`: il calcolo esatto, usato come confronto.
- **Backward e optimizer**: PyTorch standard sul *device*: `cuda` (GPU NVIDIA
  o AMD con ROCm), `cpu`, `xpu`, `mps`.
- **Precisione**: la NPU moltiplica in bf16 e accumula in fp32, mentre pesi e
  gradienti restano sempre in fp32. Dettagli in [`../precision.md`](../precision.md).

Funziona con qualsiasi modello, senza riscriverlo. splitgrad intercetta le
operazioni di PyTorch *sotto* l'autograd (`TorchDispatchMode`), quindi il
backward resta quello originale di PyTorch. Unica eccezione: LSTM, GRU e RNN
usano kernel "fusi" e vengono sostituiti in automatico da una versione
equivalente (`DecomposedRNN`) che usa **gli stessi parametri**.
Architettura: [`../architecture.md`](../architecture.md).

---

## 2. I due ambienti

| Ambiente | A cosa serve | Backend disponibili | Python |
|---|---|---|---|
| **`.venv`** (nel progetto) | Sviluppo, test, CI. Gira su qualsiasi PC, anche senza NPU | `sim`, `reference` | 3.11+ (qui 3.13) |
| **`ironenv`** (in `C:\dev\mlir-aie`) | NPU vera + GPU 860M | `npu`, `sim`, `reference` | **3.13** (obbligatorio per `pyxrt`) |

Il codice è lo stesso: splitgrad è installato in modalità modificabile
(`pip install -e`) in entrambi, quindi ogni modifica ai sorgenti vale subito
in tutti e due.

---

## 3. Installazione da zero

### 3.1 Ambiente di sviluppo (`.venv`), senza NPU

```powershell
cd C:\percorso\splitgrad
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,examples]"
```

### 3.2 Ambiente NPU + GPU (`ironenv`)

Procedura completa, con i problemi incontrati e le loro soluzioni, in
[`setup-windows.md`](setup-windows.md). In breve:

1. **Strumenti di compilazione**: installa Visual Studio Community (componenti
   C++) e CMake.
   ```powershell
   winget install -e --id Microsoft.VisualStudio.Community
   ```
   ```powershell
   winget install -e --id Kitware.CMake
   ```
2. **XRT SDK**: scarica il pacchetto **precompilato**
   (`xrt_windows_sdk.zip` 2.21.75 dalle Releases di Xilinx/XRT), non i
   sorgenti, ed estrailo in `C:\Xilinx\xrt_sdk_2.21.75`.
3. **IRON sul tag di release** (così il pacchetto installato combacia con il
   codice):
   ```powershell
   git clone --recurse-submodules https://github.com/Xilinx/mlir-aie.git C:\dev\mlir-aie
   cd C:\dev\mlir-aie
   git checkout v1.4.4
   git submodule update --init --recursive
   <miniconda>\python.exe utils\iron_setup.py --xrt-root C:\Xilinx\xrt_sdk_2.21.75\xrt_sdk\xrt
   ```
4. **PyTorch con ROCm per la Radeon 860M** (`gfx1152`) e splitgrad, dentro
   `ironenv`:
   ```powershell
   cd C:\dev\mlir-aie; . .\iron_env.ps1
   python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1152]==2.14.0+rocm10.1.0" torchvision
   python -m pip install -e "C:\percorso\splitgrad[dev]"
   ```
   Su una GPU diversa: per un'altra GPU AMD sostituisci `gfx1152` con la sua
   architettura; per una NVIDIA usa la build CUDA di PyTorch. splitgrad non
   cambia.

**Ogni nuova sessione di lavoro con la NPU** inizia così:

```powershell
cd C:\dev\mlir-aie; . .\iron_env.ps1
cd C:\percorso\splitgrad
```

Il driver NPU già installato (XRT 2.19) basta: **non serve aggiornarlo**.

---

## 4. Verificare che tutto funzioni

Nell'ambiente `ironenv`:

```powershell
python -c "import torch, splitgrad; from splitgrad.backends import NpuBackend; print('NPU:', NpuBackend.is_available(), '| GPU:', torch.cuda.is_available())"
python -m pytest -m "npu or not npu"      # tutti i test: atteso "105 passed, 2 skipped" o più
python examples\template.py --backend npu --device cuda
```

Nell'ambiente `.venv`:

```powershell
scripts\check-local.ps1                   # ruff + test (come la CI)
```

I 2 test "skipped" in `ironenv` sono normali: verificano il comportamento
**quando la NPU manca**.

---

## 5. Addestrare una nuova rete: la ricetta

### 5.1 Il modo più rapido: il template

1. Copia [`examples/template.py`](../../examples/template.py) con un nuovo
   nome, ad esempio `examples/mia_rete.py`.
2. Modifica le tre sezioni `EDIT`:
   - **EDIT 1, il modello**: qualsiasi `nn.Module`.
   - **EDIT 2, i dati**: due `DataLoader` che restituiscono
     `(input, target)`.
   - **EDIT 3, loss e metrica**.
3. Prova prima senza NPU, per controllare che modello e dati siano giusti:
   ```powershell
   python examples\mia_rete.py --backend sim --device cpu
   ```
4. Poi sull'hardware:
   ```powershell
   python examples\mia_rete.py --backend npu --device cuda
   ```
5. Confronta l'accuratezza con `--backend reference`, cioè il calcolo esatto:
   le differenze devono restare nell'ordine del rumore tra esecuzioni.
6. Per salvare il modello aggiungi `--save modello.pt`. Il file si ricarica con
   PyTorch puro, senza splitgrad.

### 5.2 Nel tuo codice

```python
import torch
from torch import nn
import splitgrad

model = MiaRete()  # qualsiasi nn.Module
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
trainer = splitgrad.SplitTrainer(
    model,
    optimizer,
    nn.CrossEntropyLoss(),
    backend="auto",  # npu se disponibile, altrimenti sim (con un avviso)
    device="auto",  # cuda/xpu/mps se disponibile, altrimenti cpu
)

for epoch in range(10):
    for x, y in train_loader:
        loss = trainer.step(x, y)  # forward sul backend, backward sul device

predictions = trainer.predict(x_test)  # inferenza con il forward sul backend
print(trainer.stats.summary())  # quante moltiplicazioni sono andate alla NPU
print(trainer.timer.mean_ms())  # tempo per fase (ms)
torch.save(trainer.model.state_dict(), "modello.pt")
```

Cose da sapere:
- **Optimizer**: crealo sul modello originale, *prima* di passarlo al trainer.
  I parametri vengono condivisi, non copiati, quindi resta valido anche dopo la
  conversione delle LSTM.
- **Input**: possono essere un tensore, una tupla (`model(*input)`) o un
  dizionario (`model(**input)`), utile per i modelli Hugging Face.
- **Loss**: qualsiasi funzione `loss_fn(output, target) -> tensore scalare`.
- **`trainer.model`**: è il modello convertito. Le chiavi del suo
  `state_dict()` sono identiche a quelle dell'originale.

### 5.3 Versione in pipeline (forward e backward sovrapposti)

```python
trainer = splitgrad.PipelinedSplitTrainer(model, optimizer, loss_fn, backend="npu", device="cuda")
for epoch in range(10):
    for loss in trainer.run(train_loader):  # una loss per batch, nello stesso ordine
        ...
```

Mentre il device esegue backward e aggiornamento del batch *k*, la NPU calcola
già il forward del batch *k+1* con i pesi di un passo prima. Di solito la
convergenza non cambia, ma conviene confrontarla con `SplitTrainer` sul tuo
modello: se peggiora, abbassa un po' il learning rate.

### 5.4 Checklist di compatibilità di una rete

| Elemento | Supporto |
|---|---|
| `nn.Linear`, `F.linear`, `@`, `torch.matmul`, `addmm` | ✅ sulla NPU |
| `bmm`, `baddbmm` (batch di matrici, attention) | ✅ sulla NPU, un solo lancio per gruppo di matrici (`batched_matmul`) |
| `nn.Conv1d`, `nn.Conv2d` (stride, padding, dilation, groups, con o senza bias) | ✅ sulla NPU (im2col + matmul) se sopra soglia; altrimenti kernel nativo di PyTorch |
| `nn.MultiheadAttention`, `nn.Transformer*`, `F.scaled_dot_product_attention` (anche con `is_causal` o maschera) | ✅ sulla NPU (attention calcolata con il percorso "math") |
| `nn.LSTM`, `nn.GRU`, `nn.RNN` (multi-layer, bidirezionali, `batch_first`, senza bias, stato iniziale, input senza batch) | ✅ convertite in automatico |
| GELU, softmax (ultima dimensione), LayerNorm | ✅ sul device; **sulla NPU su richiesta** con `OffloadPolicy(elementwise=...)` (§6) |
| Altre attivazioni, BatchNorm, dropout, pooling, embedding, loss | ✅ sul device (pesano poco) |
| `ConvTranspose`, `Conv3d` | ✅ funzionano, ma restano sul device |
| `PackedSequence` nelle RNN | ❌ errore chiaro: usa tensori con padding |
| LSTM con `proj_size > 0` | ❌ errore chiaro |
| Modelli in float64 | ✅ funzionano, ma restano sul device (la NPU non lavora in fp64) |
| Moltiplicazioni piccole | ✅ restano sul device sotto la soglia `min_flops` (§6) |

Se usi un layer che non è in tabella, funziona comunque: nel caso peggiore
gira sul device invece che sulla NPU. Per controllare, vedi §7.

---

## 6. Le opzioni, una per una

### Backend (`backend=`)

| Valore | Cosa fa | Quando usarlo |
|---|---|---|
| `"auto"` | `npu` se disponibile, altrimenti `sim` con un avviso | default |
| `"npu"` | NPU vera (serve `ironenv`) | training o inferenza reali |
| `"sim"` | Emula i numeri della NPU (bf16 in ingresso, accumulo fp32) sul device | sviluppo e test senza NPU; prevedere il comportamento numerico |
| `"reference"` | Moltiplicazione esatta di PyTorch | confronto (baseline fp32) |
| `"cpu"` | Moltiplicazioni del forward sulla CPU (NumPy/OpenBLAS), anche con il modello sulla GPU | configurazione "forward CPU + backward GPU" |
| `NpuBackend(...)` | Backend NPU configurato a mano | vedi sotto |

```python
from splitgrad.backends import NpuBackend

backend = NpuBackend(
    min_flops=500_000_000,  # default: punto di pareggio misurato con la CPU; 0 = tutto sulla NPU
    n_cols=8,  # colonne AIE usate (8 = tutta la NPU XDNA 2)
    cache_weights=True,  # non ricaricare pesi già presenti sulla NPU
)
```

### Device (`device=`)

`"auto"` sceglie, nell'ordine: `cuda` (NVIDIA o AMD ROCm), `xpu` (Intel),
`mps` (Apple), `directml`, `cpu`. Si può indicare esplicitamente (`"cuda"`,
`"cpu"`, `"cuda:1"`, `torch.device(...)`).

### Policy (`policy=`)

```python
from splitgrad import OffloadPolicy

policy = OffloadPolicy(
    min_flops=0,  # soglia minima per tutti i backend (in aggiunta a quella dell'NpuBackend)
    convolutions=True,  # False = le convoluzioni restano sul device
    elementwise={"gelu", "softmax", "layer_norm"},  # anche queste sulla NPU (default: nessuna)
    min_elements=0,  # tensori più piccoli restano sul device
)
trainer = splitgrad.SplitTrainer(model, optimizer, loss_fn, backend="npu", policy=policy)
```

Operazioni elemento per elemento sulla NPU (`elementwise`):

| Operazione | Precisione sulla NPU | Limiti |
|---|---|---|
| GELU | bf16, approssimazione tanh con tabella; errore ~1e-2 | nessuno |
| softmax (ultima dimensione; anche quella dell'attention) | bf16, errore ~1e-2, somme delle righe 0,996-1,004 | righe fino a 1024 elementi |
| LayerNorm | float32, esatta (~5e-7) | `eps=1e-5`, colonne multiple di 16 fino a 1024 |

Ogni chiamata porta il tensore alla NPU e indietro: su questo PC costa più che
farla sulla GPU. Serve a studiare un forward **interamente** sulla NPU, non a
guadagnare velocità. Il backward usa comunque le formule esatte di PyTorch.

---

## 7. Cosa finisce sulla NPU e come controllarlo

```python
print(trainer.stats.summary())
# offloaded 977 ops (98.9% of matmul FLOPs), fallback 939 ops; by op: {'addmm': 977}
print(trainer.stats.offloaded, trainer.stats.fallback)  # conteggi per operazione
print(trainer.stats.offloaded_fraction)  # quota di FLOP sulla NPU
print(trainer.timer.mean_ms())  # forward/loss/backward/optimizer/weight_sync
print(trainer.backend.compiled_shapes)  # forme compilate per la NPU (solo npu)
print(trainer.backend.weight_cache_hits)  # caricamenti di pesi evitati (solo npu)
```

- **`fallback`** elenca le moltiplicazioni rimaste sul device: troppo piccole,
  dtype non supportato, o forma che non compila.
- La **prima volta** che compare una nuova forma di matrice, la NPU la compila
  (~2,5 s). La compilazione resta in cache su disco
  (`%USERPROFILE%\.npu\cache`) e non si ripete nei run successivi.
- Se una forma **non compila**, compare un avviso `RuntimeWarning` e quella
  forma viene calcolata sul device. Il training continua.

---

## 8. Scegliere la configurazione più veloce

### 8.1 Il banco di prova completo: dataset pubblici + MLflow

Addestramento e test **completi** (tutto il train set e tutto il test set a
ogni epoca) su MNIST, Fashion-MNIST, CIFAR-10 e CIFAR-100, con dieci
configurazioni hardware. Tutto viene registrato in MLflow, compresi gli errori.

```powershell
cd C:\percorso\splitgrad
.venv\Scripts\python.exe -m splitgrad.bench.suite --suite quick        # 1 epoca, MNIST, tutte le config (~minuti)
.venv\Scripts\python.exe -m splitgrad.bench.suite --suite standard     # tutto (molte ore; riprendibile)
.venv\Scripts\python.exe -m splitgrad.bench.suite --suite standard --datasets cifar10 --configs gpu npu+gpu
.venv\Scripts\python.exe -m splitgrad.bench.report --suite-id standard # tabelle in benchmarks\results\
.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///C:/percorso/splitgrad/mlflow.db
```

Con l'ultimo comando, MLflow si apre su http://127.0.0.1:5000: confronti tra
run, grafici per epoca, artefatti ed errori.

Le **configurazioni** (`src/splitgrad/bench/configs.py`):

| Nome | Forward (moltiplicazioni) | Backward + optimizer | Ambiente |
|---|---|---|---|
| `cpu` | CPU, **PyTorch puro** (nessuna intercettazione: baseline) | CPU | `.venv` (MKL) |
| `gpu` | GPU, **PyTorch puro** (baseline) | GPU | `ironenv` |
| `cpu-intercepted`, `gpu-intercepted` | come sopra ma passando da splitgrad (convoluzioni im2col, attention "math", RNN scomposte): misurano il costo del framework. Solo su richiesta (`--configs`) | | |
| `cpu+gpu` | CPU (NumPy) | GPU | `ironenv` |
| `npu+cpu` | NPU sopra la soglia | CPU | `ironenv-cpu` (MKL) |
| `npu-all+cpu` | NPU, tutte | CPU | `ironenv-cpu` |
| `npu+gpu` | NPU sopra la soglia | GPU | `ironenv` |
| `npu-all+gpu` | NPU, tutte | GPU | `ironenv` |
| `npu-all+gpu+eltwise` | NPU, tutte + GELU/softmax/LayerNorm | GPU | `ironenv` |
| `npu+gpu-pipelined` | NPU sopra la soglia, in pipeline | GPU | `ironenv` |
| `sim+gpu` | GPU con numeri bf16 emulati (precisione della NPU senza la NPU) | GPU | `ironenv` |

Ogni configurazione gira nell'ambiente con la build di PyTorch più adatta: la
build ROCm (GPU) ha una BLAS generica 16 volte più lenta di MKL sulla CPU.

Le baseline `cpu` e `gpu` usano `SplitTrainer(..., backend=None)`: PyTorch
puro, con i kernel nativi (MIOpen/oneDNN per le convoluzioni, attention
fusa, LSTM fuse). Una prima versione del banco le faceva passare
dall'intercettazione, e le convoluzioni di ResNet-18 su GPU diventavano molto
più lente del normale: quei risultati sono conservati come `*-intercepted`.

**Cosa registra MLflow per ogni run**:
- **parametri**: dataset, modello, configurazione, iperparametri, versioni,
  dispositivi;
- **metriche per epoca**:
  - loss e accuratezza di train e test, migliore accuratezza;
  - tempo di train e di test, campioni al secondo, tempo per fase;
  - quota di FLOP sulla NPU, lanci NPU, pesi riusati, forme compilate e fallite;
  - avvisi;
  - utilizzo di CPU, GPU e NPU; potenza ed energia (solo a batteria);
- **artefatti**: log completo della console, avvisi con il loro conteggio,
  statistiche di offload, forme fallite sulla NPU, ambiente, traceback
  dell'errore.

Una run che fallisce resta registrata come `FAILED`, con i tag `error_type` ed
`error_message`. Vale anche per i crash che uccidono il processo e per i
timeout (opzione `--timeout-hours`). La suite si può interrompere e
riprendere: le run già finite vengono saltate. Dopo una modifica al codice,
`--rerun-configs npu+gpu npu+cpu ...` riesegue le configurazioni indicate anche
se erano già finite (nel report vale sempre la run più recente).

**Potenza ed energia**: Windows non espone la potenza della NPU, né quella del
sistema quando è collegato alla corrente. Per misurare l'energia lancia la
suite **a batteria**: le colonne "energy" si riempiono da sole. L'utilizzo di
CPU, GPU e NPU è sempre disponibile.

**Aggiungere un dataset, un modello o una configurazione**:
`src/splitgrad/bench/datasets.py` (`DATASETS`, `build_model`) e
`src/splitgrad/bench/configs.py` (`CONFIGS`). La suite `standard` è definita
in `src/splitgrad/bench/suite.py` (`_STANDARD_WORKLOADS`).

### 8.2 Misure rapide su dati sintetici

Misura sempre sul tuo modello:

```powershell
python benchmarks\train_speed.py --steps 20                     # tutte le configurazioni, modelli di riferimento
python benchmarks\train_speed.py --models mlp_large --only "gpu"
python benchmarks\matmul_crossover.py                           # da che dimensione la NPU batte la CPU
```

Per misurare una tua rete, aggiungila al dizionario `WORKLOADS` in
`benchmarks/train_speed.py` (costruttore + dimensione del batch).

Regole pratiche misurate su questo PC (§12):
- **GPU 860M disponibile**: per la velocità pura conviene di solito
  `device="cuda"` con il backend `npu` ai valori di default (offload solo
  sopra la soglia). Prova anche `PipelinedSplitTrainer`: su LSTM e CNN guadagna
  fino al 30%.
- **Solo CPU** (o una CPU lenta): la NPU accelera i modelli con moltiplicazioni
  grandi.
- **Studiare la tua idea** (forward davvero sulla NPU anche se più lento): usa
  `NpuBackend(min_flops=0)`.

---

## 9. Uso avanzato: ciclo di training scritto a mano

Se hai un ciclo di training tuo (gradient accumulation, AMP, scheduler,
clipping…), usa direttamente `offload()` attorno al forward:

```python
import splitgrad
from splitgrad.backends import NpuBackend

model = splitgrad.convert(model).to("cuda")  # converte LSTM/GRU/RNN (stessi parametri)
backend = NpuBackend()

for x, y in loader:
    x, y = x.to("cuda"), y.to("cuda")
    with splitgrad.offload(backend) as mode:  # SOLO il forward dentro il blocco
        out = model(x)
    loss = loss_fn(out, y)
    loss.backward()  # fuori dal blocco: backward standard sul device
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()
    backend.weights_updated()  # IMPORTANTE dopo ogni modifica dei pesi
```

Regole:
- **Il backward va sempre fuori dal blocco `offload`**: dentro, anche le sue
  moltiplicazioni verrebbero mandate al backend.
- **Dopo ogni modifica dei pesi** chiama `backend.weights_updated()`. È
  indispensabile se li modifichi tramite `.data` (per esempio
  `p.data.copy_(...)`), perché quelle modifiche sfuggono al contatore di
  versione di PyTorch con cui splitgrad riconosce i pesi già caricati. Le
  modifiche normali (`optimizer.step()`, `p.mul_()`) vengono rilevate da sole.
- **`offload()` vale solo nel thread che lo apre**: usarlo in più thread è
  sicuro.

---

## 10. Estendere splitgrad

### 10.1 Aggiungere un modello di riferimento

1. Aggiungi la classe o la funzione in `src/splitgrad/models.py` e registrala
   in `MODELS`.
2. Il test `tests/test_models.py` la prova in automatico: forma dell'output e
   100% delle moltiplicazioni intercettate.
3. Se serve, aggiungila anche ai benchmark (`WORKLOADS` in
   `benchmarks/train_speed.py`).

### 10.2 Intercettare una nuova operazione di PyTorch

Esempio: un'operazione `aten.xyz` che contiene una moltiplicazione di matrici.

1. In `src/splitgrad/offload.py` scrivi un handler:
   ```python
   @_handles(aten.xyz.default)
   def _xyz(mode, args, kwargs):
       a, b = ...  # estrai gli operandi
       out = mode._matmul("xyz", a, b)  # usa la NPU se conviene, aggiorna le statistiche
       return ...  # completa l'operazione come farebbe PyTorch
   ```
2. In `tests/test_offload.py` aggiungi un test con `_compare(...)`. Verifica
   che il risultato **e i gradienti** coincidano con PyTorch e che
   l'operazione compaia in `stats.offloaded`.
3. Se l'operazione è "fusa" e nasconde le moltiplicazioni (come le LSTM),
   scrivi un modulo equivalente scomposto in `src/splitgrad/nn/` e aggiungilo a
   `convert()`, come fa `DecomposedRNN`.

Per scoprire quali operazioni ATen esegue un layer, usa questo script:

```python
from torch.utils._python_dispatch import TorchDispatchMode


class Spy(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        print(func)
        return func(*args, **(kwargs or {}))


with Spy():
    mio_layer(x)
```

### 10.3 Aggiungere un backend (un altro acceleratore)

1. Crea `src/splitgrad/backends/mio.py`:
   ```python
   class MioBackend(Backend):
       name = "mio"

       @classmethod
       def is_available(cls) -> bool: ...
       def matmul(self, a, b):  # (M,K)@(K,N) e (B,M,K)@(B,K,N)
           ...  # restituisci dtype e device di `a`
       def supports(self, a, b): ...  # facoltativo: rifiuta forme non convenienti
       def weights_updated(self): ...  # facoltativo: invalida cache di pesi
   ```
2. Registralo in `_REGISTRY` in `src/splitgrad/backends/__init__.py`.
3. Scrivi test che lo confrontino con `reference`, sul modello di
   `tests/test_npu_backend.py`.

### 10.4 Aggiungere un kernel NPU (oltre alla moltiplicazione di matrici)

1. Scrivi o prendi un design IRON. Gli esempi sono in
   `C:\dev\mlir-aie\programming_examples`; la guida è in `programming_guide/`.
2. Se lo prendi da `mlir-aie`, copialo **senza modifiche** in
   `src/splitgrad/kernels/_vendor/`, aggiungendo in testa provenienza e
   licenza, e citalo nel file `NOTICE`.
3. Scrivi un wrapper sul modello di `src/splitgrad/kernels/matmul.py`:
   - compila con `design.specialize(...).compile()`;
   - carica con `runtime().load(...)`, che gestisce contesti, cache e chiusura;
   - lancia con `kernel(3, insts_bo, n, *buffers).wait()`, sotto
     `runtime().lock`.
4. Aggiungi test `@pytest.mark.npu` che confrontino il risultato con PyTorch.

Vincoli hardware già misurati, da rispettare:
- una dimensione fino a 16.384 compila, 32.768 no: oltre, dividi in blocchi;
- al massimo circa 30 contesti hardware per processo;
- ogni chiamata costa almeno ~0,13 ms.

---

## 11. Test, qualità e benchmark

| Comando | Dove | Cosa verifica |
|---|---|---|
| `scripts\check-local.ps1` | `.venv` | ruff (stile) + tutti i test senza NPU (come la CI) |
| `python -m pytest` | qualsiasi | test senza NPU (i test `npu` sono esclusi di default) |
| `python -m pytest -m npu` | `ironenv` | solo i test sull'hardware |
| `python -m pytest -m "npu or not npu"` | `ironenv` | tutto: CPU, GPU, NPU, pipeline |
| `python -m ruff format .` | qualsiasi | formatta il codice |
| `python benchmarks\train_speed.py` | `ironenv` | velocità di training di tutte le configurazioni |
| `python benchmarks\matmul_crossover.py` | `ironenv` | NPU contro CPU per singola moltiplicazione |

Ogni modifica deve lasciare verdi **tutte** le suite. Ripetile più volte se
tocchi codice che usa i thread (pipeline, runtime NPU): un bug di concorrenza
è stato trovato proprio così.

---

## 12. Risultati misurati e limiti noti

**Banco di prova completo** (10 carichi × 12 configurazioni, dataset interi):
report dettagliato in [`REPORT_BENCHMARK.md`](REPORT_BENCHMARK.md). In breve:
il forward bf16 sulla NPU dà la **stessa accuratezza** del training fp32 su tutti
i modelli, ResNet-18 compreso. Ma **nessuna configurazione con la NPU è più veloce**
della GPU nativa: sui modelli piccoli la NPU non interviene (soglia), su ResNet-18
l'epoca dura 3,5× quella della GPU. Il limite è il percorso dei dati (im2col
sull'host, copie, conversioni bf16, ~240 lanci per passo), non la NPU, che resta
attiva solo il 12-15% del tempo. Sui modelli piccoli la CPU (MKL) batte la GPU.

**Accuratezza su MNIST** (1 epoca; dettagli in [`../precision.md`](../precision.md)):
NPU vera e calcolo esatto fp32 coincidono entro il rumore tra esecuzioni.
- MLP: 96,07% contro 96,15%;
- CNN: 98,15% contro 98,10%;
- LSTM: 96,42% contro 96,77%;
- Transformer: 91,45% contro 91,27%.

**Velocità** (ms per passo; CSV in `benchmarks/results/`):
- **La NPU vince sulla CPU** solo per moltiplicazioni sopra ~0,5 GFLOP, fino a
  2× su 1024³. Ogni chiamata costa ~0,13 ms di latenza più i trasferimenti.
- **Il forward sulla NPU** batte quello sulla GPU 860M nell'MLP grande (150 ms
  contro 225), ma il passo completo no.
- **NPU e GPU si rallentano a vicenda** se lavorano a ridosso: il backward
  sulla GPU rallenta del 20-40%, perché il chip condivide potenza e banda di
  memoria. Misurato con lavoro NPU estraneo, quindi non è un difetto di
  splitgrad.
- **La pipeline** (`PipelinedSplitTrainer`) nasconde ~27% del lavoro
  sovrapposto: LSTM da 18 a 14 ms per passo.
- **Il PyTorch con ROCm ha una CPU lenta**: per confronti solo-CPU usa
  `.venv`.

**Limiti**
- `bmm` con batch è un solo lancio NPU, ma l'attention con tante teste piccole
  conviene comunque sulla GPU, ed è quello che la soglia `min_flops` decide da
  sola.
- Le convoluzioni sulla NPU usano un percorso dedicato (`kernels/conv.py`, ADR 0010):
  su PyTorch ROCm la GPU scrive direttamente nei buffer della NPU (zero-copy).
  ResNet-18: forward da 1032 a 274 ms, passo di training da 1,72 a 0,75 s
  (GPU nativa 0,50 s). Report, §6bis.
- La prima compilazione di ogni forma costa ~2,5 s.
- Linux non è ancora verificato sull'hardware: la procedura è nel piano (fase
  F14, chiavetta USB).

---

## 13. Risoluzione dei problemi

| Sintomo | Causa | Soluzione |
|---|---|---|
| `RuntimeWarning: NPU runtime not available: using the 'sim' backend` | Ambiente IRON non attivo | `cd C:\dev\mlir-aie; . .\iron_env.ps1` |
| IRON: `Unsupported device: npu` | `pyxrt` non trovato | Installare l'XRT **SDK** precompilato, poi `iron_setup.py --xrt-root ...` (§3.2) |
| IRON: `TypeError: Runtime.__init__()` | Esempi e pacchetto `mlir_aie` di versioni diverse | `git checkout v1.4.4` + `iron_setup.py` |
| `RuntimeWarning: NPU matmul (...) failed` | Forma non compilabile | Nessuna azione: viene calcolata sul device. Se capita spesso, apri una issue con la forma |
| Il processo si chiude con codice d'errore dopo aver usato la NPU | Distruzione degli oggetti XRT fuori ordine | Già gestito da splitgrad (`atexit`). Se usi `pyxrt` a mano, distruggi buffer → kernel → contesto → device |
| `Failed to create context` | Troppi kernel caricati (~30 contesti) | splitgrad ne tiene al massimo 16; chiudi altri programmi che usano la NPU (FastFlowLM) |
| `torch.cuda.is_available()` è False in `ironenv` | Installato PyTorch per CPU | Reinstallare la build ROCm (§3.2, punto 4) |
| Risultati strani dopo aver modificato i pesi a mano | Pesi vecchi in cache sulla NPU | `backend.weights_updated()` (§9) |
| Training in pipeline che converge peggio | Pesi in ritardo di un passo | Learning rate un po' più basso, o `SplitTrainer` |

---

## 14. Mappa del repository

```
src/splitgrad/
├── __init__.py          API pubblica: SplitTrainer, PipelinedSplitTrainer, offload, convert, ...
├── offload.py           OffloadMode: intercetta mm/addmm/bmm/baddbmm/convolution nel forward
├── backends/            base.py (interfaccia), npu.py, sim.py, reference.py, registro
├── kernels/matmul.py    runtime NPU: compilazione, XRT diretto, cache, blocchi, lock
├── kernels/_vendor/     design IRON di AMD (non modificati)
├── nn/                  convert() e DecomposedRNN (LSTM/GRU/RNN scomposte)
├── train/               trainer.py (sequenziale), pipelined.py (sovrapposto)
├── models.py            MLP, CNN, LSTM, Transformer di riferimento
├── precision.py         helper bf16
├── device.py            scelta del device
└── profiling.py         tempi per fase
examples/                template.py (da copiare), train_mnist.py
benchmarks/              train_speed.py, matmul_crossover.py (CSV in results/)
tests/                   pytest; i test sull'hardware sono marcati `npu`
docs/                    architettura, precisione, ADR (decisioni), docs/it (piano, timeline, setup)
```

# splitgrad — Report del banco di prova (suite `standard`)

*splitgrad by Gianfranco Semeraro — ottobre 2026.*
*Dati: 108 run MLflow (`mlflow.db`), tabelle grezze in
[`benchmarks/results/report-standard.md`](../../benchmarks/results/report-standard.md) e `.csv`.*

---

## 0. In sintesi

1. **La precisione non è un problema.** Su 10 carichi di lavoro e 12 configurazioni,
   tutte quelle che usano la NPU (forward in bf16) raggiungono la stessa accuratezza
   del training fp32 su GPU/CPU, entro ±0,3 punti (rumore di un singolo seed). L'idea
   di base di splitgrad — forward in bf16 sulla NPU, backward e pesi master fp32
   altrove — è **numericamente corretta**.
2. **La velocità sì.** Con l'hardware e il software di oggi la NPU non rende il
   training più veloce in nessun caso misurato:
   - sui modelli piccoli (MLP, CNN, LSTM, Transformer da 20-200 mila parametri) nessun
     matmul supera la soglia di convenienza e la NPU non viene usata (`npu+gpu` ≈ `gpu`);
     forzandola (`npu-all+*`) il training diventa **2-9× più lento**;
   - su ResNet-18 (11 M parametri) la NPU calcola il 100% dei FLOP del forward, ma
     l'epoca dura **3,5× quella della GPU nativa** (672 s contro 192 s).
3. **Il collo di bottiglia non è la NPU, è il percorso dei dati**: im2col sull'host,
   conversione bf16, copie GPU→host→NPU→host→GPU e ~240 lanci per passo. Durante il
   training la NPU è occupata solo al 12-15% del tempo.
4. **Le baseline sono forti**: la CPU (Zen 5, MKL) batte la GPU 860M sui modelli
   piccoli (fino a 2,2× sull'LSTM); la GPU vince nettamente sulle reti convoluzionali
   grandi (2,4× su ResNet-18).
5. **Il pipelining** (forward k+1 sovrapposto al backward k) è la variante NPU più
   veloce — pari alla GPU nativa sui modelli piccoli — ma la staleness di un passo
   costa 1,2-2,1 punti di accuratezza su CIFAR.
6. **Stabilità**: nessun errore numerico, nessuna divergenza, nessuna forma rifiutata
   dalla NPU, nessun crash del runtime NPU. Fallimenti: 12 timeout (tutti ResNet-18
   su configurazioni lente), 1 crash transitorio del driver ROCm (non riprodotto).

---

## 1. Metodologia

### 1.1 Hardware e software

| | |
|---|---|
| SoC | AMD Ryzen AI 7 350 (Zen 5, 8 core / 16 thread), 30 GB LPDDR5X condivisa |
| GPU | Radeon 860M integrata (RDNA 3.5, gfx1152), PyTorch 2.14 + ROCm 10.1 (`cuda` in PyTorch) |
| NPU | XDNA 2 (8 colonne usate), IRON / MLIR-AIE v1.4.4, XRT 2.21 via pyxrt, kernel bf16 → fp32 |
| CPU BLAS | PyTorch CPU con MKL (ambienti `.venv`, `ironenv-cpu`); NumPy OpenBLAS per `cpu+gpu` |
| OS | Windows 11, alimentazione da rete |

### 1.2 Carichi di lavoro

Train e test set **completi a ogni epoca**, nessun sottoinsieme.

| Carico | Parametri | Epoche | Note |
|---|---:|---:|---|
| MNIST MLP | 203 530 | 5 | 784→256→… (mm/addmm) |
| MNIST CNN | 20 490 | 5 | 2 conv + FC |
| MNIST LSTM | 82 186 | 5 | righe dell'immagine come sequenza (RNN scomposta) |
| MNIST Transformer | 71 818 | 5 | patch-transformer, attention + ReLU |
| Fashion-MNIST CNN | 20 490 | 10 | |
| Fashion-MNIST Transformer GELU | 71 818 | 10 | GELU + LayerNorm + softmax |
| CIFAR-10 CNN | 25 578 | 15 | |
| CIFAR-10 Transformer GELU | 74 826 | 15 | |
| CIFAR-10 ResNet-18 | 11 173 962 | 15 | torchvision, stem CIFAR (3×3, senza max-pool) |
| CIFAR-100 ResNet-18 | 11 220 132 | 15 | |

Iperparametri identici per tutti: AdamW (lr 1e-3, weight decay 5e-4), cosine
annealing, batch 128 in training e 512 in test, seed 0, 2 worker DataLoader.
Ogni run è un processo separato con un timeout di 3 ore.

### 1.3 Cosa si misura

Per epoca: loss e accuratezza (train/test), tempo di training e di test, campioni/s,
quota dei FLOP del forward eseguita sulla NPU, tempi medi delle fasi
(forward / loss / backward / optimizer / sincronizzazione pesi), utilizzo medio e
massimo di NPU, GPU e CPU (contatori `GPU Engine` di Windows e WMI), lanci NPU e hit
della cache pesi, warning. Per run: log completo, traceback, forme rifiutate dalla
NPU, ambiente.

### 1.4 Limiti della misura

- **Un solo seed**: differenze di accuratezza sotto ~0,3 punti non sono significative.
- **Energia non misurata**: il portatile era collegato alla rete. Windows espone la
  potenza solo a batteria e non ha un sensore per la NPU. Il confronto di efficienza,
  che è il terreno naturale della NPU, resta da fare.
- **Run interrotte da timeout**: le metriche delle epoche completate sono valide. Il
  tempo/epoca è affidabile, l'accuratezza "finale" no: il cosine schedule non è
  arrivato in fondo. Per questo il §3.2 confronta ResNet-18 alla stessa epoca.
- I contatori di utilizzo misurano la frazione di tempo in cui un motore è attivo,
  non la frazione della sua potenza di calcolo.

---

## 2. I set-up

In ogni set-up il **forward** può essere intercettato da splitgrad, che a livello ATen
devia `mm/addmm/bmm/baddbmm/convolution` (e, se richiesto, GELU, softmax e LayerNorm)
verso un *backend*. Il **backward**, la loss e l'optimizer girano invece sul *device*
con le formule standard di PyTorch. I pesi master restano in fp32 sul device; il
backend ne riceve una copia (bf16 per la NPU).

| Set-up | Forward | Backward + optimizer | Ambiente | Scopo |
|---|---|---|---|---|
| `gpu` | PyTorch nativo (GPU) | GPU | `ironenv` (ROCm) | baseline: il training "normale" su GPU |
| `cpu` | PyTorch nativo (CPU, MKL) | CPU | `.venv` | baseline: il training "normale" su CPU |
| `sim+gpu` | GPU, con l'aritmetica della NPU emulata (input bf16, accumulo fp32) | GPU | `ironenv` | separa gli effetti della precisione da quelli dell'hardware |
| `gpu-intercepted` | GPU, ma passando da splitgrad (backend `reference`) | GPU | `ironenv` | misura il costo dell'intercettazione stessa |
| `cpu-intercepted` | CPU, passando da splitgrad | CPU | `.venv` | idem su CPU (solo MNIST/Fashion) |
| `cpu+gpu` | matmul su CPU (NumPy/OpenBLAS) | GPU | `ironenv` | la divisione forward/backward senza NPU |
| `npu+cpu` | NPU per i matmul sopra la soglia (5·10⁸ FLOP), il resto CPU | CPU (MKL) | `ironenv-cpu` | l'idea di splitgrad senza GPU |
| `npu+gpu` | NPU sopra soglia, il resto GPU | GPU | `ironenv` | **l'idea di splitgrad** |
| `npu+gpu-pipelined` | come `npu+gpu`, ma il forward del batch k+1 gira in un thread mentre la GPU fa il backward del batch k | GPU | `ironenv` | nasconde il tempo del forward |
| `npu-all+cpu` | **tutti** i matmul sulla NPU (soglia 0) | CPU | `ironenv-cpu` | carica la NPU al massimo |
| `npu-all+gpu` | tutti i matmul sulla NPU | GPU | `ironenv` | idem con GPU |
| `npu-all+gpu+eltwise` | tutti i matmul + GELU, softmax, LayerNorm sulla NPU | GPU | `ironenv` | kernel element-wise NPU (solo Transformer) |

La **soglia di convenienza** (`NPU_BREAK_EVEN_FLOPS = 5·10⁸`) viene dal
microbenchmark NPU contro CPU: sotto quella dimensione il costo fisso di un lancio e
delle copie supera il guadagno. Sulle varianti `npu-all` la soglia è 0.

---

## 3. Risultati

### 3.1 Accuratezza

#### Accuratezza finale sul test set (%)

| Configurazione | MNIST MLP | MNIST CNN | MNIST LSTM | MNIST Transf. | Fashion CNN | Fashion Transf.GELU | CIFAR-10 CNN | CIFAR-10 Transf.GELU | CIFAR-10 ResNet-18 | CIFAR-100 ResNet-18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpu` | 97.93 | 98.88 | 98.36 | 96.21 | 90.85 | 87.54 | 69.40 | 67.28 | 91.02 | 68.44 |
| `cpu` | 97.90 | 98.88 | 98.39 | 96.21 | 90.72 | 87.54 | 69.62 | 67.27 | 91.02 | 68.78 |
| `sim+gpu` | 97.89 | 98.88 | 98.40 | 96.29 | 90.76 | 87.46 | 69.60 | 67.18 | 90.82 | 68.50 |
| `gpu-intercepted` | 97.93 | 98.88 | 98.24 | 96.20 | 90.72 | 87.54 | 69.53 | 67.27 | 83.92 (7/15 ep.) | — |
| `cpu-intercepted` | 97.87 | 98.88 | 98.49 | 96.22 | 90.77 | 87.54 | — | — | — | — |
| `cpu+gpu` | 97.93 | 98.88 | 98.31 | 96.20 | 90.83 | 87.54 | 69.64 | 67.27 | 90.03 (12/15 ep.) | 66.89 (12/15 ep.) |
| `npu+cpu` | 97.87 | 98.88 | 98.49 | 96.20 | 90.72 | 87.54 | 69.58 | 67.26 | 89.35 (11/15 ep.) | 65.56 (11/15 ep.) |
| `npu+gpu` | 97.93 | 98.88 | 98.24 | 96.22 | 90.86 | 87.54 | 69.42 | 67.27 | 91.13 (14/15 ep.) | 67.97 (14/15 ep.) |
| `npu+gpu-pipelined` | 97.91 | 98.84 | 98.46 | 96.04 | 90.57 | 87.34 | 69.33 | **65.77** | 89.61 (14/15 ep.) | 65.72 (13/15 ep.) |
| `npu-all+cpu` | 97.88 | 98.88 | 98.27 | 96.33 | 90.73 | 87.51 | 69.39 | 67.15 | 88.96 (11/15 ep.) | 63.03 (10/15 ep.) |
| `npu-all+gpu` | 97.86 | 98.88 | 98.30 | 96.35 | 90.70 | 87.48 | 69.58 | 67.12 | 90.26 (13/15 ep.) | 67.51 (13/15 ep.) |
| `npu-all+gpu+eltwise` | — | — | — | 96.23 | — | 87.30 | — | 67.10 | — | — |

*(n/15 ep.)* = run fermata dal timeout di 3 ore dopo n epoche: non confrontabile con le
run complete. Il confronto corretto è nel §3.2.

### 3.2 ResNet-18 alla stessa epoca

Accuratezza sul test set (%) all'epoca 7 e all'epoca 10; tutte le run ci sono arrivate.

| Configurazione | CIFAR-10 ep. 7 | CIFAR-10 ep. 10 | CIFAR-100 ep. 7 | CIFAR-100 ep. 10 |
|---|---:|---:|---:|---:|
| `gpu` | 85.20 | 87.58 | 57.98 | 63.44 |
| `cpu` | 85.73 | 86.89 | 58.50 | 63.86 |
| `sim+gpu` | 84.78 | 87.03 | 57.52 | 63.27 |
| `cpu+gpu` | 86.13 | 86.86 | 58.28 | 63.12 |
| `npu+cpu` | 84.82 | 87.45 | 57.03 | 63.08 |
| `npu+gpu` | 85.18 | 86.74 | 56.31 | 62.74 |
| `npu-all+cpu` | 84.55 | 87.18 | 57.68 | 63.03 |
| `npu-all+gpu` | 83.39 | 87.58 | 56.42 | 62.81 |
| `npu+gpu-pipelined` | **79.62** | **85.65** | **53.31** | **61.25** |

Alla stessa epoca, tutte le configurazioni NPU stanno nella forbice delle baseline
fp32 (±1 punto, che a quel punto del training è la normale oscillazione tra run).
L'unica che si stacca in modo sistematico è quella **pipelined**: −2 punti a metà
training, −1,2 / −2,1 alla stessa epoca finale raggiunta.

### 3.3 Velocità

#### Secondi di training per epoca (media)

| Configurazione | MNIST MLP | MNIST CNN | MNIST LSTM | MNIST Transf. | Fashion CNN | Fashion Transf.GELU | CIFAR-10 CNN | CIFAR-10 Transf.GELU | CIFAR-10 ResNet-18 | CIFAR-100 ResNet-18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpu` | 2.6 | 6.7 | 12.9 | 19.0 | 5.2 | 17.5 | 5.6 | 19.0 | 192.5 | 195.3 |
| `cpu` | 3.3 | 5.2 | 5.8 | 13.9 | 5.1 | 14.0 | 6.0 | 15.2 | 456.2 | 458.6 |
| `sim+gpu` | 2.4 | 7.3 | 13.0 | 19.9 | 6.3 | 18.6 | 7.4 | 19.4 | 384.1 | 384.3 |
| `gpu-intercepted` | 2.2 | 7.6 | 11.0 | 17.7 | 5.6 | 16.5 | 6.7 | 18.1 | 393.1 | — |
| `cpu-intercepted` | 3.2 | 8.9 | 13.8 | 14.9 | 9.2 | 14.9 | — | — | — | — |
| `cpu+gpu` | 6.1 | 11.4 | 25.5 | 31.4 | 12.8 | 31.0 | 14.9 | 34.7 | 737.3 | 765.0 |
| `npu+cpu` | 3.4 | 5.5 | 14.8 | 15.9 | 5.5 | 16.9 | 6.0 | 17.5 | 856.5 | 840.8 |
| `npu+gpu` | 4.0 | 9.6 | 13.8 | 21.9 | 6.1 | 19.2 | 6.0 | 20.4 | 671.8 | 668.7 |
| `npu+gpu-pipelined` | 3.2 | 6.7 | 11.4 | 18.2 | 5.3 | 16.8 | 5.7 | 17.5 | 674.9 | 680.3 |
| `npu-all+cpu` | 5.7 | 26.9 | 32.3 | 100.5 | 23.1 | 98.2 | 21.4 | 76.3 | 871.4 | 917.5 |
| `npu-all+gpu` | 6.6 | 38.5 | 42.8 | 151.6 | 35.0 | 154.7 | 33.5 | 125.8 | 714.9 | 697.4 |
| `npu-all+gpu+eltwise` | — | — | — | 168.5 | — | 168.2 | — | 140.5 | — | — |

#### Tempo per epoca relativo a `gpu` (1.00× = PyTorch nativo su GPU; sotto 1 = più veloce)

| Configurazione | MNIST MLP | MNIST CNN | MNIST LSTM | MNIST Transf. | Fashion CNN | Fashion Transf.GELU | CIFAR-10 CNN | CIFAR-10 Transf.GELU | CIFAR-10 ResNet-18 | CIFAR-100 ResNet-18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpu` | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× |
| `cpu` | 1.30× | 0.78× | **0.45×** | 0.73× | 0.98× | 0.80× | 1.08× | 0.80× | 2.37× | 2.35× |
| `sim+gpu` | 0.92× | 1.09× | 1.01× | 1.05× | 1.21× | 1.07× | 1.33× | 1.02× | 1.99× | 1.97× |
| `gpu-intercepted` | 0.86× | 1.13× | 0.85× | 0.93× | 1.08× | 0.95× | 1.21× | 0.95× | 2.04× | — |
| `cpu-intercepted` | 1.26× | 1.32× | 1.07× | 0.78× | 1.76× | 0.85× | — | — | — | — |
| `cpu+gpu` | 2.40× | 1.71× | 1.98× | 1.65× | 2.45× | 1.78× | 2.68× | 1.83× | 3.83× | 3.92× |
| `npu+cpu` | 1.33× | 0.82× | 1.15× | 0.83× | 1.06× | 0.97× | 1.07× | 0.92× | 4.45× | 4.31× |
| `npu+gpu` | 1.56× | 1.44× | 1.07× | 1.15× | 1.18× | 1.10× | 1.08× | 1.08× | 3.49× | 3.42× |
| `npu+gpu-pipelined` | 1.26× | 1.00× | 0.89× | 0.96× | 1.02× | 0.96× | 1.03× | 0.92× | 3.51× | 3.48× |
| `npu-all+cpu` | 2.24× | 4.01× | 2.51× | 5.28× | 4.43× | 5.63× | 3.85× | 4.02× | 4.53× | 4.70× |
| `npu-all+gpu` | 2.59× | 5.74× | 3.32× | 7.96× | 6.73× | 8.86× | 6.01× | 6.62× | 3.71× | 3.57× |
| `npu-all+gpu+eltwise` | — | — | — | 8.85× | — | 9.63× | — | 7.40× | — | — |

In immagini al secondo su ResNet-18 / CIFAR-10: `gpu` ≈ 260, `cpu` ≈ 110,
`npu+gpu` ≈ 74, `npu+cpu` ≈ 58.

### 3.4 Dove va il tempo: ResNet-18 / CIFAR-10

Tempi medi per passo di training (batch 128), in millisecondi:

| Configurazione | forward | backward | optimizer | sincr. pesi | lanci NPU / passo |
|---|---:|---:|---:|---:|---:|
| `gpu` | 79 | 393 | 13 | 0,04 | — |
| `sim+gpu` | 579 | 396 | 13 | 0,05 | — |
| `npu+gpu` | 1 205 | 511 | 13 | 0,15 | ~240 |
| `npu-all+gpu` | 1 371 | 499 | 15 | 0,15 | ~273 |
| `npu+gpu-pipelined` | 1 713 (in parallelo) | 542 | 31 | 7,0 | ~240 |
| `cpu` | 384 | 753 | 18 | 0 | — |
| `npu+cpu` | 1 354 | 785 | 18 | 5,8 | ~240 |

Cosa dicono questi numeri:

- **L'intercettazione da sola costa 7×** sul forward di ResNet (79 → 579 ms in
  `sim+gpu`). Le convoluzioni diventano im2col + matmul invece dei kernel MIOpen
  ottimizzati, e la matrice im2col della prima convoluzione è 9 volte più grande
  dell'input.
- **La NPU aggiunge un altro 2×** (579 → 1205 ms). Ogni passo fa ~240 lanci da
  ~5 ms l'uno, contro 0,13 ms di costo fisso misurato per un lancio. Il resto è
  preparazione dati sull'host: copia GPU→RAM, conversione bf16, scrittura nei buffer
  XRT, lettura del risultato, copia RAM→GPU. Per questo **la NPU è attiva solo il
  12-15% del tempo**.
- **Il backward su GPU rallenta del 30%** quando la NPU lavora (393 → 511 ms), lo
  stesso effetto già visto nei microbenchmark: NPU, GPU e CPU condividono la stessa
  memoria e lo stesso budget di potenza.
- **La cache dei pesi non aiuta in training** (0 hit su ResNet): i pesi cambiano a ogni
  passo. In inferenza invece funziona: nel test del Transformer GELU (`npu+gpu`) il
  94% dei lanci (1710 su 1824) ha trovato i pesi già sulla NPU.

### 3.5 Utilizzo dei dispositivi

#### Utilizzo medio durante il training: NPU / GPU / CPU (%)

| Configurazione | MNIST MLP | MNIST CNN | MNIST LSTM | MNIST Transf. | Fashion CNN | Fashion Transf.GELU | CIFAR-10 CNN | CIFAR-10 Transf.GELU | CIFAR-10 ResNet-18 | CIFAR-100 ResNet-18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpu` | 0/32/42 | 0/60/21 | 0/63/16 | 0/70/14 | 0/59/18 | 0/69/15 | 0/60/20 | 0/75/15 | 0/91/11 | 0/91/11 |
| `cpu` | 0/2/65 | 0/2/66 | 0/2/67 | 0/2/64 | 0/2/67 | 0/2/60 | 0/2/73 | 0/2/62 | 0/2/60 | 0/2/59 |
| `sim+gpu` | 0/35/27 | 0/64/18 | 0/54/16 | 0/66/19 | 0/64/20 | 0/67/13 | 0/65/18 | 0/70/14 | 0/91/14 | 0/90/13 |
| `gpu-intercepted` | 0/19/32 | 0/69/16 | 0/71/15 | 0/76/17 | 0/63/18 | 0/65/14 | 0/65/20 | 0/70/15 | 0/89/10 | — |
| `cpu-intercepted` | 0/1/65 | 0/2/58 | 0/2/57 | 0/2/56 | 0/2/58 | 0/3/58 | — | — | — | — |
| `cpu+gpu` | 0/11/69 | 0/38/25 | 0/28/32 | 0/45/20 | 0/38/25 | 0/44/21 | 0/42/30 | 0/47/23 | 0/40/37 | 0/39/41 |
| `npu+cpu` | 0/1/68 | 0/1/66 | 0/1/61 | 0/1/66 | 0/1/64 | 0/1/57 | 0/2/68 | 1/2/63 | 12/2/58 | 12/2/58 |
| `npu+gpu` | 0/23/47 | 3/49/40 | 0/55/17 | 0/66/23 | 3/49/31 | 1/63/22 | 0/57/21 | 1/69/20 | 13/56/49 | 14/54/49 |
| `npu+gpu-pipelined` | 0/27/31 | 4/53/39 | 0/68/26 | 0/74/26 | 0/60/42 | 0/73/29 | 2/62/41 | 0/85/27 | 13/58/53 | 13/63/54 |
| `npu-all+cpu` | 65/2/63 | 47/2/56 | 30/2/56 | 65/1/52 | 45/1/53 | 65/1/51 | 35/1/56 | 55/1/53 | 11/1/56 | 12/1/57 |
| `npu-all+gpu` | 49/9/25 | 30/27/54 | 21/30/55 | 43/24/52 | 31/27/53 | 42/23/56 | 22/30/59 | 33/31/57 | 15/50/52 | 15/49/48 |
| `npu-all+gpu+eltwise` | — | — | — | 41/21/55 | — | 42/21/55 | — | 34/27/56 | — | — |

Quota dei FLOP del forward sulla NPU: **0%** per `npu+*` sui modelli piccoli (nessun
matmul supera la soglia), **100%** su ResNet-18 e in tutte le varianti `npu-all`.

### 3.6 Errori e warning

| Evento | Quante | Dove | Causa / esito |
|---|---:|---|---|
| Timeout 3 h | 12 | ResNet-18 (CIFAR-10 e -100) in `cpu+gpu`, `npu+cpu`, `npu+gpu`, `npu+gpu-pipelined`, `npu-all+cpu`, `npu-all+gpu` | configurazioni 3,5-4,7× più lente della GPU: 15 epoche richiedono 2,8-3,8 h. Arrivate a 10-14 epoche su 15; dati per epoca salvati. |
| Interrotta | 1 | `gpu-intercepted` ResNet-18 CIFAR-10 | vecchia run fermata dal limite di 2 h del job in background (prima della suite definitiva). |
| `hipErrorLaunchFailure` | 1 | `cpu+gpu` CIFAR-10 CNN | crash del driver ROCm (gfx1152, supporto ancora "preview"); **rieseguita: completata senza errori**. Transitorio. |
| Forme rifiutate dalla NPU | 0 | — | tutte le forme compilate (fino a 26 per modello). |
| Divergenze (loss NaN/inf) | 0 | — | |
| Warning `Flash/Mem Efficient attention … experimental` | 3+3 | `gpu` nativo, Transformer | ROCm su gfx1152 non abilita l'attention fusa: PyTorch ripiega sulla versione "math". Innocuo; spiega perché la GPU non brilla sui Transformer. |
| Warning NumPy 2.4 `dtype(): align` | 4 | `cpu`, CIFAR | deprecazione nel caricamento dei pickle di CIFAR (torchvision). Innocuo. |

Nella prima versione del banco l'unico errore di metodo (baseline `cpu`/`gpu` che
passavano dall'intercettazione) è stato corretto. Quelle run sono conservate come
`*-intercepted` e misurano il costo del framework.

---

## 4. Analisi per set-up

### `gpu` — PyTorch nativo su Radeon 860M

**Cos'è:** training standard, forward e backward con i kernel ottimizzati di ROCm
(MIOpen per le convoluzioni).
**Vantaggi:** di gran lunga il più veloce sulle reti convoluzionali grandi (ResNet-18:
2,4× la CPU, 3,5× la migliore variante NPU); GPU al 91% di utilizzo; CPU quasi libera.
**Potenzialità:** è il riferimento da battere; con ROCm più maturo (attention fusa
abilitata su gfx1152) migliorerà anche sui Transformer.
**Limiti:** sui modelli piccoli il costo di lancio dei kernel domina: perde contro la
CPU su LSTM (2,2×), Transformer (1,3×) e CNN piccole. Supporto ROCm per gfx1152 ancora
in anteprima: un crash transitorio del driver durante la suite.
**Svantaggi:** richiede la build ROCm di PyTorch, che sulla CPU ha una BLAS generica
16× più lenta di MKL, quindi due ambienti Python separati.

### `cpu` — PyTorch nativo su Zen 5 + MKL

**Cos'è:** training standard su CPU.
**Vantaggi:** **il più veloce su tutti i modelli piccoli** (MLP escluso): LSTM 5,8 s
contro 12,9 s della GPU, Transformer 13,9 contro 19,0. Zero dipendenze esotiche,
deterministico, nessun crash.
**Potenzialità:** ottimo per prototipi e reti piccole o ricorrenti; lascia GPU e NPU
libere per altro.
**Limiti:** su ResNet-18 è 2,4× più lento della GPU; scala male con le convoluzioni
grandi.
**Svantaggi:** occupa il 60-70% della CPU, quindi il portatile resta poco reattivo
durante il training.

### `sim+gpu` — aritmetica NPU emulata su GPU

**Cos'è:** stesso percorso di splitgrad (intercettazione), ma il "backend" arrotonda
gli input a bf16 e accumula in fp32 sulla GPU, come la NPU.
**Vantaggi:** **dimostra che il bf16 nel forward non costa accuratezza** (tutte le
differenze entro il rumore, ResNet-18 compreso); permette di sviluppare e testare reti
nuove per splitgrad senza toccare la NPU.
**Potenzialità:** strumento di validazione per ogni nuova architettura prima di
mandarla sulla NPU.
**Limiti / svantaggi:** non misura niente della velocità della NPU; su ResNet costa
2× per via dell'intercettazione delle convoluzioni.

### `gpu-intercepted` / `cpu-intercepted` — costo del framework

**Cos'è:** splitgrad attivo ma senza NPU (backend `reference`).
**Cosa insegna:** sui modelli piccoli l'intercettazione è **gratuita o quasi**
(0,85-1,21× sulla GPU; sull'LSTM e sul Transformer è perfino più veloce del nativo,
perché le versioni scomposte evitano kernel ROCm poco ottimizzati). Sulle
convoluzioni grandi costa **2×** (im2col al posto di MIOpen), sulla CPU fino a 1,76×.
**Svantaggio principale:** l'im2col è il primo costo da eliminare (vedi §6).

### `cpu+gpu` — forward su CPU, backward su GPU

**Cos'è:** la divisione forward/backward senza NPU: i matmul del forward sulla CPU
(NumPy/OpenBLAS), tutto il resto sulla GPU.
**Vantaggi:** valida il meccanismo di split su un secondo backend; accuratezza identica.
**Potenzialità:** ha senso solo su macchine con CPU molto più potente della GPU, o per
liberare memoria GPU.
**Limiti / svantaggi:** **sempre il più lento tra i set-up "ragionevoli"** (1,7-3,9×
la GPU). Ogni matmul va e torna dalla GPU, NumPy non ha bf16 né fusioni e la build
ROCm di PyTorch ha una BLAS CPU lenta, quindi si usa NumPy/OpenBLAS. È la dimostrazione che **dividere il lavoro tra due
processori costa, a meno che il secondo non sia molto più veloce**.

### `npu+cpu` — NPU sopra soglia, backward su CPU (MKL)

**Cos'è:** l'idea di splitgrad su un PC senza GPU dedicata.
**Vantaggi:** sui modelli piccoli è veloce quanto `cpu` (la NPU non interviene, il
costo aggiuntivo è minimo: 0,82-1,15× la GPU); accuratezza piena. Non richiede ROCm.
**Potenzialità:** è il set-up più "portabile" su laptop Ryzen AI. Diventerà
interessante quando il percorso dati verso la NPU sarà efficiente (§6), perché il
backward su CPU MKL è il secondo più veloce.
**Limiti:** su ResNet-18 è la variante più lenta (4,3-4,5×): forward NPU lento (§3.4)
più backward su CPU.
**Svantaggi:** due ambienti (IRON + PyTorch CPU); la NPU non viene usata affatto sui
modelli piccoli.

### `npu+gpu` — l'idea originale di splitgrad

**Cos'è:** forward sulla NPU (matmul sopra soglia), backward e optimizer sulla GPU,
pesi bf16 aggiornati sulla NPU a ogni passo.
**Vantaggi:** funziona end-to-end su tutte le architetture, con **accuratezza
indistinguibile** dalla GPU. Su ResNet-18 sposta il 100% dei FLOP del forward sulla NPU
senza errori né forme rifiutate. In test (batch 512, pesi fermi) la NPU interviene
anche sui Transformer e la cache pesi funziona al 94%.
**Potenzialità:** è l'unico set-up che usa tre processori diversi. Con
il percorso dati ottimizzato (§6) il forward NPU, che nei microbenchmark è 2× la CPU a
1024³, potrebbe scaricare la GPU del 15-20% del lavoro (il forward vale ~1/6 del passo
su ResNet).
**Limiti:** sui modelli piccoli la NPU non interviene (soglia) e restano solo i costi
fissi (1,07-1,56×). Su ResNet-18 è 3,5× più lento (forward 15× più lento della GPU,
backward +30% per contesa di memoria).
**Svantaggi:** richiede IRON, XRT, ROCm e la compilazione delle forme alla prima
esecuzione; due runtime driver sullo stesso SoC.

### `npu+gpu-pipelined` — forward k+1 in parallelo al backward k

**Cos'è:** il forward del batch successivo parte, con i pesi del passo precedente, in
un thread mentre la GPU calcola il backward.
**Vantaggi:** **la variante NPU più veloce**: pari o migliore della GPU nativa sui
modelli piccoli (0,89-1,03×; 1,26× sull'MLP), perché nasconde il costo del forward
intercettato.
**Potenzialità:** è il modo giusto di usare un acceleratore separato: con un forward
NPU più veloce del backward GPU il forward diventerebbe "gratis".
**Limiti:** su ResNet-18 non aiuta (3,5×): il forward NPU (1,7 s) è più lungo del
backward (0,5 s), quindi non c'è niente da nascondere.
**Svantaggi:** **staleness di un passo**: −1,5 punti sul Transformer CIFAR-10, −1,2/−2,1
su ResNet-18, curve di apprendimento più lente nelle prime epoche (−5,6 punti
all'epoca 7 su CIFAR-10). Trascurabile su MNIST/Fashion.

### `npu-all+cpu` e `npu-all+gpu` — tutto il forward sulla NPU

**Cos'è:** soglia a 0: ogni matmul, anche minuscolo, va sulla NPU.
**Vantaggi:** stress test superato: decine di migliaia di lanci per epoca (oltre
100 000 su ResNet-18) senza errori, la NPU raggiunge il 65% di utilizzo, accuratezza piena (MNIST Transformer
96,35%, la migliore). Dimostra che ogni layer di ogni architettura gira sulla NPU.
**Potenzialità:** misura il costo fisso per lancio, quello che le ottimizzazioni del
§6 devono abbattere.
**Limiti:** 2,2-8,9× più lento della GPU. I matmul piccoli vengono riempiti fino agli
allineamenti hardware (M multiplo di 128, N multiplo di 256): un layer con 64 uscite
fa 4 volte il lavoro utile.
**Svantaggi:** curiosità misurata: `npu-all+cpu` è **più veloce** di `npu-all+gpu` sui
modelli piccoli (es. 98 s contro 155 s). Con il backward su CPU le attivazioni sono già
in RAM host, mentre con la GPU ogni matmul fa il giro GPU→host→NPU→host→GPU. Su
ResNet-18, dove il backward pesa di più, la GPU torna in vantaggio.

### `npu-all+gpu+eltwise` — anche GELU, softmax, LayerNorm sulla NPU

**Cos'è:** come `npu-all+gpu`, più i kernel element-wise NPU.
**Vantaggi:** i tre kernel funzionano in training reale; accuratezza −0,1/−0,2 punti
(GELU e softmax in bf16 hanno un errore di ~1,4·10⁻², LayerNorm fp32 5·10⁻⁷).
**Limiti / svantaggi:** +10-11% di tempo rispetto a `npu-all+gpu`. Un'operazione
element-wise trasferisce tanti dati quanti ne calcola: sulla NPU conviene solo se
**fusa** al matmul che la precede (il risultato non lascia la NPU).

---

## 5. Lezioni trasversali

1. **La correttezza numerica del forward bf16 è acquisita.** È il risultato più solido
   del banco: non serve più dimostrarla per ogni nuova rete, basta `sim+gpu`.
2. **La NPU di oggi è un acceleratore da inferenza dietro un collo di bottiglia**:
   splitgrad la usa come coprocessore "remoto", con dati che attraversano l'host a ogni
   chiamata, quando invece CPU, GPU e NPU condividono fisicamente la stessa RAM.
3. **La soglia di convenienza va calibrata contro il device del backward, non contro
   la CPU.** Oggi 5·10⁸ FLOP esclude tutti i modelli piccoli (giusto) ma include tutte
   le convoluzioni di ResNet (sbagliato contro una GPU con MIOpen).
4. **Le baseline vanno sempre misurate native**: senza la correzione metodologica,
   splitgrad su ResNet sarebbe sembrato "solo" 1,7× più lento di una GPU già penalizzata.
5. **La contesa conta**: sullo stesso SoC il lavoro della NPU rallenta il backward GPU
   del 20-40%. Le unità non sono indipendenti come in un PC con schede separate.
6. **La CPU Zen 5 + MKL è sottovalutata**: per reti sotto ~1 M parametri è la scelta
   più veloce e più semplice.

---

## 6. Cosa migliorare (in ordine di impatto atteso)

| # | Intervento | Problema che risolve | Impatto atteso |
|---|---|---|---|
| 1 | **Convoluzione nativa sulla NPU** (kernel conv2d AIE, già esempi in MLIR-AIE) invece di im2col + matmul | im2col 9× più grande dell'input, ~240 lanci/passo | il forward ResNet scende di un ordine di grandezza; è il collo principale |
| 2 | **Zero-copy**: buffer XRT condivisi con la memoria di PyTorch, conversione bf16 sulla NPU (o sulla GPU) invece che sull'host | copie GPU→host→NPU→host→GPU e conversioni in Python/NumPy | elimina la maggior parte dei ~5 ms per lancio |
| 3 | **Meno lanci, più grandi**: concatenare più layer o più blocchi in un solo xclbin; tile adattivi per ridurre il padding (M%128, N%256) | costo fisso per lancio, lavoro sprecato su layer stretti | migliora `npu-all` e i modelli piccoli |
| 4 | **Soglia auto-calibrata per forma e per device del backward** (microbenchmark alla prima esecuzione, salvato su disco) | soglia fissa tarata solo contro la CPU | la NPU usata solo dove conviene davvero |
| 5 | **Pipelining con compensazione della staleness** (weight prediction o delay-compensated SGD) | −1,2/−2,1 punti su CIFAR | recupera l'accuratezza mantenendo la velocità |
| 6 | **Element-wise fusi** (matmul + bias + GELU in un kernel) | i kernel element-wise isolati costano +10% | rende utili i kernel già scritti |
| 7 | **Banco di prova**: timeout di 5-6 h per ResNet, 3 seed, una run a batteria per l'energia | 12 run incomplete, rumore di seed, efficienza energetica non misurata | conclusioni più solide; misura dove la NPU dovrebbe vincere |
| 8 | **Metodi di training solo-forward** (MeZO/SPSA, Forward-Forward, DFA) | il backward non può andare sulla NPU | la NPU diventa il motore principale del training |

---

## 6bis. Aggiornamento: percorso dedicato delle convoluzioni (11 ottobre 2026)

Realizzato l'intervento n. 1 + 2 del §6 (ADR 0010): bf16 prima dell'im2col, blocchi
allineati alle immagini, double buffering, tile scelti per numero di canali,
zero-copy GPU→NPU sulla memoria condivisa dell'APU. Misure a regime (seconda epoca,
100 batch, ResNet-18 / CIFAR-10):

| Configurazione | s/passo prima | s/passo dopo | test set prima (s) | dopo (s) |
|---|---:|---:|---:|---:|
| `gpu` (riferimento) | 0,49 | 0,50 | 11,0 | 6,2 |
| `npu+gpu` | 1,72 | **0,75** | 97,0 | **19,4** |
| `npu+gpu-pipelined` | 1,73 | 0,75 | 95,0 | 20,5 |
| `npu-all+gpu` | 1,83 | 0,76 | 100,6 | 20,6 |
| `cpu` (riferimento) | 1,17 | 1,48* | 26,9 | 31,4 |
| `npu+cpu` | 2,19 | 1,59 | 113,4 | 50,6 |
| `npu-all+cpu` | 2,23 | 1,53 | 106,1 | 48,1 |

\* In questa sessione la CPU è risultata più lenta del 27% rispetto alla suite.

Il forward di ResNet-18 scende da 1032 a 274 ms; il training con NPU passa da 3,5× a
1,5× il tempo della GPU nativa. Il pipelining non porta più vantaggi: le copie GPU del
percorso zero-copy e le sincronizzazioni del thread del forward si serializzano con
il backward sulla stessa coda GPU. Le tabelle del §3 restano quelle della suite
originale; le run rifatte sono nel §6ter.

## 6ter. Campagna di verifica conv-v2 (11-12 ottobre 2026)

Tutti gli esperimenti toccati dal nuovo percorso delle convoluzioni sono stati
rifatti con run **complete** (15 epoche, train e test interi, limite 5 h), da un
unico commit pulito (`4a8c477`, registrato in ogni run), con lo script
`benchmarks/campaign_conv_v2.py`. 30 run su 30 completate, nessun errore.
Suite MLflow: `conv-v2`, `conv-v2-seed1`, `conv-v2-seed2`, `conv-v2-ablation`,
`conv-v2-energy`, `conv-v2-check`.

### ResNet-18: secondi per epoca e accuratezza finale

| Configurazione | CIFAR-10 prima → dopo | acc. | CIFAR-100 prima → dopo | acc. |
|---|---:|---:|---:|---:|
| `gpu` (controllo) | 193 → 196 | 91,02 | 195 (non rifatta) | 68,44 |
| `cpu` (controllo) | 456 → 446 | 91,02 | 459 (non rifatta) | 68,78 |
| `npu+gpu` | 672 → **272** (2,47×) | 90,93 | 669 → **269** (2,49×) | 67,78 |
| `npu+gpu-pipelined` | 675 → 292 (2,31×) | 90,05 | 680 → 306 (2,22×) | 66,52 |
| `npu-all+gpu` | 715 → 291 (2,46×) | 91,18 | 697 → 285 (2,45×) | 68,33 |
| `npu+cpu` | 856 → 585 (1,46×) | 91,05 | 841 → 569 (1,48×) | 68,87 |
| `npu-all+cpu` | 871 → 569 (1,53×) | 91,21 | 917 → 571 (1,61×) | 68,04 |

- `npu+gpu` è ora a **1,39×** il tempo della GPU nativa (prima 3,5×) ed è
  **1,64× più veloce della CPU nativa**.
- Con backward su CPU il guadagno è minore (1,5×): il backward della CPU, non
  toccato dalla modifica, domina il passo; restano 1,3× più lente della CPU nativa.
- Valutazione del test set: da 93-113 s a ~20 s (GPU) e ~46 s (CPU).
- CNN piccole in `npu-all+*`: 1,4-2,2× più veloci, accuratezza invariata.
- Il pipelining ora è più lento del sequenziale e perde 0,9-1,3 punti.

### Seed (ResNet-18, CIFAR-10)

| Configurazione | seed 0 / 1 / 2 | media ± dev. std | s/epoca |
|---|---|---:|---:|
| `gpu` | 91,02 / 90,63 / 90,92 | 90,86 ± 0,20 | 201 ± 4 |
| `npu+gpu` | 90,93 / 90,70 / 90,78 | 90,80 ± 0,12 | 290 ± 18 |

La differenza di accuratezza (0,06 punti) è inferiore alla variabilità tra seed.

### Energia (a batteria, 100 passi, seconda epoca)

| Configurazione | s/passo | potenza (W) | J/passo | test set (s) | test set (J) |
|---|---:|---:|---:|---:|---:|
| `gpu` | 0,506 | 43,5 | 21,6 | 6,8 | 185 |
| `npu+gpu` | 0,681 | 42,3 | 28,2 | 17,7 | 656 |
| `cpu` | 1,144 | 44,2 | 50,1 | 26,9 | 1104 |
| `npu+cpu` | 1,370 | 43,6 | 58,7 | 42,1 | 1702 |

La potenza di sistema è quasi uguale in tutte le configurazioni (42-44 W): il
SoC lavora al suo limite di potenza qualunque unità sia attiva, quindi l'energia
segue il tempo. Rispetto al training nativo sullo stesso dispositivo, usare la NPU
costa +31% (`npu+gpu`) e +17% (`npu+cpu`) di energia per passo; rispetto alla CPU
nativa, `npu+gpu` consuma 1,8× meno energia per passo.

### Ablazione dello zero-copy (100 passi a regime)

| Configurazione | s/passo | test set (s) | NPU % | GPU % | CPU % |
|---|---:|---:|---:|---:|---:|
| `npu+gpu` (zero-copy) | 0,735 | 20,1 | 23 | 73 | 17 |
| `npu+gpu-nozc` (copie via host) | 1,137 | 46,6 | 14 | 62 | 47 |

Lo zero-copy da solo vale 1,55× sul passo e 2,3× sulla valutazione; la loss è
identica fino all'ultima cifra (stessi calcoli, cambia solo il trasporto).

## 7. Quale set-up usare oggi

| Esigenza | Set-up consigliato |
|---|---|
| Massima velocità su reti convoluzionali o grandi | `gpu` |
| Reti piccole, ricorrenti, prototipi | `cpu` |
| Validare una nuova rete per splitgrad | `sim+gpu` (poi `npu+gpu` su poche epoche) |
| Ricerca su training eterogeneo NPU+GPU | `npu+gpu` (accuratezza piena) o `npu+gpu-pipelined` (velocità) |
| Laptop senza GPU usabile | `npu+cpu` |
| Inferenza / valutazione con pesi fermi | backend NPU: la cache pesi funziona e i batch grandi superano la soglia |
| Stress test e debug dei kernel NPU | `npu-all+cpu` |

---

## 8. Riprodurre

```bash
python -m splitgrad.bench.suite --suite standard --timeout-hours 3
```

```bash
python -m splitgrad.bench.report --suite-id standard
```

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Dettagli su ambienti, configurazioni e opzioni (`--datasets`, `--configs`,
`--rerun-configs`) nella [guida](README.md), §8.1. Le 12 run ResNet-18 arrivate al
timeout hanno occupato da sole 36 ore della suite.

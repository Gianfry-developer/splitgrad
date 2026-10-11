# Setup NPU su Windows (verificato il 2026-10-08)

Configurazione testata su HP OmniBook 5 16-ag1xxx, Ryzen AI 7 350 (NPU
"Krackan", XDNA 2), Windows 11 Home build 26300.

## Versioni che funzionano

| Componente | Versione | Dove |
|---|---|---|
| Driver NPU | 32.0.203.329 (XRT runtime **2.19.0**, firmware 1.0.21.43) | driver HP/AMD già installato. **Non serve aggiornarlo**, nonostante la guida IRON chieda la 2.21 |
| XRT SDK | **2.21.75** (`xrt_windows_sdk.zip`) | `C:\Xilinx\xrt_sdk_2.21.75\xrt_sdk\xrt` |
| mlir-aie (IRON) | **v1.4.4** (checkout del tag) + wheel `mlir_aie` 1.4.4 | `C:\dev\mlir-aie` |
| llvm-aie (Peano) | 22.0.0.2026092101 | installato da `iron_setup.py` |
| Python | 3.13.11 (Miniconda) | `<miniconda>\python.exe` |
| Visual Studio Community + C++/Clang, CMake | ultime da winget | — |

## Procedura

```powershell
# 1. Toolchain (una volta)
winget install -e --id Microsoft.VisualStudio.Community   # poi aggiungi C++ desktop, Windows SDK, CMake tools, Clang
winget install -e --id Kitware.CMake

# 2. XRT SDK: il pacchetto *precompilato*, NON il repository dei sorgenti
#    https://github.com/Xilinx/XRT/releases/download/2.21.75/xrt_windows_sdk.zip
#    estratto in C:\Xilinx\xrt_sdk_2.21.75  (deve contenere xrt_sdk\xrt\python\pyxrt.pyd)

# 3. IRON, sul tag di release (così il wheel installato combacia con gli esempi)
git clone --recurse-submodules https://github.com/Xilinx/mlir-aie.git C:\dev\mlir-aie
cd C:\dev\mlir-aie
git checkout v1.4.4
git submodule update --init --recursive
<miniconda>\python.exe utils\iron_setup.py --xrt-root C:\Xilinx\xrt_sdk_2.21.75\xrt_sdk\xrt

# 4. Ogni nuova shell
cd C:\dev\mlir-aie
. .\iron_env.ps1
```

## Verifica

```powershell
cd C:\dev\mlir-aie\programming_examples\getting_started\01_SAXPY
python saxpy.py                                   # -> PASS!

cd ..\..\basic\matrix_multiplication\whole_array
python whole_array.py --dev npu2 -M 1024 -K 1024 -N 1024 -m 32 -k 32 -n 32 `
    --n-aie-cols 8 --dtype_in bf16 --dtype_out f32 -i 10
```

## Problemi incontrati e soluzioni

| Sintomo | Causa | Soluzione |
|---|---|---|
| `ValueError: Unsupported device: npu` | IRON non riesce a importare `pyxrt` e ripiega in silenzio sulla CPU (`CPUOnlyTensor`) | Installare l'**SDK** (con `pyxrt.pyd`), non i sorgenti di XRT; indicarlo con `--xrt-root` |
| In `C:\Xilinx\XRT` c'era il repository dei sorgenti XRT (cartella bloccata da un processo, non rinominabile) | Clonato al posto dell'SDK | SDK estratto in una cartella separata `C:\Xilinx\xrt_sdk_2.21.75` |
| `TypeError: Runtime.__init__() takes from 1 to 2 positional arguments` | Checkout `main` (esempi 1.4.x) con il wheel stabile 1.3.4 | `git checkout v1.4.4`: un checkout su tag installa il wheel della stessa versione |
| La guida chiede XRT ≥ 2.21, il driver ha la 2.19 | — | Funziona lo stesso con l'SDK 2.21.75 (`pyxrt` apre il device "NPU Krackan") |

## Prestazioni misurate (matmul bf16 → fp32, `whole_array`, 10 iterazioni)

| Forma (M×K×N) | Colonne AIE | Tempo NPU | End-to-end | GFLOPS (NPU) |
|---|---|---|---|---|
| 512×512×512 | 4 | 0,46 ms | 1,50 ms | 580 |
| 1024×1024×1024 | 4 | 1,92 ms | 2,75 ms | 1.121 |
| 1024×1024×1024 | 8 | 1,12 ms | 1,96 ms | **1.923** |
| CPU PyTorch fp32, 1024³ | — | — | 4,89 ms | 439 |

"End-to-end" include la copia dei buffer da e verso la NPU. È il numero che
conta per splitgrad.

## Usare splitgrad con la NPU

splitgrad gira **dentro l'ambiente IRON** (`ironenv`), dove sono installati
anche PyTorch CPU e splitgrad in modalità modificabile:

```powershell
# una volta: PyTorch con ROCm per la Radeon 860M (gfx1152) + splitgrad
cd C:\dev\mlir-aie; . .\iron_env.ps1
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1152]==2.14.0+rocm10.1.0" torchvision
python -m pip install -e "C:\percorso\splitgrad[dev]"

# ogni sessione
cd C:\dev\mlir-aie; . .\iron_env.ps1
cd C:\percorso\splitgrad
python -m pytest -m npu                                   # test sull'hardware
python examples\train_mnist.py --model mlp --backend npu  # training con forward sulla NPU
```

`backend="auto"` sceglie da solo `npu` quando l'ambiente IRON è attivo e
`device="auto"` sceglie la GPU (`cuda`, che con ROCm indica la Radeon 860M).

Note sulla GPU:
- `torch-directml` non è utilizzabile: è fermo a PyTorch 2.4.1 e a Python
  ≤ 3.12, mentre `pyxrt` richiede Python 3.13 (ADR 0006).
- Il `torchvision` da PyPI è una build CPU: dataset e trasformazioni
  funzionano.
- Con la build ROCm le operazioni su CPU sono molto più lente della build
  solo-CPU: per i confronti solo-CPU usa `.venv`.
L'ambiente `.venv` del progetto resta per lo sviluppo senza NPU (test `sim`, CI).

### Limiti misurati del kernel matmul (IRON 1.4.4, XDNA 2)

- Allineamento: M multiplo di 128 (4 righe × 32), K di 32, N di 256 (8 colonne × 32). splitgrad aggiunge zeri e ritaglia il risultato.
- Una dimensione fino a **16.384** compila, **32.768** no (limiti dei descrittori DMA). splitgrad divide le matrici più grandi in blocchi da 2048×2048×4096 e somma in fp32 i blocchi lungo K.
- Prima compilazione di una forma: ~2,5 s, poi in cache (`%USERPROFILE%\.npu\cache`).
- Costo fisso per chiamata: ~0,13 ms di lancio diretto via `pyxrt` (0,7 ms passando dal runtime di IRON), più i trasferimenti. Sotto `min_flops` (default 5·10⁸, il pareggio misurato con la CPU) la moltiplicazione resta sul device.

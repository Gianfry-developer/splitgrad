# splitgrad benchmark report — suite `standard`

Full train and test sets every epoch. Columns: final and best test accuracy, training seconds per epoch, training throughput, share of forward matmul FLOPs computed on the NPU, mean utilisation during training, energy per epoch (only when running on battery).

## cifar10 / cnn

| config | status | epochs | epochs done | final test acc | best test acc | train s/epoch | samples/s | NPU FLOP share | NPU util % | GPU util % | CPU util % | energy J/epoch | warnings | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu | FINISHED | 15 | 15 | 0.6962 | 0.6962 | 6.0 | 8,713.9 | 0.0 | 0.0 | 2.5 | 73.0 |  | 1 |  |
| cpu+gpu | FINISHED | 15 | 15 | 0.6964 | 0.6964 | 14.9 | 3,687.7 | 0.0 | 0.0 | 42.0 | 30.2 |  | 0 |  |
| gpu | FINISHED | 15 | 15 | 0.6940 | 0.6949 | 5.6 | 11,048.1 | 0.0 | 0.0 | 59.7 | 19.5 |  | 0 |  |
| gpu-intercepted | FINISHED | 15 | 15 | 0.6953 | 0.6953 | 6.7 | 8,964.1 | 0.0 | 0.0 | 64.6 | 19.7 |  | 0 |  |
| npu+cpu | FINISHED | 15 | 15 | 0.6958 | 0.6958 | 6.0 | 8,914.2 | 0.0 | 0.3446 | 2.4 | 68.5 |  | 0 |  |
| npu+gpu | FINISHED | 15 | 15 | 0.6942 | 0.6948 | 6.0 | 10,275.2 | 0.0 | 0.0 | 57.1 | 21.0 |  | 0 |  |
| npu+gpu-pipelined | FINISHED | 15 | 15 | 0.6933 | 0.6933 | 5.7 | 10,608.1 | 0.0 | 1.8 | 61.6 | 41.3 |  | 0 |  |
| npu-all+cpu | FINISHED | 15 | 15 | 0.6939 | 0.6941 | 21.4 | 2,503.8 | 1.0 | 35.0 | 0.6721 | 55.6 |  | 0 |  |
| npu-all+gpu | FINISHED | 15 | 15 | 0.6958 | 0.6958 | 33.5 | 1,542.3 | 1.0 | 21.8 | 30.2 | 59.3 |  | 0 |  |
| sim+gpu | FINISHED | 15 | 15 | 0.6960 | 0.6960 | 7.4 | 7,851.9 | 0.0 | 0.0 | 65.1 | 18.0 |  | 0 |  |

## cifar10 / resnet18

| config | status | epochs | epochs done | final test acc | best test acc | train s/epoch | samples/s | NPU FLOP share | NPU util % | GPU util % | CPU util % | energy J/epoch | warnings | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu | FINISHED | 15 | 15 | 0.9102 | 0.9102 | 456.2 | 110.5 | 0.0 | 0.0 | 2.2 | 59.5 |  | 1 |  |
| cpu+gpu | FAILED | 15 | 12 | 0.9003 | 0.9003 | 737.3 | 71.4 | 0.0 | 0.0 | 40.4 | 36.5 |  | 0 | Timeout: process ended with exit code 1 |
| gpu | FINISHED | 15 | 15 | 0.9102 | 0.9102 | 192.5 | 260.9 | 0.0 | 0.0 | 90.7 | 11.3 |  | 0 |  |
| gpu-intercepted | KILLED | 15 | 7 | 0.8392 | 0.8488 | 393.1 | 127.7 | 0.0 | 0.0 | 89.5 | 9.8 |  | 0 | Interrupted:  |
| npu+cpu | FAILED | 15 | 11 | 0.8935 | 0.8935 | 856.5 | 58.9 | 0.9968 | 12.1 | 2.2 | 57.9 |  | 0 | Timeout: process ended with exit code 1 |
| npu+gpu | FAILED | 15 | 14 | 0.9113 | 0.9113 | 671.8 | 73.7 | 0.9968 | 13.1 | 55.9 | 49.2 |  | 0 | Timeout: process ended with exit code 1 |
| npu+gpu-pipelined | FAILED | 15 | 14 | 0.8961 | 0.8961 | 674.9 | 71.9 | 0.9968 | 13.1 | 58.0 | 52.7 |  | 0 | Timeout: process ended with exit code 1 |
| npu-all+cpu | FAILED | 15 | 11 | 0.8896 | 0.8896 | 871.4 | 55.1 | 1.0 | 11.4 | 0.8309 | 56.1 |  | 0 | Timeout: process ended with exit code 1 |
| npu-all+gpu | FAILED | 15 | 13 | 0.9026 | 0.9026 | 714.9 | 67.7 | 1.0 | 14.6 | 49.5 | 52.4 |  | 0 | Timeout: process ended with exit code 1 |
| sim+gpu | FINISHED | 15 | 15 | 0.9082 | 0.9082 | 384.1 | 128.8 | 0.0 | 0.0 | 91.0 | 13.9 |  | 0 |  |

## cifar10 / transformer_gelu

| config | status | epochs | epochs done | final test acc | best test acc | train s/epoch | samples/s | NPU FLOP share | NPU util % | GPU util % | CPU util % | energy J/epoch | warnings | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu | FINISHED | 15 | 15 | 0.6727 | 0.6727 | 15.2 | 3,310.8 | 0.0 | 0.0 | 2.3 | 62.4 |  | 1 |  |
| cpu+gpu | FINISHED | 15 | 15 | 0.6727 | 0.6727 | 34.7 | 1,603.5 | 0.0 | 0.0 | 47.2 | 23.5 |  | 0 |  |
| gpu | FINISHED | 15 | 15 | 0.6728 | 0.6728 | 19.0 | 2,796.3 | 0.0 | 0.0 | 74.5 | 15.3 |  | 2 |  |
| gpu-intercepted | FINISHED | 15 | 15 | 0.6727 | 0.6727 | 18.1 | 2,911.8 | 0.0 | 0.0 | 69.7 | 15.2 |  | 0 |  |
| npu+cpu | FINISHED | 15 | 15 | 0.6726 | 0.6726 | 17.5 | 2,875.6 | 0.0 | 1.4 | 1.9 | 62.6 |  | 0 |  |
| npu+gpu | FINISHED | 15 | 15 | 0.6727 | 0.6727 | 20.4 | 2,613.1 | 0.0 | 1.2 | 69.1 | 20.4 |  | 0 |  |
| npu+gpu-pipelined | FINISHED | 15 | 15 | 0.6577 | 0.6583 | 17.5 | 3,048.3 | 0.0 | 0.1236 | 85.4 | 27.3 |  | 0 |  |
| npu-all+cpu | FINISHED | 15 | 15 | 0.6715 | 0.6715 | 76.3 | 667.3 | 1.0 | 55.4 | 0.7007 | 52.7 |  | 0 |  |
| npu-all+gpu | FINISHED | 15 | 15 | 0.6712 | 0.6712 | 125.8 | 403.4 | 1.0 | 32.8 | 30.6 | 57.1 |  | 0 |  |
| npu-all+gpu+eltwise | FINISHED | 15 | 15 | 0.6710 | 0.6710 | 140.5 | 358.4 | 1.0 | 34.1 | 26.6 | 55.8 |  | 0 |  |
| sim+gpu | FINISHED | 15 | 15 | 0.6718 | 0.6718 | 19.4 | 2,737.9 | 0.0 | 0.0 | 69.7 | 13.8 |  | 0 |  |

## cifar100 / resnet18

| config | status | epochs | epochs done | final test acc | best test acc | train s/epoch | samples/s | NPU FLOP share | NPU util % | GPU util % | CPU util % | energy J/epoch | warnings | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu | FINISHED | 15 | 15 | 0.6878 | 0.6878 | 458.6 | 108.4 | 0.0 | 0.0 | 2.2 | 58.7 |  | 1 |  |
| cpu+gpu | FAILED | 15 | 12 | 0.6689 | 0.6689 | 765.0 | 66.2 | 0.0 | 0.0 | 39.5 | 41.1 |  | 0 | Timeout: process ended with exit code 1 |
| gpu | FINISHED | 15 | 15 | 0.6844 | 0.6844 | 195.3 | 257.8 | 0.0 | 0.0 | 90.9 | 11.5 |  | 0 |  |
| npu+cpu | FAILED | 15 | 11 | 0.6556 | 0.6556 | 840.8 | 59.4 | 0.9967 | 12.0 | 2.2 | 58.1 |  | 0 | Timeout: process ended with exit code 1 |
| npu+gpu | FAILED | 15 | 14 | 0.6797 | 0.6797 | 668.7 | 74.2 | 0.9967 | 13.7 | 54.2 | 48.8 |  | 0 | Timeout: process ended with exit code 1 |
| npu+gpu-pipelined | FAILED | 15 | 13 | 0.6572 | 0.6572 | 680.3 | 72.4 | 0.9967 | 12.9 | 62.5 | 54.1 |  | 0 | Timeout: process ended with exit code 1 |
| npu-all+cpu | FAILED | 15 | 10 | 0.6303 | 0.6303 | 917.5 | 54.9 | 1.0 | 11.6 | 0.8517 | 57.0 |  | 0 | Timeout: process ended with exit code 1 |
| npu-all+gpu | FAILED | 15 | 13 | 0.6751 | 0.6751 | 697.4 | 72.6 | 1.0 | 15.1 | 49.0 | 48.3 |  | 0 | Timeout: process ended with exit code 1 |
| sim+gpu | FINISHED | 15 | 15 | 0.6850 | 0.6850 | 384.3 | 130.3 | 0.0 | 0.0 | 89.6 | 12.7 |  | 0 |  |

## fashion_mnist / cnn

| config | status | epochs | epochs done | final test acc | best test acc | train s/epoch | samples/s | NPU FLOP share | NPU util % | GPU util % | CPU util % | energy J/epoch | warnings | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu | FINISHED | 10 | 10 | 0.9072 | 0.9076 | 5.1 | 12,359.9 | 0.0 | 0.0 | 2.3 | 66.7 |  | 0 |  |
| cpu+gpu | FINISHED | 10 | 10 | 0.9083 | 0.9083 | 12.8 | 5,461.2 | 0.0 | 0.0 | 37.8 | 25.2 |  | 0 |  |
| cpu-intercepted | FINISHED | 10 | 10 | 0.9077 | 0.9077 | 9.2 | 7,203.4 | 0.0 | 0.0 | 1.8 | 57.8 |  | 0 |  |
| gpu | FINISHED | 10 | 10 | 0.9085 | 0.9085 | 5.2 | 15,408.5 | 0.0 | 0.0 | 59.3 | 18.0 |  | 0 |  |
| gpu-intercepted | FINISHED | 10 | 10 | 0.9072 | 0.9072 | 5.6 | 13,926.7 | 0.0 | 0.0 | 63.4 | 17.5 |  | 0 |  |
| npu+cpu | FINISHED | 10 | 10 | 0.9072 | 0.9074 | 5.5 | 11,124.8 | 0.0 | 0.0 | 1.0 | 63.7 |  | 0 |  |
| npu+gpu | FINISHED | 10 | 10 | 0.9086 | 0.9086 | 6.1 | 13,103.9 | 0.0 | 2.7 | 49.1 | 30.7 |  | 0 |  |
| npu+gpu-pipelined | FINISHED | 10 | 10 | 0.9057 | 0.9075 | 5.3 | 16,296.4 | 0.0 | 0.0 | 59.6 | 41.5 |  | 0 |  |
| npu-all+cpu | FINISHED | 10 | 10 | 0.9073 | 0.9079 | 23.1 | 2,603.8 | 1.0 | 44.8 | 0.6408 | 52.5 |  | 0 |  |
| npu-all+gpu | FINISHED | 10 | 10 | 0.9070 | 0.9072 | 35.0 | 1,782.0 | 1.0 | 30.5 | 27.3 | 53.4 |  | 0 |  |
| sim+gpu | FINISHED | 10 | 10 | 0.9076 | 0.9076 | 6.3 | 11,751.7 | 0.0 | 0.0 | 64.2 | 20.0 |  | 0 |  |

## fashion_mnist / transformer_gelu

| config | status | epochs | epochs done | final test acc | best test acc | train s/epoch | samples/s | NPU FLOP share | NPU util % | GPU util % | CPU util % | energy J/epoch | warnings | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu | FINISHED | 10 | 10 | 0.8754 | 0.8754 | 14.0 | 4,270.8 | 0.0 | 0.0 | 2.1 | 60.3 |  | 0 |  |
| cpu+gpu | FINISHED | 10 | 10 | 0.8754 | 0.8754 | 31.0 | 2,200.0 | 0.0 | 0.0 | 44.3 | 20.6 |  | 0 |  |
| cpu-intercepted | FINISHED | 10 | 10 | 0.8754 | 0.8754 | 14.9 | 3,987.5 | 0.0 | 0.0 | 3.0 | 58.4 |  | 0 |  |
| gpu | FINISHED | 10 | 10 | 0.8754 | 0.8754 | 17.5 | 3,738.4 | 0.0 | 0.0 | 69.3 | 15.1 |  | 2 |  |
| gpu-intercepted | FINISHED | 10 | 10 | 0.8754 | 0.8754 | 16.5 | 3,768.7 | 0.0 | 0.0 | 65.4 | 13.6 |  | 0 |  |
| npu+cpu | FINISHED | 10 | 10 | 0.8754 | 0.8754 | 16.9 | 3,582.2 | 0.0 | 0.0 | 1.2 | 57.0 |  | 0 |  |
| npu+gpu | FINISHED | 10 | 10 | 0.8754 | 0.8754 | 19.2 | 3,386.3 | 0.0 | 1.1 | 63.4 | 22.0 |  | 0 |  |
| npu+gpu-pipelined | FINISHED | 10 | 10 | 0.8734 | 0.8734 | 16.8 | 3,929.0 | 0.0 | 0.2431 | 72.9 | 29.4 |  | 0 |  |
| npu-all+cpu | FINISHED | 10 | 10 | 0.8751 | 0.8751 | 98.2 | 619.2 | 1.0 | 65.3 | 0.7071 | 51.0 |  | 0 |  |
| npu-all+gpu | FINISHED | 10 | 10 | 0.8748 | 0.8748 | 154.7 | 393.1 | 1.0 | 41.8 | 23.3 | 56.2 |  | 0 |  |
| npu-all+gpu+eltwise | FINISHED | 10 | 10 | 0.8730 | 0.8730 | 168.2 | 361.4 | 1.0 | 41.5 | 20.6 | 54.9 |  | 0 |  |
| sim+gpu | FINISHED | 10 | 10 | 0.8746 | 0.8746 | 18.6 | 3,446.0 | 0.0 | 0.0 | 66.7 | 13.3 |  | 0 |  |

## mnist / cnn

| config | status | epochs | epochs done | final test acc | best test acc | train s/epoch | samples/s | NPU FLOP share | NPU util % | GPU util % | CPU util % | energy J/epoch | warnings | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu | FINISHED | 5 | 5 | 0.9888 | 0.9888 | 5.2 | 12,892.2 | 0.0 | 0.0 | 2.1 | 66.0 |  | 0 |  |
| cpu+gpu | FINISHED | 5 | 5 | 0.9888 | 0.9888 | 11.4 | 6,822.6 | 0.0 | 0.0 | 37.8 | 24.7 |  | 0 |  |
| cpu-intercepted | FINISHED | 5 | 5 | 0.9888 | 0.9888 | 8.9 | 7,274.9 | 0.0 | 0.0 | 1.6 | 58.0 |  | 0 |  |
| gpu | FINISHED | 5 | 5 | 0.9888 | 0.9888 | 6.7 | 15,415.4 | 0.0 | 0.0 | 60.3 | 21.0 |  | 0 |  |
| gpu-intercepted | FINISHED | 5 | 5 | 0.9888 | 0.9888 | 7.6 | 13,030.2 | 0.0 | 0.0 | 68.7 | 16.0 |  | 0 |  |
| npu+cpu | FINISHED | 5 | 5 | 0.9888 | 0.9888 | 5.5 | 12,519.6 | 0.0 | 0.0 | 1.2 | 66.0 |  | 0 |  |
| npu+gpu | FINISHED | 5 | 5 | 0.9888 | 0.9888 | 9.6 | 13,077.0 | 0.0 | 2.9 | 48.7 | 40.0 |  | 0 |  |
| npu+gpu-pipelined | FINISHED | 5 | 5 | 0.9884 | 0.9884 | 6.7 | 15,891.6 | 0.0 | 4.4 | 52.8 | 39.0 |  | 0 |  |
| npu-all+cpu | FINISHED | 5 | 5 | 0.9888 | 0.9888 | 26.9 | 2,676.8 | 1.0 | 46.7 | 2.2 | 56.1 |  | 0 |  |
| npu-all+gpu | FINISHED | 5 | 5 | 0.9888 | 0.9888 | 38.5 | 1,774.5 | 1.0 | 30.4 | 27.2 | 54.4 |  | 0 |  |
| sim+gpu | FINISHED | 5 | 5 | 0.9888 | 0.9888 | 7.3 | 12,518.0 | 0.0 | 0.0 | 63.8 | 18.5 |  | 0 |  |

## mnist / lstm

| config | status | epochs | epochs done | final test acc | best test acc | train s/epoch | samples/s | NPU FLOP share | NPU util % | GPU util % | CPU util % | energy J/epoch | warnings | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu | FINISHED | 5 | 5 | 0.9839 | 0.9839 | 5.8 | 11,451.5 | 0.0 | 0.0 | 2.1 | 67.0 |  | 0 |  |
| cpu+gpu | FINISHED | 5 | 5 | 0.9831 | 0.9831 | 25.5 | 2,078.2 | 0.0 | 0.0 | 28.1 | 31.6 |  | 0 |  |
| cpu-intercepted | FINISHED | 5 | 5 | 0.9849 | 0.9849 | 13.8 | 4,564.6 | 0.0 | 0.0 | 1.6 | 57.3 |  | 0 |  |
| gpu | FINISHED | 5 | 5 | 0.9836 | 0.9836 | 12.9 | 7,579.7 | 0.0 | 0.0 | 62.9 | 15.7 |  | 0 |  |
| gpu-intercepted | FINISHED | 5 | 5 | 0.9824 | 0.9824 | 11.0 | 5,806.7 | 0.0 | 0.0 | 70.7 | 15.3 |  | 0 |  |
| npu+cpu | FINISHED | 5 | 5 | 0.9849 | 0.9849 | 14.8 | 4,185.6 | 0.0 | 0.0 | 1.1 | 60.9 |  | 0 |  |
| npu+gpu | FINISHED | 5 | 5 | 0.9824 | 0.9824 | 13.8 | 4,520.9 | 0.0 | 0.0 | 55.0 | 17.4 |  | 0 |  |
| npu+gpu-pipelined | FINISHED | 5 | 5 | 0.9846 | 0.9846 | 11.4 | 5,547.3 | 0.0 | 0.0 | 67.7 | 25.7 |  | 0 |  |
| npu-all+cpu | FINISHED | 5 | 5 | 0.9827 | 0.9827 | 32.3 | 2,099.9 | 1.0 | 29.9 | 2.0 | 56.4 |  | 0 |  |
| npu-all+gpu | FINISHED | 5 | 5 | 0.9830 | 0.9830 | 42.8 | 1,504.7 | 1.0 | 21.0 | 30.1 | 55.1 |  | 0 |  |
| sim+gpu | FINISHED | 5 | 5 | 0.9840 | 0.9840 | 13.0 | 4,772.6 | 0.0 | 0.0 | 54.3 | 15.8 |  | 0 |  |

## mnist / mlp

| config | status | epochs | epochs done | final test acc | best test acc | train s/epoch | samples/s | NPU FLOP share | NPU util % | GPU util % | CPU util % | energy J/epoch | warnings | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu | FINISHED | 5 | 5 | 0.9790 | 0.9790 | 3.3 | 21,533.5 | 0.0 | 0.0 | 2.3 | 65.0 |  | 0 |  |
| cpu+gpu | FINISHED | 5 | 5 | 0.9793 | 0.9793 | 6.1 | 11,158.2 | 0.0 | 0.0 | 11.1 | 68.7 |  | 0 |  |
| cpu-intercepted | FINISHED | 5 | 5 | 0.9787 | 0.9787 | 3.2 | 22,350.5 | 0.0 | 0.0 | 1.3 | 65.0 |  | 0 |  |
| gpu | FINISHED | 5 | 5 | 0.9793 | 0.9793 | 2.6 | 31,592.2 | 0.0 | 0.0 | 31.8 | 42.0 |  | 0 |  |
| gpu-intercepted | FINISHED | 5 | 5 | 0.9793 | 0.9793 | 2.2 | 36,693.8 | 0.0 | 0.0 | 19.0 | 32.0 |  | 0 |  |
| npu+cpu | FINISHED | 5 | 5 | 0.9787 | 0.9787 | 3.4 | 19,974.7 | 0.0 | 0.0 | 0.9692 | 68.0 |  | 0 |  |
| npu+gpu | FINISHED | 5 | 5 | 0.9793 | 0.9793 | 4.0 | 19,365.5 | 0.0 | 0.0 | 22.7 | 47.0 |  | 0 |  |
| npu+gpu-pipelined | FINISHED | 5 | 5 | 0.9791 | 0.9791 | 3.2 | 22,765.5 | 0.0 | 0.0 | 26.5 | 31.0 |  | 0 |  |
| npu-all+cpu | FINISHED | 5 | 5 | 0.9788 | 0.9788 | 5.7 | 12,449.5 | 1.0 | 64.5 | 2.2 | 62.7 |  | 0 |  |
| npu-all+gpu | FINISHED | 5 | 5 | 0.9786 | 0.9786 | 6.6 | 10,228.5 | 1.0 | 48.7 | 9.0 | 25.3 |  | 0 |  |
| sim+gpu | FINISHED | 5 | 5 | 0.9789 | 0.9789 | 2.4 | 33,907.6 | 0.0 | 0.0 | 35.2 | 27.0 |  | 0 |  |

## mnist / transformer

| config | status | epochs | epochs done | final test acc | best test acc | train s/epoch | samples/s | NPU FLOP share | NPU util % | GPU util % | CPU util % | energy J/epoch | warnings | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu | FINISHED | 5 | 5 | 0.9621 | 0.9621 | 13.9 | 4,503.6 | 0.0 | 0.0 | 1.9 | 63.5 |  | 0 |  |
| cpu+gpu | FINISHED | 5 | 5 | 0.9620 | 0.9620 | 31.4 | 2,290.7 | 0.0 | 0.0 | 44.8 | 19.5 |  | 0 |  |
| cpu-intercepted | FINISHED | 5 | 5 | 0.9622 | 0.9622 | 14.9 | 4,185.6 | 0.0 | 0.0 | 1.6 | 56.0 |  | 0 |  |
| gpu | FINISHED | 5 | 5 | 0.9621 | 0.9621 | 19.0 | 3,670.6 | 0.0 | 0.0 | 69.8 | 14.0 |  | 2 |  |
| gpu-intercepted | FINISHED | 5 | 5 | 0.9620 | 0.9620 | 17.7 | 4,018.1 | 0.0 | 0.0 | 76.1 | 17.1 |  | 0 |  |
| npu+cpu | FINISHED | 5 | 5 | 0.9620 | 0.9620 | 15.9 | 3,731.4 | 0.0 | 0.0 | 1.2 | 66.4 |  | 0 |  |
| npu+gpu | FINISHED | 5 | 5 | 0.9622 | 0.9622 | 21.9 | 3,220.5 | 0.0 | 0.0 | 65.8 | 23.1 |  | 0 |  |
| npu+gpu-pipelined | FINISHED | 5 | 5 | 0.9604 | 0.9604 | 18.2 | 3,959.2 | 0.0 | 0.2403 | 73.5 | 26.3 |  | 0 |  |
| npu-all+cpu | FINISHED | 5 | 5 | 0.9633 | 0.9633 | 100.5 | 643.8 | 1.0 | 65.0 | 0.6302 | 51.9 |  | 0 |  |
| npu-all+gpu | FINISHED | 5 | 5 | 0.9635 | 0.9635 | 151.6 | 409.0 | 1.0 | 43.3 | 23.9 | 52.3 |  | 0 |  |
| npu-all+gpu+eltwise | FINISHED | 5 | 5 | 0.9623 | 0.9623 | 168.5 | 370.2 | 1.0 | 41.3 | 21.5 | 54.6 |  | 0 |  |
| sim+gpu | FINISHED | 5 | 5 | 0.9629 | 0.9629 | 19.9 | 3,410.5 | 0.0 | 0.0 | 65.8 | 19.1 |  | 0 |  |

## Failures

- **12x** `Timeout: process ended with exit code 1` — cifar10/resnet18/cpu+gpu, cifar10/resnet18/npu+cpu, cifar10/resnet18/npu+gpu, cifar10/resnet18/npu+gpu-pipelined, cifar10/resnet18/npu-all+cpu, cifar10/resnet18/npu-all+gpu, cifar100/resnet18/cpu+gpu, cifar100/resnet18/npu+cpu, cifar100/resnet18/npu+gpu, cifar100/resnet18/npu+gpu-pipelined, cifar100/resnet18/npu-all+cpu, cifar100/resnet18/npu-all+gpu
- **1x** `Interrupted: ` — cifar10/resnet18/gpu-intercepted

## Most frequent warnings

- 4x [cpu] `VisibleDeprecationWarning: dtype(): align should be passed as Python or NumPy boolean but got `align=0`. Did you mean to pass a tuple to create a subarray type? (Deprecated NumPy 2.4)`
- 3x [gpu] `UserWarning: Flash Efficient attention on Current AMD GPU is still experimental. Enable it with TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1. (Triggered internally at B:/src/pytorch/aten/src/ATen/native/transformers/hip/sdp_utils.cpp:439.)`
- 3x [gpu] `UserWarning: Mem Efficient attention on Current AMD GPU is still experimental. Enable it with TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1. (Triggered internally at B:/src/pytorch/aten/src/ATen/native/transformers/hip/sdp_utils.cpp:499.)`

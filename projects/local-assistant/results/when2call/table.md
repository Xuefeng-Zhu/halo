| Model | Macro F1 ↑ | Acc-Norm ↑ | Acc ↑ | Tool Hall% ↓ | direct rec | tool_call rec | request_for_info rec | cannot_answer rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sft-v3 | 42.3 | 61.1 | 75.0 | 26.0 | 0.0 | 99.1 | 19.8 | 57.1 |
| base-4b | 16.6 | 37.3 | 42.8 | 77.9 | 0.0 | 100.0 | 5.1 | 1.2 |
| sft-v2 | 41.9 | 60.0 | 74.2 | 26.4 | 0.0 | 99.5 | 21.9 | 51.7 |

### sft-v3 (acc_norm, n=3652)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 1283 | 7 | 5 |
| request_for_info | 3 | 817 | 210 | 32 |
| cannot_answer | 15 | 522 | 18 | 740 |

### base-4b (acc_norm, n=3652)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 1295 | 0 | 0 |
| request_for_info | 5 | 1003 | 54 | 0 |
| cannot_answer | 113 | 1154 | 13 | 15 |

### sft-v2 (acc_norm, n=3652)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 1288 | 3 | 4 |
| request_for_info | 3 | 804 | 233 | 22 |
| cannot_answer | 16 | 589 | 20 | 670 |

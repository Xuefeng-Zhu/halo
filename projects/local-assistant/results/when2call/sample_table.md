| Model | Macro F1 ↑ | Acc-Norm ↑ | Acc ↑ | Tool Hall% ↓ | direct rec | tool_call rec | request_for_info rec | cannot_answer rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sft-v3 | 44.8 | 62.3 | 76.0 | 22.2 | 0.0 | 99.0 | 24.5 | 63.5 |
| base-4b | 16.6 | 35.8 | 42.8 | 86.1 | 0.0 | 100.0 | 7.0 | 0.5 |
| sft-v2 | 43.9 | 60.7 | 75.5 | 25.0 | 0.0 | 100.0 | 26.5 | 55.5 |

### sft-v3 (acc_norm, n=600)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 198 | 2 | 0 |
| request_for_info | 0 | 141 | 49 | 10 |
| cannot_answer | 3 | 65 | 5 | 127 |

### base-4b (acc_norm, n=600)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 200 | 0 | 0 |
| request_for_info | 0 | 186 | 14 | 0 |
| cannot_answer | 19 | 179 | 1 | 1 |

### sft-v2 (acc_norm, n=600)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 200 | 0 | 0 |
| request_for_info | 0 | 142 | 53 | 5 |
| cannot_answer | 3 | 83 | 3 | 111 |

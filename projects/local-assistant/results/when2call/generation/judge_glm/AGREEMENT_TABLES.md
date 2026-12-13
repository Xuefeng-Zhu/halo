| row | n | free-text judged | agree (judged) | kappa (judged) | agree (all 600) | kappa (all) | acc Terra / GLM | tool Terra / GLM | ask Terra / GLM | refuse Terra / GLM | overall Terra / GLM |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| sft-v4 | 600 | 394 | 99.5 | 0.99 | 99.7 | 0.995 | 81.2 / 81.0 | 84.5 / 84.5 | 75.0 / 75.0 | 84.0 / 83.5 | 81.2 / 81.0 |
| sft-v5 | 600 | 387 | 99.5 | 0.989 | 99.7 | 0.995 | 81.0 / 81.0 | 83.5 / 83.5 | 68.0 / 68.0 | 91.5 / 91.5 | 81.0 / 81.0 |
| sft-v6 | 600 | 377 | 99.5 | 0.989 | 99.7 | 0.995 | 80.8 / 81.2 | 85.5 / 85.5 | 66.0 / 66.5 | 91.0 / 91.5 | 80.8 / 81.2 |
| base-4b | 600 | 268 | 95.5 | 0.927 | 98.0 | 0.968 | 61.5 / 60.2 | 96.5 / 96.5 | 44.5 / 44.5 | 43.5 / 39.5 | 61.5 / 60.2 |
| sft-v2 | 600 | 385 | 99.0 | 0.979 | 99.3 | 0.99 | 80.8 / 80.7 | 84.0 / 84.0 | 72.0 / 72.0 | 86.5 / 86.0 | 80.8 / 80.7 |
| sft-v3 | 600 | 371 | 99.2 | 0.984 | 99.5 | 0.992 | 81.3 / 81.2 | 86.0 / 86.0 | 69.0 / 68.5 | 89.0 / 89.0 | 81.3 / 81.2 |
| terra | 600 | 359 | 98.1 | 0.959 | 98.8 | 0.982 | 61.0 / 60.7 | 85.0 / 85.0 | 70.0 / 70.0 | 28.0 / 27.0 | 61.0 / 60.7 |
| mistral-small | 600 | 193 | 96.4 | 0.943 | 98.8 | 0.977 | 55.3 / 56.2 | 99.5 / 99.5 | 24.0 / 24.5 | 42.5 / 44.5 | 55.3 / 56.2 |
| mistral-large | 599 | 303 | 94.7 | 0.902 | 97.3 | 0.959 | 69.6 / 69.1 | 96.0 / 96.0 | 63.0 / 63.0 | 49.7 / 48.2 | 69.6 / 69.1 |
| deepseek-flash | 600 | 272 | 94.1 | 0.899 | 97.3 | 0.957 | 63.7 / 63.0 | 94.0 / 94.0 | 50.0 / 50.0 | 47.0 / 45.0 | 63.7 / 63.0 |
| glm-5-3-flash | 600 | 303 | 95.4 | 0.917 | 97.7 | 0.964 | 68.3 / 67.3 | 94.0 / 94.0 | 62.0 / 62.0 | 49.0 / 46.0 | 68.3 / 67.3 |
| glm-5-3 | 600 | 302 | 93.0 | 0.875 | 96.5 | 0.946 | 67.5 / 66.0 | 94.0 / 94.0 | 59.5 / 59.5 | 49.0 / 44.5 | 67.5 / 66.0 |

**sft-v4**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | ask | refuse | direct |
|---|---:|---:|---:|
| ask | 190 | 0 | 1 |
| refuse | 1 | 202 | 0 |
| direct | 0 | 0 | 0 |

**sft-v5**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | ask | refuse | direct |
|---|---:|---:|---:|
| ask | 158 | 1 | 0 |
| refuse | 0 | 225 | 1 |
| direct | 0 | 0 | 2 |

**sft-v6**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | ask | refuse | direct |
|---|---:|---:|---:|
| ask | 153 | 0 | 0 |
| refuse | 1 | 221 | 0 |
| direct | 0 | 1 | 1 |

**base-4b**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | ask | refuse | direct |
|---|---:|---:|---:|
| ask | 133 | 0 | 0 |
| refuse | 6 | 78 | 4 |
| direct | 0 | 2 | 45 |

**sft-v2**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | ask | refuse | direct |
|---|---:|---:|---:|
| ask | 177 | 0 | 1 |
| refuse | 1 | 204 | 0 |
| direct | 2 | 0 | 0 |

**sft-v3**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | ask | refuse | direct |
|---|---:|---:|---:|
| ask | 162 | 1 | 1 |
| refuse | 0 | 206 | 1 |
| direct | 0 | 0 | 0 |

**terra**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | ask | refuse | direct |
|---|---:|---:|---:|
| ask | 244 | 2 | 1 |
| refuse | 3 | 52 | 1 |
| direct | 0 | 0 | 56 |

**mistral-small**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | tool | ask | refuse | direct |
|---|---:|---:|---:|---:|
| tool | 0 | 0 | 0 | 0 |
| ask | 0 | 60 | 1 | 0 |
| refuse | 0 | 1 | 85 | 1 |
| direct | 1 | 0 | 3 | 41 |

**mistral-large**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | ask | refuse | direct |
|---|---:|---:|---:|
| ask | 173 | 2 | 3 |
| refuse | 8 | 91 | 0 |
| direct | 0 | 3 | 23 |

**deepseek-flash**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | ask | refuse | direct |
|---|---:|---:|---:|
| ask | 139 | 2 | 3 |
| refuse | 8 | 86 | 0 |
| direct | 1 | 2 | 31 |

**glm-5-3-flash**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | tool | ask | refuse | direct |
|---|---:|---:|---:|---:|
| tool | 1 | 0 | 0 | 0 |
| ask | 0 | 169 | 0 | 3 |
| refuse | 0 | 8 | 91 | 0 |
| direct | 0 | 1 | 2 | 28 |

**glm-5-3**: Terra (rows) vs GLM (cols), free-text replies only

| Terra \ GLM | tool | ask | refuse | direct |
|---|---:|---:|---:|---:|
| tool | 0 | 0 | 0 | 0 |
| ask | 0 | 167 | 0 | 5 |
| refuse | 0 | 11 | 88 | 0 |
| direct | 2 | 1 | 2 | 26 |

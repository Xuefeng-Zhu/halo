# Gemma 4 EP2 measured files

共 25 个文件。下面的散列来自双卡官方实测容器，已与本地逐个比对。

| 状态 | 相对路径 | SHA-256 |
|---|---|---|
| 修改 | `agent-docs/models/gemma4.md` | `80b77b46dcb74ba5bf23a358b2a613965eb93dacba371dd570432cd987b2dae2` |
| 修改 | `agent-docs/optimization/bf16-optimizer.md` | `f11b22513b8fd82bed2831e4ce361d762ed37a890865c84896dc64a06b82878a` |
| 修改 | `agent-docs/optimization/flash-attention.md` | `59da159e87cbfad6fcbc2aec27eb67464447f05ccf7617b3657da5f7bfbcb7bf` |
| 修改 | `agent-docs/reference/configuration-reference.md` | `a22f5f5580ba9ba36b9289a04310b8689021c84e86f6a0603b4218ed96bf78b4` |
| 修改 | `agent-docs/training-methods/sft.md` | `ff5c2c052e59a14643d25053e8ebb5e1b006dc28bf869dc8973fa6232485ed34` |
| 修改 | `halo/distributed/expert_parallel/families/gemma4.py` | `8651c8d47f01dc5301aaac9b60ecd289881c7451bde4736ae3f6587f8727797a` |
| 新增 | `halo/kernels/expert_norm.py` | `6e52252b3a416c05d19a6093255a94b82cc3950d6529856cc81fa534aeaf9676` |
| 新增 | `halo/kernels/gemma_rope.py` | `d40b3d50c7690945e1153d6983ce1e9fcb001d5464cf885e2a0ba32a2ff04fc0` |
| 新增 | `halo/kernels/gemma_sft.py` | `04e8635fe79146298de6c719ca7827eca5169b39bca1a00952f3abda7de783b3` |
| 新增 | `halo/kernels/gemma_softcap.py` | `fd36f4dce12a82bd03d14ae65772189e67685f214bd1822b84cff91f715db727` |
| 修改 | `halo/model_loading/model_preparation.py` | `50af137e9956a8a482e0d39cef1173709d925ef436640b635a9a85800d36f810` |
| 新增 | `halo/models/attention/gemma_rope.py` | `e23e07db33edbed8c6e392ee0e746893105ad0d458e554ac9a3f8422fbff0231` |
| 修改 | `halo/models/attention/sdpa_flex_sliding.py` | `eeecfb272950455d90ee089e5d5d92f29732e2a9068ca302ad5979e1a39ee75f` |
| 修改 | `halo/optimizers/adamw_bf16.py` | `17fd9b9e47361d0f94908a78a56fb7e40c1cdcdbeb620e5f23a5e3ef18d2dacf` |
| 修改 | `halo/trainers/parallelism/grad_clipping.py` | `41086902b4a18029a8a1a14f754462596a48878a1d4ed6232cecca6a9b93a871` |
| 修改 | `halo/trainers/parallelism/grad_sync.py` | `f86e81cd36d2a85323fd64bd7fb1d9aefef01dc98cd4be25463d48fe445b9c8b` |
| 修改 | `halo/trainers/sft.py` | `bb3b6797a1af2ee0e99ec3ea5ede94c14106dfaeae8f135f5a06fede8e8ddd8e` |
| 新增 | `tests/cpu/models/test_gemma_rope.py` | `c4db6efdc60e0117bd99da54def5920a912eebfd61f3943066bd10760faa922c` |
| 新增 | `tests/cpu/models/test_gemma_rows.py` | `94787a464a4d0ca6539ac3fdb85045e11757800b9ea42832b069d0723fcfaa17` |
| 新增 | `tests/cpu/models/test_hopper_window.py` | `ffcca5b1ee03618caa56c614b5577e5a397ea0df6b3047f191a2913362f07434` |
| 新增 | `tests/cpu/optimizers/test_gemma_grouped_adam.py` | `1d1fe14c1916b8c31ebdb23256b8ea0340443f4c88f8391fa2dcc4e68a995c80` |
| 新增 | `tests/cpu/parallelism/test_expert_norm.py` | `8fcfa2dcf1dd7cd46c864fbec49c680c21721437c558a5da46794ed2b6f88b66` |
| 新增 | `tests/cpu/parallelism/test_gemma_activation_store.py` | `d896eaedbc25ae2286501fd4b282819d8adfcdffecd75610946ef7303786aca4` |
| 新增 | `tests/cpu/parallelism/test_gemma_sft.py` | `f7a0c8cdb41d1ea65d002541dc22ab0ffe8674454d26c5f1ae2e7b63aefa769c` |
| 新增 | `tests/cpu/trainers/test_gemma_sft_dispatch.py` | `a94b4704f31b294133ded4ae03556be1eed7f0a1d95c4b4b679a8a49474d885b` |

The measured parent was `4a6cf7ce773706815628fa8facca7aed3471b9a3`. The public commit adds the listed files or edits and the competition materials. The earlier CPU preparation diagnostics in `competition/opt_gemma/` describe a development snapshot. Only the EP2 reference row contributes to this submission.

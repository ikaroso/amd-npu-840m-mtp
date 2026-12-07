# ONWX-OPEN-SOURCE

面向 Windows 和 AMD Ryzen AI XDNA2 的本地推理项目。当前实现 Qwen3.5 9B 的文本 CLI 和 OpenAI 兼容文本 API。NPU 宿主引擎使用公开的 FastFlowLM 源码，项目通过 XRT 直接调用从源码编译的引擎库。

## 本机进展

- Ryzen AI 5 430、Windows 11、XRT 2.19 上已编译原生推理执行器，并用 Qwen3.5 9B 在 NPU 上完成文本生成。
- 公共 IRON BF16 矩阵乘已在硬件上通过数值校验。9 次复测中，预留设备缓冲区后的中位数为 4.614 ms，每次重新创建缓冲区的中位数为 227.968 ms。该结果衡量单个 `64×64×64` 算子的调度与缓冲区开销。
- 3072 输入、800 输出的同输入测试已完成。当前版本的预填充耗时 6.360 秒，生成速度 11.12 tok/s，总耗时 78.19 秒。原版 ONWX 1.3.2 开启 MTP 时分别为 7.645 秒、17.64 tok/s、52.94 秒。两者使用不同的权重量化格式。见 [同输入测试记录](results/krackan-qwen35-raw.json)。
- 六个 9B 文本内核均已从公开源码在 Windows 上编译。旧包的六内核测试在 2026-11-30 11:08:13（北京时间）出现 NPU 命令超时，Windows 随后报 `0x119` 并重启。旧包的 DeltaNet 编译产物将 32 个计算核的运行参数缓冲区放在 `43008`，宿主写入地址为 `48128`。新包已固定写入地址并逐核校验同步锁。单换 DeltaNet 和六内核联测均正常结束，系统未重启。见[单次复测记录](results/krackan-qwen35-deltanet-smoke.json)。系统故障组件待结合转储确认。
- 使用本机 Q4_0 GGUF 二次量化后生成了 `.build/weights/Qwen3.5-9B-rebuilt-Q4NX`。原生 CPU 检查通过，475 个张量的名称、类型和形状与对照一致，数据偏移覆盖整个载荷。六源码内核和重建权重一起通过了 3072 输入、800 输出的本机长测。预填充 6.247 秒，生成 11.35 tok/s，请求用时 76.66 秒。重建权重的短测输出和缓存对照存在差异，尚无质量基准。
- 使用源码构建的四位输出头时，相同负载提高到 12.42 tok/s，请求用时 70.53 秒。它会在加载时重新量化输出头，长测的第 156 个输出 token 开始与八位输出头出现差异。
- 续聊回归测试复用了 513 个 token，生成结果与冷路径一致，预填充从 1.978 秒降到 0.974 秒。
- 原版 ONWX 1.3.2 开启 MTP 的长测用时为 52.94 秒，生成速度为 17.64 tok/s，吞吐提升 20% 的验收线为 21.17 tok/s。全新的开源 `-FastMtp4` 原生 9B MTP 包（单硬件上下文切换、4 候选校验 + 4 通道 NPU `S_out` 回写零 CPU fold + 共享 1x KV 重放 + 融合 Q4_K 输出头与 32K 草稿词表）已全部从源码重建并通过完整硬件验收：3072 输入、800 输出达到 **23.32 tok/s**（较原版 ONWX 1.3.2 提升 **+32.2%**，超过 +20% 目标线）、总耗时 **43.81 秒**（快 9.13 秒），短测 **24/24**、长测 **800/800** 与贪心解码逐 token 完全一致，全程无设备超时或系统重启。多模态和其他模型的运行支持仍待补齐。见[同输入测试记录](results/krackan-qwen35-raw.json)及 [MTP 对照记录](results/krackan-qwen35-mtp.json)。

## Windows 构建

需要 Windows 11、VS 2026 C++ 工具、CMake、XRT SDK 和 Python 3.13 或更新版本。以下命令假定在项目根目录执行。`.build` 存放依赖源码和生成产物。

```powershell
git clone --filter=blob:none --no-checkout https://github.com/ROCm/FastFlowLM.git .build/fastflowlm
git -C .build/fastflowlm checkout --detach 2a29fac1fafa02a3dc2ff659d0933663c9b60946

./scripts/build_engine.ps1 -Xrt C:/Xilinx/XRT -LegacyRunlist
cmake -S native -B .build/onwx-npu -G 'Visual Studio 18 2026' -A x64 `
  "-DFLM_DEV_KIT=$PWD/.build/fastflowlm/flm-dev-kit/FLM_DLL" '-DXRT_ROOT=C:/Xilinx/XRT'
cmake --build .build/onwx-npu --config Release --parallel 4
python -m pip install -r requirements.txt
```

`-LegacyRunlist` 适用于本机的 XRT 2.19 运行时与 XRT 2.21 SDK 组合。它在构建目录生成兼容头文件。较新运行时可使用常规构建。

## 启动文本推理

准备匹配的 Qwen3.5 9B Q4NX 模型目录和 `PROGRAM_ROOT/xclbins/Qwen3.5-9B-NPU2` 程序目录。CLI 和服务都显式接收这两个路径。测试时使用本机已缓存的 FastFlowLM 权重和 v1.0.14 便携包作为对照。

```powershell
python scripts/native_chat.py --model-dir $modelDir --program-root $programRoot `
  --prompt 'What is two plus two? Reply with the number only.' --steps 8

python scripts/serve.py --model-dir $modelDir --program-root $programRoot
```

服务默认监听 `127.0.0.1:8101`，支持 `/v1/models` 和 `/v1/chat/completions` 的文本请求。可使用 `temperature: 0` 和 `stream: true`。同一个服务进程复用已加载的权重和硬件上下文。新请求包含上一请求已处理的完整 token 前缀时，复用该前缀的推理状态。`usage.prompt_tokens_details.cached_tokens` 报告复用的 token 数。

## 从源码构建 NPU 程序

激活 Windows IRON 环境后，可用 `scripts/build_programs.ps1` 编译并打包六个 Qwen3.5 9B 文本内核，也可单独构建某个算子。编译、布局校验和打包均可在 CPU 上完成。

本机从空目录重建时使用 Python 3.13.18、`mlir-aie 1.4.6.dev15+ge5a3fa1` 和 `llvm-aie 22.0.0.2026102001+4f5df13d`。IRON 环境需提供 `aiecc`、`MLIR_AIE_INSTALL_DIR`、`PEANO_INSTALL_DIR` 和包含 `xclbinutil.exe` 的 `XRT_ROOT`。

```powershell
./scripts/build_programs.ps1 -Output .build/source-programs-rebuilt
./scripts/build_text_kernel.ps1 -Kernel deltanet
```

`scripts/check_npu.py --operator gemm --repeats 9` 会在 NPU 上执行独立的公开 IRON 矩阵乘样例。全模型的内核清单可在 Windows 上离线解析。`--build --stage` 使用上游 Linux 工具链，生成运行器所需的目录布局。Linux 构建流程尚未在本机验证。

```text
python scripts/source_kernels.py .build/fastflowlm
python scripts/source_kernels.py .build/fastflowlm --build --stage .build/source-programs
```

9B 解码层与四位输出头的同上下文切换包也可以离线构建。生成器会核对解码 RTP 地址和应用清单，再写出两枚 XCLBIN 及配套控制数据。切换包已通过本机硬件验收，800 个输出 token 与独立上下文的四位输出头完全一致。本次运行速度为 12.33 tok/s，独立上下文为 12.42 tok/s。稳定版程序包使用六个基础内核，切换包通过参数选用。

```powershell
./scripts/build_decode_switches.ps1 -Output .build/decode-switches-rebuilt
./scripts/build_programs.ps1 -ReuseBuild -DecodeSwitches .build/decode-switches-rebuilt `
  -Output .build/source-programs-switch
```

## 转换并校验权重

Windows 转换脚本使用公开的 FastFlowLM 转换器，输入为带 Q4_K 主投影和 Q8_0 DeltaNet alpha/beta 投影的 Qwen3.5 9B GGUF，以及对应的 Hugging Face 模型配置。脚本从 Q8_0 投影生成 CPU 预填充所需的 BF16 副本。

```powershell
python -m venv .build/converter-env
.build/converter-env/Scripts/python.exe -m pip install `
  -r .build/fastflowlm/flm-dev-kit/FLM_Q4NX_Converter/requirements.txt
./scripts/convert_weights.ps1 -Gguf $gguf -Config $config -TokenizerDir $tokenizerDir -Output $modelDir
.build/onwx-npu/Release/onwx-npu.exe --check-weights $modelDir
```

`--check-weights` 在 CPU 上验证 Q4NX 张量头和关键投影布局。转换产物、模型权重和 NPU 驱动使用各自的授权条款。见 [FastFlowLM Q4NX 转换器](https://github.com/ROCm/FastFlowLM/tree/2a29fac1fafa02a3dc2ff659d0933663c9b60946/flm-dev-kit/FLM_Q4NX_Converter)。

如果起始 GGUF 使用其他量化格式，可用支持 `--tensor-type` 的 `llama-quantize` 生成转换脚本所需的输入。已量化源的二次量化会改变数值。

```powershell
llama-quantize --allow-requantize --output-tensor-type q8_0 --token-embedding-type q8_0 `
  --tensor-type 'ssm_(alpha|beta)\.weight$=q8_0' --tensor-type '.*=q4_K' $sourceGguf $gguf Q4_K_S
```

## 复测和授权

`scripts/native_chat.py --raw --save-input-ids` 保存实际输入 token，`scripts/raw_reference.py` 在独立原版 ONWX 检出目录复用对应 token，并可开启 `--mtp`。`scripts/bench_chat.py` 可测本地 SSE API 的首 token 时间和生成速度。

`scripts/verify_native.py` 按顺序执行源码内核与对照权重短测、源码内核与重建权重短测、重建权重长测。每个阶段单独保存日志和结果，出错时停止。传入 `--prepare-only` 时仅进行 CPU 预检。传入匹配的 `--short-reference` 时，还会核对短测输入摘要和输出 token。

```powershell
python scripts/verify_native.py --program-root $programRoot --control-weights $controlDir `
  --rebuilt-weights $modelDir --input-ids $tokenIds --output results/local/acceptance
python scripts/verify_prefix.py --program-root $programRoot --model-dir $modelDir --input-ids $tokenIds
```

## Qwen3.5 9B MTP

`scripts/llama_mtp.py` 可用带 MTP 的 Qwen3.5 9B GGUF 启动独立的 CPU 或 Vulkan 服务，并对照开关 MTP 时的逐 token 输出。CPU 短测 48 个 token 一致，速度从 10.27 降至 6.77 tok/s。同输入 800-token 长测的速度从 9.37 降至 7.70 tok/s，并在第 38 个 token 与贪心对照分叉。Vulkan 测试的两个深度也出现输出分叉。使用 `--device` 可选择 llama-server 枚举到的设备。见 [llama.cpp 推测解码文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)。

```powershell
python scripts/llama_mtp.py --server $llamaServer --model $mtpGguf serve --port 8102 --draft 3
python scripts/llama_mtp.py --server $llamaServer --model $mtpGguf bench `
  --input-ids $tokenIds --draft 2 3 --output results/local/llama-mtp
```

原生分支将 FastFlowLM 的多候选校验算子、草稿算子和宿主适配到 9B 几何尺寸。原主权重沿用已验收的 Q4NX 文件。官方 BF16 checkpoint 可通过 llama.cpp 的转换器导出草稿层；`pack_mtp_weights.py` 写出 `model.mtp.q4nx`，与 `model.q4nx` 放在同一模型目录。

```powershell
$converterPython = '.build/converter-env/Scripts/python.exe'
& $converterPython $llamaConvert $hfModel --mtp --outtype bf16 --outfile $draftBf16
& $converterPython scripts/pack_mtp_weights.py --gguf $draftBf16 --ggml-base $ggmlBase `
  --output "$modelDir/model.mtp.q4nx"

./scripts/build_mtp_engine.ps1 -LegacyRunlist
cmake -S native -B .build/onwx-npu-mtp -G 'Visual Studio 18 2026' -A x64 `
  "-DFLM_DEV_KIT=$PWD/.build/mtp-host" '-DXRT_ROOT=C:/Xilinx/XRT' -DONWX_MTP=ON
cmake --build .build/onwx-npu-mtp --config Release --parallel 2
./scripts/build_mtp_programs.ps1
python scripts/verify_mtp_npu.py --prepare-only --program-root .build/source-programs-mtp `
  --model-dir $modelDir --input-ids $tokenIds --output results/local/mtp-npu
```

原生实验执行器默认使用普通解码。将 `ONWX_MTP_DRAFT` 设为 1 至 7 可显式开启草稿。验收脚本先检查设备包哈希和权重头，短测逐 token 比对通过后才进入长测。稳定执行器使用独立的构建目录和六内核包。

本机诊断显示，拒绝草稿时逐步回放可恢复这组短测的 24 个对照 token，但速度降到 1.69 tok/s。使用预填充路径出草稿时接受率达到 64.3%，而全接受批次仍出现批量校验与逐步解码的分叉。`build_mtp_engine.ps1 -DecodeProfile` 启用分段耗时记录。`ONWX_MTP_SERIAL_REPLAY=1` 对每个将提交的 token 逐步重算，在发现不一致时报告上下文位置和分数差距。

验收脚本的 `--verify-mode exact --draft 1 --prefill-draft` 在 NPU 提出草稿后，沿普通解码路径逐个校验。只有上一步预测与草稿一致时，才把草稿送进主模型状态。该模式用于验证输出和草稿接受率。`--shared-head` 让预填充、草稿与校验复用同一份设备端词表权重，以降低本机 NPU 内存占用。不给 `--shared-head` 时保留此前的独立输出头。

原版 ONWX 1.3.2 的实测模型在同一 NPU 上一次校验两行，草稿头投影 32,768 个词。固定输入的 800 个输出 token 在两种解码方式下完全一致。

`-PairedVerifier` 将两行注意力、两行 DeltaNet 和两行输出头编译到独立设备包，宿主每轮最多校验一个 MTP 草稿。两行 Q4 投影复用支持逐行累加的 MAC 路径。当前 DeltaNet 状态提交由宿主沿用现有的重算路径，草稿头仍使用全词表。

本机 3072/800 实测中，`--verify-mode exact` 的 MTP 输出与同一执行器的普通解码逐 token 一致。410 个草稿接受 389 个，解码为 3.04 tok/s，普通解码为 4.03 tok/s。两行批量模式在 128/24 短测达到 6.05 tok/s，但第 4 个 token 分叉，未进入长测。`ONWX_MTP_TRACE_LAYERS=1` 配合 `ONWX_MTP_SERIAL_REPLAY=1` 可逐层比较批量和串行输出。测量记录见 [MTP 结果](results/krackan-qwen35-mtp.json)。

```powershell
./scripts/build_mtp_engine.ps1 -LegacyRunlist -PairedVerifier
./scripts/build_mtp_programs.ps1 -PairedVerifier
cmake -S native -B .build/onwx-npu-mtp-paired -G 'Visual Studio 18 2026' -A x64 `
  "-DFLM_DEV_KIT=$PWD/.build/mtp-host-paired" '-DXRT_ROOT=C:/Xilinx/XRT' -DONWX_MTP=ON
cmake --build .build/onwx-npu-mtp-paired --config Release --parallel 2
python scripts/verify_mtp_npu.py --prepare-only --draft 1 --shared-head --prefill-draft `
  --runner .build/onwx-npu-mtp-paired/Release/onwx-npu.exe --program-root .build/source-programs-mtp-paired `
  --model-dir $modelDir --input-ids $tokenIds --output results/local/mtp-npu-paired
```

可用 `-MaskMtpAttentionTail` 单独构建注意力诊断变体。它在块浮点量化前清零因果范围外的 K/V。测试中前两处第一行的 32 层输出均与串行路径完全一致，第二行仍从第一个 DeltaNet 层开始出现差异。

```powershell
./scripts/build_text_kernel.ps1 -Kernel mtp-attention-two -MaskMtpAttentionTail `
  -Output .build/native-mtp-kernels/mtp-attention-two-masked
./scripts/build_mtp_programs.ps1 -ReuseBuild -PairedVerifier `
  -PairedAttentionBuild .build/native-mtp-kernels/mtp-attention-two-masked `
  -Output .build/source-programs-mtp-paired-masked
```

### FastMtp4 高吞吐单上下文 MTP 包（推荐）

`-FastMtp4` 将全部 4 个解码/校验/草稿阶段（`deltanet_layer_4`、`attention_layer_4`、`lm_head_q4k_4`、`MTP_layer_fast`）合入同一硬件上下文（通过源码生成的 `qwen3_5_mtp.switches` 在 `xrt::runlist` 内热切换），彻底消除跨上下文切换与 CPU 状态重放开销：

- **DeltaNet 4 通道 NPU `S_out` 回写**：设备端将 4 个候选位置更新后的 recurrent state 直接回写到 8 槽 ping-pong 设备环，验收后仅切换槽位指针与 3 行 conv carry，零 CPU 重放且与贪心路径逐 bit 一致。
- **Attention 共享 1x KV 重放 + 2-token 打包**：4 候选仅读一次 KV 缓存，完整 chunk 按两 token 打包进 `8×8×8` MMUL，尾部 chunk 逆序单调因果掩码。
- **融合 Q4_K 输出头与 32K 草稿词表**：校验尾部将 `lm_head_q4k_4` 直接融合进第 31 层 runlist；草稿侧将 `MTP_layer_fast` 与 32,768 截断词表投影（可通过 `ONWX_MTP_DRAFT_VOCAB` 调整）融合为单次 runlist；默认按 16 层分块提交（`ONWX_MTP_CHUNK_LAYERS=16`）避免 Windows WDDM `0xc01e0200` 驻留上限。

在 Ryzen AI 5 430（XDNA2 Krackan / XRT 2.19）上的源码重建验收结果（见 [MTP 结果](results/krackan-qwen35-mtp.json)）：

- 128/24 短测：`19.11 tok/s`（贪心 `8.75 tok/s`），**24/24** 逐 token 一致。
- 3072/800 长测：**`23.32 tok/s`**（总耗时 **`43.81 s`**，接受率 `75.92%`），**800/800** 逐 token 一致；较原版 ONWX 1.3.2 MTP（`17.64 tok/s`、`52.94 s`）解码吞吐提升 **+32.2%**、端到端快 **9.13 秒**。

```powershell
# 1. 从源码编译 9 个 NPU 程序包（含 qwen3_5_mtp.switches）
./scripts/build_mtp_programs.ps1 -FastMtp4

# 2. 从固定版本 FastFlowLM 源码干净构建宿主引擎与执行器
./scripts/build_mtp_engine.ps1 -LegacyRunlist -FastMtp4 -Jobs 4
cmake -S native -B .build/onwx-npu-mtp-fast4 -G 'Visual Studio 18 2026' -A x64 `
  "-DFLM_DEV_KIT=$PWD/.build/mtp-host-fast4" '-DXRT_ROOT=C:/Xilinx/XRT' -DONWX_MTP=ON
cmake --build .build/onwx-npu-mtp-fast4 --config Release -- /m:1 /nr:false

# 3. 运行完整四阶段官方验收（128/24 与 3072/800 贪心 vs MTP 逐 token 核对）
python scripts/verify_mtp_npu.py --draft 3 --shared-head `
  --runner .build/onwx-npu-mtp-fast4/Release/onwx-npu.exe `
  --program-root .build/source-programs-mtp-fast `
  --model-dir $modelDir --input-ids $tokenIds --output results/local/mtp-npu-fast4
```

项目新增源码使用 Apache-2.0。FastFlowLM 开发包按其 MIT 许可证和各文件的授权条款使用。AMD IRON/MLIR-AIE 保留其原有授权。

Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM).

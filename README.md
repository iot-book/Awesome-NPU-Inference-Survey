# LLM Inference with On-Device NPUs: Hardware, Frameworks, and Optimization Techniques

Guanyu Cai, Zhe Dong, Ruiming Tian, Lang Yang, Jinliang Yuan, Lingkun Li, Jiliang Wang

**[Preprints.org · v1](https://www.preprints.org/manuscript/202612.2935/v1)** · **[Download PDF (Preprints.org v1)](paper/preprints202612.2935.v1.pdf?raw=1)** · **[BibTeX](paper/citation.bib)** · **[Technique Taxonomy](#technique-taxonomy)**

## Abstract

On-device large language models (LLMs) support private and offline interaction on phones, personal computers, and embedded devices. The widespread availability of neural processing units (NPUs) creates opportunities for efficient local inference, but realizing these benefits requires adapting both models and their execution to NPU hardware and software constraints. Existing surveys of efficient and edge LLM inference offer limited NPU-specific analysis. We present, to our knowledge, the first systematic survey dedicated to LLM inference with on-device NPUs, connecting hardware platforms, inference frameworks and their NPU backends, and recent advanced optimization research. We organize optimization methods into two complementary directions. Model adaptation aims to reduce computation and storage demands while controlling effects on output quality, covering quantization and numerical representations, structural adaptation, and selective computation. Computation adaptation improves execution efficiency through execution planning, runtime optimization, and backend kernel implementation. Finally, this survey highlights the open challenges and future research directions.

**Keywords:** large language models; on-device inference; neural processing units; model adaptation; computation adaptation

## Cite this survey

```bibtex
@article{202612.2935,
	doi = {10.20944/preprints202612.2935.v1},
	url = {https://doi.org/10.20944/preprints202612.2935.v1},
	year = 2026,
	month = {December},
	publisher = {Preprints},
	author = {Guanyu Cai and Zhe Dong and Ruiming Tian and Lang Yang and Jinliang Yuan and Lingkun Li and Jiliang Wang},
	title = {LLM Inference with On-Device NPUs: Hardware, Frameworks, and Optimization Techniques},
	journal = {Preprints}
}
```

**Table 1. Scope and analysis perspectives of representative LLM inference surveys**

| Survey | Primary focus | NPU hardware platforms | NPU LLM frameworks | NPU-specific optimization techniques |
| --- | --- | :---: | :---: | :---: |
| Cai et al. [[3](https://doi.org/10.26599/TST.2025.9010166)] | Speculative decoding and model offloading | ✗ | ✗ | ✗ |
| Zheng et al. [[30](https://doi.org/10.1145/3719664)] | Edge LLM design, execution, and applications | ○ | ✗ | ✗ |
| Chen et al. [[32](https://doi.org/10.1007/s10462-026-11538-1)] | Model compression and system optimization | ○ | ○ | ○ |
| Zhou et al. [[28](https://arxiv.org/abs/2404.14294)] | Data, model, and system optimization | ✗ | ✗ | ✗ |
| Xu et al. [[31](https://arxiv.org/abs/2409.00088v2)] | On-device models, deployment, and applications | ○ | ○ | ✗ |
| Qu et al. [[29](https://arxiv.org/abs/2407.18921v2)] | Mobile edge caching, training, and inference | ○ | ✗ | ✗ |
| **This survey** | **NPU-based on-device LLM inference** | ✓ | ✓ | ✓ |

✓: systematic NPU-focused analysis; ○: brief overview or selected examples; ✗: no dedicated coverage.

## On-Device LLM Inference Frameworks

**Table 2. Vendor SDKs and deployment interfaces for representative mobile and AI-PC NPUs**

| Vendor | NPU | SDK / Interface |
| --- | --- | --- |
| Qualcomm | Hexagon | QNN SDK; SNPE SDK; Hexagon SDK; GENIE [[49](https://docs.qualcomm.com/bundle/publicresource/topics/80-70020-15B/qairt.html), [50](https://www.qualcomm.com/developer/software/hexagon-npu-sdk), [51](https://www.qualcomm.com/developer/software/gen-ai-inference-extensions)] |
| Apple | ANE | Core ML, Core AI [[52](https://apple.github.io/coremltools/docs-guides/source/model-prediction.html), [53](https://developers.google.com/edge/litert/next/npu)] |
| Intel | Intel NPU | OpenVINO [[54](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes.html)] |
| AMD | XDNA | Ryzen AI Software; Vitis AI [[55](https://ryzenai.docs.amd.com/en/1.7/llm/overview.html), [56](https://onnxruntime.ai/docs/execution-providers/Vitis-AI-ExecutionProvider.html)] |
| MediaTek | MediaTek NPU | NeuroPilot SDK; NeuroPilot Express SDK [[57](https://neuropilot.mediatek.com/), [58](https://docs.pytorch.org/executorch/stable/backends-mediatek.html)] |
| Google | Pixel TPU | Google Tensor SDK [[9](https://developers.google.com/edge/litert/next/tensor-sdk)] |
| Samsung | Exynos NPU | Exynos AI LiteCore SDK [[59](https://docs.pytorch.org/executorch/stable/backends/samsung/samsung-overview.html)] |
| Huawei | Kirin NPU | HiAI [[60](https://developer.huawei.com/consumer/en/hiai/), [61](https://www.huawei.com/en/news/2018/11/huawei-hiai-2-ultimate-ai-app-experience)] |

**Table 3. NPU backend interfaces used by representative inference frameworks**

Entries are based on official documentation checked in October and December 2026.

| Framework | Qualcomm Hexagon | Apple ANE | Intel NPU | AMD XDNA | MediaTek NPU | Google Pixel TPU | Samsung Exynos | Huawei Kirin |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| llama.cpp [[69](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/README.md), [71](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENVINO.md)] | Hexagon SDK∗ | — | OpenVINO | — | — | — | — | — |
| MNN [[63](https://mnn-docs.readthedocs.io/en/latest/transformers/llm.html), [72](https://github.com/alibaba/MNN)] | QNN, Hexagon SDK | Core ML | — | — | NeuroPilot | — | — | HiAI |
| MLLM [[64](https://github.com/UbiquitousLearning/mllm)] | QNN | — | — | — | — | — | — | — |
| ExecuTorch [[58](https://docs.pytorch.org/executorch/stable/backends-mediatek.html), [59](https://docs.pytorch.org/executorch/stable/backends/samsung/samsung-overview.html), [73](https://docs.pytorch.org/executorch/stable/backends-qualcomm.html), [74](https://docs.pytorch.org/executorch/stable/backends/coreml/coreml-overview.html), [75](https://docs.pytorch.org/executorch/stable/build-run-openvino.html)] | QNN | Core ML | OpenVINO | — | NeuroPilot Express | — | AI LiteCore | — |
| LiteRT [[53](https://developers.google.com/edge/litert/next/npu)] | QNN | Core AI | OpenVINO | — | NeuroPilot | Google Tensor SDK† | AI LiteCore | — |
| ONNX Runtime [[56](https://onnxruntime.ai/docs/execution-providers/Vitis-AI-ExecutionProvider.html), [66](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html), [76](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html), [77](https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html)] | QNN | Core ML | OpenVINO | Vitis AI | — | — | — | — |

—: no documented NPU path; ∗: experimental custom kernels; †: beta, offline compilation. LiteRT entries use the 2.x `CompiledModel` API; generic NNAPI routes and legacy delegates are excluded. Chip, operator, precision, and LLM coverage vary by backend.

## Technique Taxonomy

**Table 4. Two adaptation directions for NPU-based LLM inference**

A paper may contribute to both.

| Category | Mechanism | Representative approaches |
| --- | --- | --- |
| Model adaptation | Change model or state representation, content, or structure. | Quantization and numerical representations; structural adaptation and selective computation. |
| Computation adaptation | Organize execution and resource use on the target hardware. | Execution planning, runtime optimization, and backend kernels, including processor placement and coordination. |

![An autoregressive execution path runs from LLM representations to graph or kernel preparation, generation runtime, CPU, GPU, and NPU execution, and system memory. Results return to the runtime, and bidirectional arrows connect processors to memory. The NPU contains matrix and vector computation and local memory. Two side annotations locate model adaptation at the representations and computation adaptation across preparation, runtime, processor collaboration, kernels, and memory. Processor collaboration is enclosed in an orange dashed region within computation adaptation.](figures/on-device-execution-stack.png)

**Figure 6.** Autoregressive LLM execution with on-device NPUs and the locations addressed by model adaptation (blue) and computation adaptation (orange). Computation adaptation includes graph preparation, runtime management, backend kernels, memory access, and processor collaboration. Solid arrows show preparation, dispatch, and result return; bidirectional arrows show memory access. The NPU resources are shown conceptually; their organization varies across architectures.

- **[Model Adaptation](#model-adaptation)**
  - [Quantization and Numerical Representations](#quantization-and-numerical-representations)
  - [Selective Computation](#selective-computation)
  - [Structural Adaptation](#structural-adaptation)
- **[Efficient Execution of Inference Tasks](#efficient-execution-of-inference-tasks)**
  - [NPU Execution Planning](#npu-execution-planning)
  - [NPU Runtime Optimization](#npu-runtime-optimization)
  - [Backend Kernel Implementation](#backend-kernel-implementation)

### Model Adaptation

![The model data path connects input representations, Q/K/V projections, attention, a feed-forward layer implemented as a dense FFN or MoE, and the output projection. Query vectors enter attention directly; keys and values are written to and read from the KV state. Text explains visual-token reduction, numerical transforms and quantization, attention-position selection, and selection of neurons or token–expert assignments. The KV panel separately identifies quantization, history pruning, and dimension reduction. Side panels contain muted-color method tags for numerical, selective, and structural adaptation.](figures/model-adaptation-map.png)

**Figure 8.** Model adaptation along the inference data path. Lettered action labels match the three side panels: A (blue, [Section 4.1](#quantization-and-numerical-representations)) changes numerical representations, B (orange, [Section 4.2](#selective-computation)) selects work or history, and C (gray, [Section 4.3](#structural-adaptation)) changes structure. Colored method tags give representative examples. A module can contain several distinct adaptations. The feed-forward layer uses either a dense FFN or routed FFN experts (MoE). Normalization, residual connections, positional encoding, and sampling are omitted.

#### Quantization and Numerical Representations

**Table 5. Low-precision arithmetic across representative NPUs**

✓: listed support; ✗: not listed for the specified generation or compute interface.

| Vendor / NPU | INT2 | INT4 | INT8 | INT16 | FP16 | BF16 | FP8 | BFP16 | HiF8 | MXFP4/8 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mobile and AI-PC NPUs** |  |  |  |  |  |  |  |  |  |  |
| Qualcomm Hexagon<br> Snapdragon 8 Gen 3 [[88](https://docs.qualcomm.com/bundle/publicresource/87-71408-1_REV_G_Snapdragon_8_gen_3_Mobile_Platform_Product_Brief.pdf)] | ✗ | ✓ | ✓ | ✓ | ✓∗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Qualcomm Hexagon<br> Snapdragon 8 Elite Gen 5 [[89](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/images/company/news-media/media-center/press-kits/snapdragon-summit-2025-press-kit/day-2-/documents/Snapdragon8EliteGen5_ProductBrief.pdf)] | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ |
| Qualcomm Hexagon<br> Windows V81+ (QNN HTP) [[90](https://docs.qualcomm.com/doc/80-63442-10/topic/htp_backend.html#qnn-htp-supported-operations)] | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ |
| Apple ANE<br> A17 Pro / M4 [[91](https://apple.github.io/coremltools/docs-guides/source/typed-execution.html), [92](https://apple.github.io/coremltools/docs-guides/source/opt-overview.html)] | ✗ | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| MediaTek APU<br> Dimensity 9000 [[93](https://hc34.hotchips.org/assets/program/conference/day2/Mobile%20and%20Edge/HC2022.Mediatek.EricbillWang.v08.pptx.pdf)] | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| Samsung Exynos 2200 NPU [[94](https://semiconductor.samsung.com/processor/mobile-processor/exynos-2200/)] | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Google Pixel TPU<br> Tensor G5 / G6 (Tensor SDK) [[95](https://developers.google.com/edge/tensor-sdk/compilation-flags), [96](https://developers.google.com/edge/tensor-sdk/slm-compilation)] | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| Huawei Kirin NPU<br> X90 (Ascend C Matmul) [[97](https://asc.gitcode.com/api/SIMD-API/adv_api/cube_compute/Matmul_Kernel/Matmul_usage.html)] | ✗ | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Huawei Kirin NPU<br> 9030 (Ascend C Matmul) [[97](https://asc.gitcode.com/api/SIMD-API/adv_api/cube_compute/Matmul_Kernel/Matmul_usage.html)] | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Intel NPU 3 / NPU 4<br> Core Ultra [[98](https://cdrdv2-public.intel.com/824436/2024_Intel_Tech%20Tour%20TW_Lunar%20Lake%20AI%20Hardware%20Accelerators.pdf), [99](https://edc.intel.com/content/www/us/en/design/products/platforms/details/arrow-lake-s/core-ultra-200s-series-processors-datasheet-volume-1-of-2/intel-neural-processing-unit-intel-npu/)] | ✗ | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| AMD XDNA<br> AIE-ML compute tiles [[11](https://www.amd.com/content/dam/amd/en/documents/products/processors/ryzen/ai/iron-for-ryzen-ai-tutorial-micro-2024.pdf)] | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ |
| AMD XDNA 2<br> Ryzen AI 300 [[100](https://ryzenai.docs.amd.com/en/1.7/model_quantization.html), [101](https://ryzenai.docs.amd.com/en/1.7/oga_op_prepare.html)] | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ |
| **Server NPUs** |  |  |  |  |  |  |  |  |  |  |
| Huawei Ascend<br> Atlas A2 / A3 [[102](https://www.hiascend.com/doc_center/source/zh/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0614.html)] | ✗ | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| Huawei Ascend<br> Atlas 350 (CANN 9.1 beta1) [[103](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta1/API/ascendcopapi/atlasascendc_api_07_0614.html)] | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |

∗ FP16 support varies by Snapdragon 8 Gen 3 SKU.

- **2026** · [A Case Study of Selected PTQ Baselines for Reasoning LLMs on Ascend NPU](https://arxiv.org/abs/2602.17693)
- **2026** · [HiFA4: Training-Free 4-bit FlashAttention on Ascend HIF4 NPUs for LLM Inference](https://arxiv.org/abs/2607.04302)
- **2026** · [P3-LLM: An Integrated NPU-PIM Accelerator for Edge LLM Inference Using Hybrid Numerical Formats](https://arxiv.org/abs/2511.06838v4)
- **2026** · [Quant.npu: Enabling Efficient Mobile NPU Inference for On-Device LLMs via Fully Static Quantization](https://arxiv.org/abs/2605.20295v1)
- **2026** · [Unleashing Low-Bit Inference on Ascend NPUs: A Comprehensive Evaluation of HiFloat Formats](https://arxiv.org/abs/2602.12635)
- **2026** · [When Good Enough Is Optimal: Multiplication-Only Matrix Inversion Approximation for Quantized Gated DeltaNet](https://arxiv.org/abs/2606.06034v1)
- **2025** · [Fast On-device LLM Inference with NPUs](https://arxiv.org/abs/2407.05858v2)
- **2025** · [FlatQuant: Flatness Matters for LLM Quantization](https://proceedings.mlr.press/v267/sun25l.html)
- **2025** · [QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving](https://arxiv.org/abs/2405.04532v3)
- **2025** · [SpinQuant: LLM quantization with learned rotations](https://arxiv.org/abs/2405.16406v4)
- **2024** · [AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html)
- **2024** · [MobileQuant: Mobile-friendly Quantization for On-device Language Models](https://aclanthology.org/2024.findings-emnlp.570/)
- **2024** · [OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models](https://arxiv.org/abs/2308.13137v3)
- **2024** · [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b5b939436789f76f08b9d0da5e81af7c-Abstract-Conference.html)
- **2023** · [OPTQ: Accurate Quantization for Generative Pre-trained Transformers](https://openreview.net/forum?id=tcbBPnfwxS)
- **2023** · [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://proceedings.mlr.press/v202/xiao23c.html)

<details>
<summary>Table 6. Numerical mechanisms in representative NPU-optimized methods</summary>

✓: used; ✗: not part of the compared mechanism. The last column specifies the mixed-precision allocation. ∗ HiFA4 enables Q/K scaling conditionally after offline calibration.

| Method | Scaling | Rotation | Learned params | Outlier branch | Prompt calib. | Mixed-precision allocation |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| MobileQuant [[12](https://aclanthology.org/2024.findings-emnlp.570/)] | ✓ | ✗ | ✓ | ✗ | ✗ | W8A8 linear layers; INT16 nonlinear activations |
| Quant.npu [[13](https://arxiv.org/abs/2605.20295v1)] | ✗ | ✓ | ✓ | ✗ | ✗ | Sensitivity-based INT8/INT16 assignment to down-proj inputs |
| `llm.npu` [[20](https://arxiv.org/abs/2407.05858v2)] | ✗ | ✗ | ✗ | ✓ | ✗ | INT8 main branch; floating-point CPU outlier correction |
| P³-LLM [[14](https://arxiv.org/abs/2511.06838v4)] | ✓ | ✗ | ✗ | ✗ | ✓ | 4-bit BitMoD weights; INT4 KV; FP8 linear inputs and attention probabilities |
| HiFA4 [[80](https://arxiv.org/abs/2607.04302)] | ✓∗ | ✗ | ✗ | ✗ | ✗ | HIF4 QK/PV GEMMs; FP16 softmax, normalization, and Q-mean correction |

</details>

#### Selective Computation

- **2026** · [BigMoMo: Efficient Inference of Large-Scale MoE with Speculative Decoding on Mobile Devices](https://arxiv.org/abs/2609.14643v2)
- **2026** · [Efficient Mixture-of-Experts LLM Inference with Apple Silicon NPUs](https://arxiv.org/abs/2604.18788v1)
- **2026** · [OmniInfer: System-Wide Acceleration Techniques for Optimizing LLM Serving Throughput and Latency](https://arxiv.org/abs/2511.22481)
- **2026** · [ShadowNPU: System and Algorithm Co-design for NPU-Centric On-Device LLM Inference](https://arxiv.org/abs/2508.16703v4)
- **2025** · [Efficient LLM Inference using Dynamic Input Pruning and Cache-Aware Masking](https://proceedings.mlsys.org/paper_files/paper/2025/hash/afd6374c7f2839cba22f537f15f4f760-Abstract-Conference.html)
- **2025** · [KVSwap: Disk-aware KV Cache Offloading for Long-Context On-device Inference](https://arxiv.org/abs/2511.11907v2)
- **2024** · [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453v4)
- **2024** · [LLM in a flash: Efficient Large Language Model Inference with Limited Memory](https://aclanthology.org/2024.acl-long.678/)
- **2024** · [PowerInfer-2: Fast Large Language Model Inference on a Smartphone](https://arxiv.org/abs/2406.06282v3)
- **2023** · [Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time](https://proceedings.mlr.press/v202/liu23am.html)
- **2023** · [H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract-Conference.html)

#### Structural Adaptation

- **2026** · [YouZhi: Towards High-Concurrency Financial LLMs via Adaptive GQA-to-MLA Transition](https://arxiv.org/abs/2606.05868)
- **2025** · [BlueLM-V-3B: Algorithm and System Co-Design for Multimodal Large Language Models on Mobile Devices](https://openaccess.thecvf.com/content/CVPR2025/html/Lu_BlueLM-V-3B_Algorithm_and_System_Co-Design_for_Multimodal_Large_Language_Models_CVPR_2025_paper.html)

### Efficient Execution of Inference Tasks

![The adapted model and model tasks enter execution planning. Five planning responsibilities cover token batches, computation graphs, backend placement, memory use, and runtime configuration. The runtime prepares resources, transfers data, invokes backends, synchronizes dependencies, and detects completion. CPU, GPU, and NPU kernels implement backend computation; the NPU diagram connects DMA, an on-chip buffer, and compute units. References identify work discussed under each module. Execution state feeds back to planning.](figures/pr-framework.png)

**Figure 9.** Decision and execution framework for on-device heterogeneous inference. Execution planning assigns computation and resources, the runtime implements the plan and coordinates completion, and backend kernels map operators to processor instructions and on-chip dataflows. Execution state informs subsequent plans. Each module lists its related references.

#### NPU Execution Planning

- **2026** · [Building Fully On-Device GUI Agents with Mobile NPUs](https://arxiv.org/abs/2611.20772v1)
- **2026** · [Efficient On-Device Diffusion LLM Inference with Mobile NPU](https://arxiv.org/abs/2606.13740v1)
- **2026** · [Energy-Efficient On-Device RAG on a Mobile NPU: System Design and Benchmark on Snapdragon X Elite](https://arxiv.org/abs/2606.11257v1)
- **2026** · [EnerInfer: Energy-Aware On-Device LLM Inference](https://arxiv.org/abs/2606.23001v2)
- **2026** · [Inference in the Shadows: Taming Memory Bandwidth Contention in Mobile LLM Inference with Sereno](https://www.usenix.org/conference/osdi26/presentation/xin)
- **2026** · [Is Your NPU Ready for LLMs? Dissecting the Hidden Efficiency Bottlenecks in Mobile LLM Inference](https://doi.org/10.1145/3857370)
- **2026** · [Lever: Speculative LLM Inference on Smartphones](https://arxiv.org/abs/2605.16786v1)
- **2026** · [LOON: Efficient Self-Speculative Decoding for Looped Language Models on Mobile NPUs](https://arxiv.org/abs/2612.05572v1)
- **2026** · [Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls](https://arxiv.org/abs/2612.05714v1)
- **2026** · [What actually runs: a measurement study of language model placement and decode speed on the Apple Neural Engine](https://arxiv.org/abs/2608.22110v1)
- **2024** · [NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing](https://doi.org/10.1145/3620666.3651380)
- **2024** · [NITRO: LLM Inference on Intel Laptop NPUs](https://arxiv.org/abs/2412.11053v1)
- **2018** · [TVM: An Automated End-to-End Optimizing Compiler for Deep Learning](https://www.usenix.org/conference/osdi18/presentation/chen)

#### NPU Runtime Optimization

- **2026** · [HeteroMosaic: Exposing and Exploiting Heterogeneous Execution Opportunities for Energy-Efficient Edge LLM Inference](https://arxiv.org/abs/2607.12839v4)
- **2026** · [Orion: Characterizing and Programming Apple's Neural Engine for LLM Training and Inference](https://arxiv.org/abs/2603.06728v1)
- **2025** · [Accelerating Mobile Language Model via Speculative Decoding and NPU-Coordinated Execution](https://arxiv.org/abs/2510.15312v4)
- **2025** · [Characterizing Mobile SoC for Accelerating Heterogeneous LLM Inference](https://doi.org/10.1145/3731569.3764808)
- **2023** · [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180v1)

#### Backend Kernel Implementation

- **2026** · [EdgeFlow: Fast Cold Starts for LLMs on Mobile Devices](https://arxiv.org/abs/2604.09083v1)
- **2026** · [Efficient LLM Decoding on Ryzen AI NPUs](https://ieeexplore.ieee.org/document/11539471)
- **2026** · [FastTPS: An Optimized Method for LLM Token Phase for AI accelerators](https://arxiv.org/abs/2607.11211v1)
- **2026** · [Mapping Gemma3 onto an Edge Dataflow Architecture](https://arxiv.org/abs/2602.06063v2)
- **2026** · [Scaling LLM Test-Time Compute with Mobile NPU on Smartphones](https://arxiv.org/abs/2509.23324v1)
- **2026** · [TileFuse: A Fused Mixed-Precision Kernel Library for Efficient Quantized LLM Inference on AMD NPUs](https://arxiv.org/abs/2606.11357v2)
- **2026** · [W4A16 Mixed-Precision Matrix Multiplication on Decoupled Architecture: Kernel Design and Memory Bottleneck Analysis for Ascend NPUs](https://arxiv.org/abs/2601.16536v2)
- **2025** · [T-MAN: Enabling End-to-End Low-Bit LLM Inference on NPUs via Unified Table Lookup](https://arxiv.org/abs/2511.11248v1)
- **2024** · [FastAttention: Extend FlashAttention2 to NPUs and Low-resource GPUs](https://arxiv.org/abs/2410.16663v1)

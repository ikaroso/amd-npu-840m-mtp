"""Build and benchmark three exact 3072-input / 800-output scenarios (QA, Translation, Math)
using the current auto-switching XDNA2 NPU engine stack (L=1 single-row engine for draft=0,
FastMtp4 for MTP draft=3)."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from queue import Queue
from threading import Thread

from engine_router import EngineSpec, resolve_engine
from fast_tokenizer import load_chat_tokenizer


TARGET_PROMPT_TOKENS = 3072
TARGET_OUTPUT_TOKENS = 800
CONTEXT_LENGTH = 4096


def _build_qa_content() -> tuple[str, str, list[str]]:
    """Long Chinese systems-engineering technical report with concrete facts for cross-section QA."""
    header = (
        "请仔细阅读下方关于“星云-X2 边缘 NPU 推理平台 2026 年度架构评审与故障复盘报告”的完整技术文档，"
        "然后用清晰、严谨的中文依次回答文末全部 6 个问题。回答必须引用文档中的精确数据并给出必要的算式，不要编造文档中未出现的数据。\n\n"
        "=== 技术文档开始 ===\n"
    )
    sections = [
        (
            "【第1章：硬件平台与内存子系统规格】\n"
            "星云-X2 终端测试节点部署在轻薄笔记本平台上，搭载 4 核 8 线程 x86_64 处理器（支持 AVX-512）与代号为 Krackan 的 XDNA2 神经网络处理器。"
            "NPU 阵列采用 8 列 × 6 行拓扑：顶部 4 行共计 32 个 AIE2P 向量计算核（每核配备 64 KiB 本地数据 SRAM 与 16 KiB 程序存储），"
            "第 1 行为 8 个 MemTile（每片 512 KiB，合计 4 MiB 片上共享缓存），第 0 行为 8 个 Shim DMA 接口单元。"
            "系统配置双通道 16 GB DDR5-5600 内存（单条 8 GB × 2，操作系统实际可用 15.3 GB），双通道理论峰值内存带宽为 89.6 GB/s，"
            "实测 STREAM 拷贝有效带宽为 62.4 GB/s（约占理论峰值的 69.6%）。NPU 驱动版本为 32.0.203.329，固件版本 1.0.21.43，XRT 运行时版本 2.19.0。\n\n"
        ),
        (
            "【第2章：模型结构与全开源量化方案】\n"
            "目标模型为混合架构的 9B 大语言模型（Qwen3.5-9B），隐层维度 D=4096，总计 32 层：按每 4 层为一组，前 3 层为线性注意力门控 DeltaNet 层（共 24 层），"
            "第 4 层为标准分组查询注意力 GQA 层（共 8 层，16 个 Q 头、4 个 KV 头、头维度 DH=256），MLP 中间维度 12288，词表大小 248320。"
            "磁盘权重采用全开源 Q4NX 块排布：主投影矩阵统一使用 Q4_K 量化（32×256 权重块占 4736 字节，等效约 4.625 bit/参数），"
            "DeltaNet 的 alpha/beta 投影使用 Q8_0 量化（每块 8704 字节）并附带一份 BF16 副本供预填充使用，主模型文件 model.q4nx 总计 7.13 GB，"
            "MTP 单层草稿模型 model.mtp.q4nx 总计 140.7 MB（相对官方 BF16 权重采样余弦相似度不低于 0.9969）。"
            "磁盘上的词表输出头 lm_head.weight 为 Q8_0 格式（约 1.08 GB），加载到 NPU 时在线转为 Q4_K 以将显存占用和投影带宽压缩近一半。\n\n"
        ),
        (
            "【第3章：第一阶段故障复盘（驱动超时与数值分叉）】\n"
            "在 2026-11-30 11:08 的早期六内核联测中，节点发生 NPU 命令超时并触发 Windows 0x119 蓝屏重启。"
            "事后反汇编定位出两个底层缺陷：第一，旧版 DeltaNet 内核编译器将 32 个计算核的运行时参数缓冲区（RTP）分配在地址 43008，"
            "而宿主机 DMA 序列仍按旧偏移 48128 写入参数，导致计算核读到全零长度并永久阻塞在同步锁上；"
            "第二，在多候选 MTP 批量校验模式下，旧架构每次验证后在 CPU 上用 IEEE-754 FP32 重算被接受前缀的 DeltaNet 递推状态矩阵 S，"
            "但 AIE2P 硬件向量乘加指令 vmac.f 采用非 IEEE 补码后置加法器，二者存在约 1 ULP 的舍入差异，24 层累积后在第 4 至第 13 个 token 处即与贪心解码分叉。\n\n"
        ),
        (
            "【第4章：FastMtp4 单上下文架构改造】\n"
            "为同时解决数值分叉与吞吐瓶颈，工程团队构建了全新的 FastMtp4 四候选架构（verify_rows=4, max_draft=3）：\n"
            "1. DeltaNet 4 通道 S_out 直接回写：在 deltanet_layer_4.xclbin 中扩展 4 路 Shim S2MM 通道，将候选位置 t=0,1,2,3 更新后的递推矩阵 S 直接写回设备端 8 槽 ping-pong 环形缓冲区（每槽 2 MiB，每层 16 MiB，24 层合计 384 MiB）。校验完成后主机无需执行任何浮点重放，只需翻转槽位索引并拷贝 3 行卷积历史，将 800-token 长测中的 Replay 总耗时压低至 21.8 ms（占比 0.1%），并实现 800/800 逐 token 与贪心路径完全一致。\n"
            "2. Q4_K 零浮点转换 BFP16 矩阵核：将 uint4 权重减 8 中心化为 [-8, +7] 的 int8，直接拼入固定共享指数 0x85（133=127+6）的 bfp16ebs8 模板，调用单周期 512-MAC 指令 mac_4x8_8x16T 一次算完 4 个 token；并显式切换 conv_even 偶舍入与 AIE_LOOP_NO_UNROLL 消除指数寄存器溢栈。\n"
            "3. Attention 1x 共享 KV 重放与 2-token 打包：4 个候选仅从 DDR 读取 1 遍历史 KV 缓存（带宽降低 75%），完整历史 chunk 将每 2 个 token 的 4 个真实 Q 头拼入 8×8×8 MMUL，尾部未满 chunk 按 t=3,2,1,0 逆序执行原地单调因果掩码。\n"
            "4. 单硬件上下文热切换：离线编译生成 qwen3_5_mtp.switches（13 条冷/热切换控制包，1.91 MB），将 DeltaNet、Attention、LM Head 与 MTP Draft 四套图合并到同一 hw_context，隐状态在 72 KiB 共享 ping-pong BO 内流转，彻底消除跨上下文切换开销。\n\n"
        ),
        (
            "【第5章：WDDM 显存驻留限制与 16 层分块策略】\n"
            "在 3072 输入 / 800 输出压力测试中，当尝试将全部 32 层与 Q4_K 输出头打包进单次 xrt::runlist 提交（ONWX_MTP_CHUNK_LAYERS=32）时，"
            "系统在连续多阶段压测后触发 Windows WDDM 错误 0xc01e0200（视频内存管理器无法在单次提交中同时页锁定所有缓冲区）。"
            "核算单次提交的峰值驻留需求：32 层权重约 5.0 GB + 24 层 DeltaNet 状态环 384 MB + 8 层注意力 KV 缓存约 32 MB + Q4_K 输出头约 600 MB，合计约 6.0 GB，"
            "叠加预填充驻留缓冲区后超出 16 GB 共享内存下 WDDM 的单次页锁定配额。"
            "改为默认 16 层分块（Chunk 0 执行 0~15 层约 2.6 GB；Chunk 1 执行 16~31 层并融合 lm_head_q4k_4 约 3.2 GB）后，峰值驻留减半，不仅完全杜绝 0xc01e0200 错误，"
            "单轮 Verify 耗时还从 114.3 ms 降至 113.1 ms，3072/800 长测端到端稳定达到 23.32 tok/s（总耗时 43.81 秒），较基线 ONWX 1.3.2（17.64 tok/s、52.94 秒）提升 32.2%。\n\n"
        ),
        (
            "【第6章：草稿词表截断对不同语种接受率的影响】\n"
            "在 Qwen3.5 的 248,320 词表中，英文常用子词、数字、标点与代码符号主要集中在索引 0~32767 区间，而绝大多数常用汉字位于 95,000 以上。"
            "实测发现：在英文与百科长文基准（raw-input.json）上，前 16,384 词仅覆盖 85.1% 的输出 token，接受率受限于 60.5%（吞吐 20.55 tok/s）；"
            "扩展至 32,768 词后覆盖率跃升至 98.0%，接受率升至 75.92%（吞吐 23.32 tok/s），且单步草稿投影仅需约 1.5 ms（含 MTP 层总计约 8.0 ms/步）。"
            "但在纯中文问答场景下，32,768 截断词表会导致大部分中文 token 无法被草稿头提出（接受率跌至 10%~15%），"
            "因此运行时提供环境变量 ONWX_MTP_DRAFT_VOCAB（设为 248320 或 0 可切换为全词表草稿），以约 +10 ms/步的草稿投影代价换取中文场景的显著接受率提升。\n\n"
        ),
        (
            "【第7章：对照组基线、服务部署与验收门禁】\n"
            "横向对照（均在同机 3072/800）：CPU llama.cpp 5线程贪心 9.37 tok/s（188.18秒），开MTP降为 7.70 tok/s 且第38词分叉；"
            "Radeon 840M Vulkan（3072/128）贪心 10.08 tok/s，开MTP降为 9.75 tok/s 且第6词分叉；"
            "旧版开源6内核稳定版 11.35 tok/s（76.66秒，换4-bit头 12.42 tok/s / 70.53秒）；"
            "闭源原版 ONWX 1.3.2 关MTP 13.95 tok/s（64.30秒），开MTP（VT=2, 32K草稿头）17.64 tok/s（52.94秒）；"
            "本 FastMtp4（draft=3, 16层分块）实测 prefill 9.55秒、decode 23.32 tok/s、总耗时 43.81秒、接受率 75.92%、800/800完全一致。\n"
            "服务脚本 serve.py 默认监听 127.0.0.1:8101，常驻单进程复用权重（冷加载约35秒），续聊复用 513 token 可将 prefill 从 1.978秒降至 0.974秒；"
            "若主机空闲内存紧张，可将 ONWX_MTP_CHUNK_LAYERS 调低至 8（单次峰值压到约 1.9 GB，开销仅 +1.2 ms/轮）。"
            "发布硬门禁：(1) 9个程序SHA256匹配；(2) 短测 24/24 一致；(3) 长测 800/800 一致且 ≥21.17 tok/s；(4) 系统无重启且日志零设备错误。\n\n"
        ),
    ]
    footer = (
        "=== 技术文档结束 ===\n\n"
        "请基于上述第 1~7 章文档，逐一详细回答以下 6 个问题（每题标明题号并充分展开分析与计算）：\n"
        "1. 结合第 1 章与第 2 章数据，计算单次读取完整主模型权重（按 Q4_K 约 5.5 GB 估算）在理论峰值带宽和实测 STREAM 有效带宽下分别需要多少毫秒，并解释为什么普通逐 token 解码很难突破 14 tok/s。\n"
        "2. 对比第 3 章的两种历史缺陷，分别说明它们引发的故障现象、底层硬件原因，以及第 4 章的 FastMtp4 架构是如何逐一根治的。\n"
        "3. 根据第 5 章与第 7 章数据，解释为什么 ONWX_MTP_CHUNK_LAYERS=32 会触发 WDDM 0xc01e0200，改为 16 后为何更稳更快？若主机空闲内存紧张，应如何调整？\n"
        "4. 结合第 6 章说明草稿词表设为 16384、32768 和 248320 时各自在英文与中文场景下的优劣权衡，并给出面向不同用户的推荐配置。\n"
        "5. 根据第 7 章的对照组数据制作一张横向对比表（含方案、decode 吞吐、总耗时与一致性），并计算 FastMtp4 相比 CPU llama.cpp、旧版开源6内核以及闭源 ONWX 1.3.2 的加速比。\n"
        "6. 如果要将该平台部署为团队本地多轮代码与中文文档助手，请结合第 6~7 章给出上线配置参数、验收门禁清单与运维建议。"
    )
    return header, footer, sections


def _build_translation_content() -> tuple[str, str, list[str]]:
    """Long Chinese technical & AI architecture essay -> translate into high-quality, idiomatic English."""
    header = (
        "You are a senior technical translator specializing in computer architecture and AI systems. "
        "Translate the following Chinese technical essay into accurate, fluent, publication-grade English. "
        "Preserve all technical terminology, numerical figures, section headings, and logical nuances accurately. "
        "Translate continuously from Section 1 onward without summarizing or skipping any paragraphs.\n\n"
        "=== 待翻译中文技术文章开始 ===\n"
    )
    paragraphs = [
        (
            "一、边缘端大语言模型推理的内存墙困境\n"
            "过去三年中，大语言模型的参数规模与推理能力以惊人的速度演进，但当模型从数据中心走向个人笔记本电脑与边缘设备时，系统的主要瓶颈发生了根本性逆转。"
            "在云端多卡集群上，大规模批处理请求可以轻易将计算单元推向算力上限；而在本地单用户对话场景下，每次自回归解码仅生成一个词元（token），"
            "批大小恒等于一。这意味着每吐出一个字，硬件都必须把数以十亿计的模型权重完整地从片外主内存搬运到计算核心一次。"
            "以一台配备双通道 DDR5-5600 内存的轻薄本为例，其理论峰值带宽不足 90 GB/s，实测持续有效带宽往往徘徊在 60 GB/s 上下。"
            "对于一个 4 比特量化后仍占约 5.5 GB 的 90 亿参数模型而言，即便计算单元拥有每秒数十万亿次的矩阵算力，单次搬运权重就需要近百毫秒，"
            "从物理定律上将传统逐词解码速度死死锁在每秒 10 个词元左右。\n\n"
        ),
        (
            "二、从专用矩阵引擎到异构片上数据流\n"
            "为了在十余瓦的移动功耗预算内突破能效极限，现代客户端处理器开始集成面向神经网络的专用数据流阵列——神经网络处理器（NPU）。"
            "与传统图形处理器依赖大规模线程切换来掩盖访存延迟不同，基于空间数据流架构的 NPU（例如 AMD XDNA2 阵列）将数十个向量与矩阵计算核、"
            "分层片上静态存储器以及可编程直接内存访问引擎（Shim DMA）以二维网格方式互联。程序员不再只是编写通用的并行核函数，"
            "而是需要像设计微型硬件流水线一样，显式编排权重流、激活流与片上同步锁的精确节拍。"
            "当数据编排得当时，权重从主内存流经缓存片直接进入计算核的本地寄存器，与正在执行的块浮点矩阵乘指令高度重叠，能耗仅为通用处理器的几分之一；"
            "反之，哪怕单个缓冲区的同步锁失配或片上栈帧溢出，都会立刻导致流水线停顿甚至硬件命令超时。\n\n"
        ),
        (
            "三、推测解码：把访存瓶颈转化为并行算力优势\n"
            "既然单次解码受限于内存带宽而非计算吞吐，打破内存墙最直接的算法杠杆便是推测解码（Speculative Decoding）。"
            "其核心思想简洁而深刻：利用一个极轻量的草稿网络快速连续猜测未来 K 个候选词元，再把这 K+1 个位置打包成一个小批次，"
            "送入完整主模型中一次性并行校验。由于主模型的全部权重仍然只从 DDR5 读取一遍，却同时完成了 4 个甚至更多位置的矩阵计算，"
            "原本闲置的矩阵乘单元被瞬间填满。只要草稿命中率足够高，系统就能在几乎不增加主模型访存次数的情况下，将端到端有效生成速度翻倍甚至翻三倍。"
            "更重要的是，通过严格的贪心一致校验或拒绝采样准则，推测解码在数学上能够保证最终输出分布与原生大模型完全等价，绝不以牺牲模型智力换取速度。\n\n"
        ),
        (
            "四、混合线性注意力模型在端侧落地的特殊挑战\n"
            "新一代高效大模型（如 Qwen3.5 系列）普遍采用混合架构：在大部分网络层中使用线性复杂度的门控 DeltaNet 递推状态代替传统全注意力，"
            "仅在每隔数层的位置保留全局注意力以维持长距离精准检索能力。这种设计显著降低了长上下文下的键值缓存占用，却给推测解码带来了新的工程难题。"
            "对于传统注意力层，如果 3 个草稿中只有前 2 个被接受，回滚状态只需把键值缓存的写入指针向后退一格，几乎零成本；"
            "但对于 DeltaNet 层，每个词元都会原地改写一块数兆字节的二维递推状态矩阵 S。如果在批量验证后未能保留每个候选位置对应的精确中间状态，"
            "宿主机就不得不在处理器上重新演一遍递推公式。更棘手的是，NPU 硬件向量累加器与通用处理器遵循的 IEEE 浮点舍入细则存在微小差异，"
            "宿主机重算带来的哪怕单个最低有效位（1 ULP）的误差，经过二十余层非线性放大后，便会在短短十几个词元内导致整条生成轨迹与贪心基线彻底分叉。\n\n"
        ),
        (
            "五、硬件原生状态回写与共享上下文热切换\n"
            "真正成熟的端侧工程方案不能靠软件妥协，而必须直面硬件特性。针对 DeltaNet 的状态回滚难题，最彻底的解法是在 NPU 内核中开辟多路回写通道，"
            "将每个候选位置算出的硬件原生状态矩阵直接流式写入设备端的双缓冲槽位环中。校验一旦完成，宿主机只需原子切换下一个周期的读取槽位索引，"
            "既彻底消除了昂贵的处理器重放开销，又从根源上保证了批量校验与逐词解码逐位一致。"
            "与此同时，在操作系统层面，现代驱动对硬件上下文切换的调度代价极高。如果将线性注意力、标准注意力、词表投影与草稿层分散在多个独立上下文中，"
            "每轮推理数十次的上下文切换将吞噬掉算法创新带来的全部红利。通过离线编译生成轻量级控制包开关序列，将所有高频算子融合进同一个硬件上下文内实现微秒级热切换，"
            "并结合合理的分层分块提交策略以适配操作系统显存页调度上限，系统最终得以在普通轻薄本上稳定跑出超越云端早期服务体验的本地推理吞吐。\n\n"
        ),
        (
            "六、量化精度、词表截断与多语种权衡\n"
            "在极限压榨硬件性能的过程中，工程团队还必须面对另一类隐蔽的权衡：词表投影头与多语种覆盖率之间的矛盾。"
            "现代多语言大模型往往拥有超过二十万的超大词表，单是最后一层线性投影就占据超过十亿字节的存储与可观的访存时间。"
            "在校验阶段，为了确保与原模型数学完全一致，必须保留全词表计算；但在草稿阶段，词表截断是一把双刃剑。"
            "将草稿投影截断至前 32,768 个高频词元，可以将单步草稿延迟压缩到几毫秒以内，在英文写作与程序代码生成任务中覆盖率高达 98%，"
            "从而带来极高的整体吞吐；然而对于中文、日文等非拉丁语系文本，大量常用汉字的编号位于词表后段，过度截断会导致草稿频频落空。"
            "因此，优秀的本地推理引擎应当将草稿词表规模开放为可动态配置的运行参数，让开发者或终端用户根据语种与业务场景在极速英文模式与全语种均衡模式之间自由切换。\n\n"
        ),
        (
            "七、开放工具链与可复现基准测试的价值\n"
            "长期以来，端侧 NPU 的极致性能往往被锁在闭源二进制包与厂商黑盒驱动之后，社区开发者难以窥见内部算子排布，更无从针对特定模型开展二次优化。"
            "随着 MLIR-AIE、开源编译器后端以及公开模型转换工具链的逐步成熟，完全基于开源代码从零编译全套设备内核、控制包与宿主运行时已成为现实。"
            "在这一过程中，建立严苛、透明、可复现的端到端验收体系至关重要：任何宣称的加速比都必须在相同的输入词元序列、相同的上下文长度与严格的无损一致性核对下接受检验，"
            "同时如实记录冷加载时间、首字延迟、持续解码吞吐、系统稳定性以及跨任务泛化表现。只有经得起公开代码复现与第三方秒表检验的工程成果，"
            "才能真正推动边缘智能生态从封闭演示走向可靠的生产力工具。\n\n"
        ),
    ]
    extra_sections = [
        (
            "八、端侧推理中的编译器协同优化实践\n"
            "在传统通用处理器编程中，开发者习惯依赖成熟编译器自动完成循环展开、软件流水与寄存器分配；但在高度定制化的超长指令字（VLIW）神经网络计算核上，"
            "盲目信任默认优化策略往往适得其反。例如，当内层循环同时存活过多块浮点向量寄存器时，稀缺的共享指数寄存器池会迅速耗尽，"
            "迫使编译器将中间结果反复溢出到片上堆栈，瞬间抹平硬件矩阵单元带来的吞吐优势。反过来，通过分析反汇编指令发射密度与栈帧报告，"
            "在关键循环处显式抑制过度展开、将常量索引表移入静态数据段并采用零均值中心化编码，往往能够以极小的代码改动换取数倍的周期压缩。"
            "这种“算法工程师读汇编、系统工程师懂数值”的跨层协同，正是端侧推理性能突破最后百分之三十的关键所在。\n\n"
        ),
        (
            "九、面向长上下文与多轮交互的工程演进方向\n"
            "展望未来，本地大模型的真实使用场景远不止单次长文补全，更涵盖代码库问答、多轮文档审阅与离线代理任务。"
            "在这些场景中，如何高效复用多轮对话之间的公共前缀状态、如何在有限的共享内存中动态平衡上下文窗口与并发请求、"
            "以及如何进一步把块浮点低比特计算推广到视觉编码器与多模态融合层，将成为下一阶段的重点课题。"
            "随着软硬件协同设计的不断深入，个人计算设备将有能力在不依赖云端网络的前提下，以极低功耗提供低延迟、高隐私且完全可控的智能辅助体验。\n\n"
        ),
    ]
    footer = (
        "=== 待翻译中文技术文章结束 ===\n\n"
        "Please begin the complete, faithful English translation now:"
    )
    return header, footer, paragraphs + extra_sections


def _build_math_content() -> tuple[str, str, list[str]]:
    """Long 3K mathematical problem set with background definitions + 6 hard problems requiring full proofs."""
    header = (
        "下面是一份包含预备定义、背景材料与 6 道综合数学竞赛/工程应用题的完整试卷。"
        "请仔细阅读全部背景材料与条件约束，然后用严谨的中文和标准数学公式，从第 1 题到第 6 题依次给出完整推导过程与最终精确答案（禁止跳步或只给结论）。\n\n"
        "=== 背景材料与参考定义 ===\n"
    )
    background = [
        (
            "【参考材料 1：推测解码的截断几何分布模型】\n"
            "设主模型与草稿模型进行单轮推测解码，草稿深度为 K（即每轮由草稿模型顺序提出 K 个候选 token，连同上一步已确认的 1 个 token，共组成 L = K + 1 行送入主模型并行验证）。"
            "假设在独立同分布近似下，每个候选 token 被主模型接受的概率均为 p ∈ (0, 1)，且一旦第 j 个草稿被拒绝，后续草稿全部作废，同时主模型在第一个拒绝位置上直接修正并产出 1 个正确 token；"
            "若全部 K 个草稿均被接受，则主模型在第 K+1 行额外产出 1 个奖励 token，从而本轮共产出 K + 1 个有效 token。"
            "记本轮净产出 token 数为随机变量 N ∈ {1, 2, ..., K+1}，其概率分布为：对 m = 1, ..., K，P(N = m) = p^(m-1)(1 - p)；P(N = K + 1) = p^K。"
            "记每步草稿耗时为 t_d，单次主模型 L 行并行验证耗时为 t_v，则一轮总耗时为 T_cycle = K * t_d + t_v，稳态平均吞吐为 TPS = E[N] / T_cycle。\n\n"
        ),
        (
            "【参考材料 2：线性递推状态系统的数值误差传播模型】\n"
            "考虑离散时间递推系统 S_t = α_t S_{t-1} + v_t k_t^T，其中 S_t ∈ R^{d×d} 为状态矩阵，衰变因子 α_t ∈ (0, 1)，输入向量满足 ||k_t||_2 = 1，||v_t||_2 ≤ M。"
            "若每步计算引入有界舍入扰动矩阵 E_t，满足 ||E_t||_F ≤ ε，则第 t 步状态误差 ΔS_t = S̃_t - S_t 满足递推关系 ΔS_t = α_t ΔS_{t-1} + E_t。"
            "在多阶段堆叠网络中，若每层输出对状态矩阵的 Lipschitz 常数不超过 L_layer，且跨层存在残差连接，则误差在总深度 D 上的最坏增长界与谱范数乘积密切相关。\n\n"
        ),
        (
            "【参考材料 3：有限域同余与模算术基本工具】\n"
            "欧拉定理：若正整数 a 与 n 互素，则 a^{φ(n)} ≡ 1 (mod n)，其中 φ(n) 为欧拉函数。"
            "中国剩余定理（CRT）：若正整数 m_1, m_2, ..., m_r 两两互素，则同余方程组 x ≡ a_i (mod m_i) 在模 M = ∏ m_i 下存在唯一解。"
            "Lifting The Exponent（LTE）引理：设 p 为奇素数，若 p | (x - y) 且 p ∤ x、p ∤ y，则对任意正整数 n 有 v_p(x^n - y^n) = v_p(x - y) + v_p(n)。\n\n"
        ),
        (
            "【参考材料 4：多阶段贝叶斯更新与信息熵】\n"
            "给定先验概率 P(H) 与条件独立观测序列 X_1, ..., X_m，后验几率（posterior odds）等于先验几率乘以各次观测的似然比之积："
            "O(H | X_1, ..., X_m) = O(H) · ∏_{i=1}^m [P(X_i | H) / P(X_i | ¬H)]。"
            "对于二元假设检验，单次检测的灵敏度 Se = P(+ | H)，特异度 Sp = P(- | ¬H)，则阳性似然比 LR+ = Se / (1 - Sp)，阴性似然比 LR- = (1 - Se) / Sp。\n\n"
        ),
        (
            "【参考材料 5：对称矩阵特征值与瑞利商（Rayleigh Quotient）】\n"
            "设 A ∈ R^{n×n} 为实对称矩阵，其特征值按降序排列为 λ_1 ≥ λ_2 ≥ ... ≥ λ_n。对任意非零向量 x ∈ R^n，瑞利商 R(A, x) = (x^T A x) / (x^T x) 满足 λ_n ≤ R(A, x) ≤ λ_1。"
            "若 A 为三对角 Toeplitz 矩阵，主对角元为 a，次对角元为 b，则其特征值有闭式表达式 λ_k = a + 2b cos(kπ / (n + 1))，k = 1, 2, ..., n。\n\n"
        ),
        (
            "【参考材料 6：组合博弈与逆向归纳法】\n"
            "在完全信息有限步序贯博弈中，若参与人的效用函数满足严格字典序偏好（如生存优先于收益，收益相同时优先减少对手数量），"
            "可通过子博弈精炼纳什均衡（SPNE）从最终子博弈向前唯一（或在无差异分配集内）确定每一步的最优策略。"
            "在分析投票表决规则时，必须严格区分“至少半数（≥ ⌈n/2⌉）”与“严格超过半数（> n/2，即 ≥ ⌊n/2⌋ + 1）”。\n\n"
        ),
        (
            "【参考材料 7：微积分中的拉格朗日乘子法与凸优化】\n"
            "若目标函数 f(x) 在闭凸可行域上连续可微，且约束 g_i(x) = 0 定义光滑流形，则极值点满足梯度线性相关条件 ∇f(x*) = ∑ λ_i ∇g_i(x*)。"
            "对于约束优化中的带宽与能耗分配问题，利用均值不等式（AM-GM）、柯西-施瓦茨不等式（Cauchy-Schwarz）或琴生不等式（Jensen）常能直接给出紧致解析下界并判定取等条件。\n\n"
        ),
    ]
    footer = (
        "=== 正式试题（请从第 1 题到第 6 题逐题详细推导并给出精确结果） ===\n\n"
        "【第 1 题：推测解码期望与最优草稿深度】\n"
        "结合参考材料 1，已知某 NPU 引擎的单步草稿耗时 t_d = 8 ms，主模型 4 行验证耗时 t_v = 113 ms（当 K ∈ {1, 2, 3} 时验证均复用 4 行内核故 t_v 恒为 113 ms），普通无推测解码单步耗时为 115 ms。\n"
        "(1) 证明随机变量 N 的数学期望 E[N] = (1 - p^{K+1}) / (1 - p)，并求出方差 Var(N) 在 K=3、p=0.8 时的精确数值；\n"
        "(2) 当 K=3 时，求使推测解码吞吐严格高于普通解码（1000/115 ≈ 8.696 tok/s）的最小接受率临界值 p_0（精确到小数点后 3 位）；\n"
        "(3) 若实际接受率 p = 0.76，比较 K = 1, 2, 3 三种草稿深度下的稳态吞吐（tok/s），证明 K = 3 最优并计算三者的精确吞吐。\n\n"
        "【第 2 题：递推状态误差界与稳定条件】\n"
        "结合参考材料 2，假设每步衰变因子恒定为 α ∈ (0, 1)，初始误差 ΔS_0 = 0，每步舍入扰动满足 ||E_t||_F ≤ ε。\n"
        "(1) 用数学归纳法证明对任意正整数 t，||ΔS_t||_F ≤ ε (1 - α^t) / (1 - α) < ε / (1 - α)；\n"
        "(2) 若 α = 0.995，单步硬件与 CPU 的舍入差异 ε = 10^{-4}，经过 t = 800 步后，上界误差放大了多少倍？若某关键方向上每步误差同号叠加，解释为什么长序列下即使极小的 1 ULP 差异也会在若干步后翻转 argmax。\n\n"
        "【第 3 题：数论与模幂精确计算】\n"
        "结合参考材料 3，计算 7^{2026} 除以 1000 的余数（即最后三位十进制数字）。要求先分解 1000 = 8 × 125，利用欧拉定理分别求模 8 与模 125 的余数，再通过中国剩余定理精确合并，并验算。\n\n"
        "【第 4 题：两阶段条件独立贝叶斯检测】\n"
        "结合参考材料 4，某罕见故障的先验发生率 P(H) = 0.002。现有两种条件独立的诊断测试：测试 A 灵敏度 99%、特异度 98%；测试 B 灵敏度 95%、特异度 99%。\n"
        "(1) 若某设备在测试 A 中呈阳性，求后验故障概率 P(H | A+)；\n"
        "(2) 若该设备继续接受测试 B 且同样呈阳性，求联合后验概率 P(H | A+, B+)；\n"
        "(3) 若测试 A 呈阳性但测试 B 呈阴性，求后验概率 P(H | A+, B-)（结果均精确到百分比小数点后 2 位）。\n\n"
        "【第 5 题：三对角矩阵特征值与最优能量分配】\n"
        "结合参考材料 5 与 7：\n"
        "(1) 求 4 阶对称三对角矩阵 A（主对角元全为 2，次对角元全为 -1）的全部 4 个精确特征值，并计算其条件数 κ_2(A) = λ_max / λ_min（用根号精确表示并给出小数近似值）；\n"
        "(2) 现有总预算 B = 100 分配给 3 个串联流水段（耗时分别为 c_1/x_1, c_2/x_2, c_3/x_3，其中 c_1 = 16, c_2 = 25, c_3 = 9，且 x_1 + x_2 + x_3 = 100, x_i > 0），用柯西-施瓦茨不等式求总耗时之和的最小值及最优分配 (x_1, x_2, x_3)。\n\n"
        "【第 6 题：严格过半数海盗分金博弈】\n"
        "结合参考材料 6，5 名理性海盗（编号 1 到 5，1 号最年长）分 100 枚不可分割的金币，由最年长者提议，全体（含提议者）投票，必须获得【严格超过半数】赞成票才能通过，否则提议者被处死。偏好顺序：保命 > 金币最多 > 尽量处死更多海盗。请从 n = 1, 2, 3, 4, 5 逆向归纳完整推导，给出 1 号的最优分配方案并说明是否存在多解。"
    )
    return header, footer, background


def _pad_to_exact_tokens(tokenizer, header: str, footer: str, blocks: list[str], filler_unit: str, target_tokens: int) -> tuple[str, list[int]]:
    """Assemble prompt text and trim/extend cleanly inside a supplementary notes block so
    apply_chat_template yields EXACTLY target_tokens input_ids."""
    def encode_prompt(body_text: str) -> list[int]:
        msgs = [{"role": "user", "content": body_text}]
        return tokenizer.apply_chat_template(
            msgs, tokenize=True, return_dict=True, add_generation_prompt=True, enable_thinking=False
        )["input_ids"]

    kept = list(blocks)
    while kept and len(encode_prompt(header + "".join(kept) + footer)) > target_tokens:
        kept.pop()
    base = header + "".join(kept)
    ids = encode_prompt(base + footer)
    if len(ids) > target_tokens:
        raise ValueError(f"Header + footer alone exceeds {target_tokens} tokens ({len(ids)})")

    # If we dropped a block, use that dropped block first before repeating filler_unit.
    extra_pool = blocks[len(kept):]
    sup_blocks = []
    idx = 1
    while len(ids) < target_tokens:
        if extra_pool:
            sup_blocks.append(extra_pool.pop(0))
        else:
            sup_blocks.append(filler_unit.format(idx=idx))
            idx += 1
        ids = encode_prompt(base + "".join(sup_blocks) + footer)

    if len(ids) == target_tokens:
        return base + "".join(sup_blocks) + footer, ids

    # Back off last block and binary-search its prefix length.
    last = sup_blocks.pop()
    prefix = base + "".join(sup_blocks)
    lo, hi = 0, len(last)
    best_text = None
    best_ids = None
    while lo <= hi:
        mid = (lo + hi) // 2
        cand_text = prefix + last[:mid].rstrip() + "\n\n" + footer
        cand_ids = encode_prompt(cand_text)
        if len(cand_ids) == target_tokens:
            best_text, best_ids = cand_text, cand_ids
            break
        if len(cand_ids) < target_tokens:
            lo = mid + 1
            best_text, best_ids = cand_text, cand_ids
        else:
            hi = mid - 1

    # Fine-tune remaining +/- 1..3 tokens if BPE boundary jumped over exact target.
    text = best_text
    ids = best_ids
    pad_tokens = ["。", " ", "；", "1", "0", "a", "."]
    cut_marker = "\n\n" + footer
    assert text.endswith(cut_marker)
    body_part = text[: -len(cut_marker)]
    guard = 0
    while len(ids) < target_tokens and guard < 32:
        guard += 1
        added = False
        for ch in pad_tokens:
            cand = body_part + ch + cut_marker
            cids = encode_prompt(cand)
            if len(ids) < len(cids) <= target_tokens:
                body_part = body_part + ch
                ids = cids
                added = True
                break
        if not added:
            body_part = body_part + " 0"
            ids = encode_prompt(body_part + cut_marker)

    if len(ids) != target_tokens:
        raise RuntimeError(f"Could not hit exact {target_tokens} tokens, got {len(ids)}")
    return body_part + cut_marker, ids


def build_all_scenarios(tokenizer) -> dict[str, dict]:
    scenarios = {}

    # 1. QA
    h, f, blocks = _build_qa_content()
    qa_filler = (
        "【补充运行日志 #{idx:02d}】周期采样记录：节点温度 64°C，NPU 核心频率稳定运行，DDR5-5600 有效带宽利用率 68.5%，"
        "DeltaNet 状态环 8 槽位校验通过，无 WDDM 页调度告警，前缀缓存命中计数与预期完全一致，继续按默认 16 层分块策略运行。\n\n"
    )
    txt, ids = _pad_to_exact_tokens(tokenizer, h, f, blocks, qa_filler, TARGET_PROMPT_TOKENS)
    scenarios["qa"] = {
        "name": "长文档技术 QA（中文文档 + 6 问综合推理）",
        "language": "zh_in -> zh_out",
        "prompt_text": txt,
        "input_ids": ids,
        "input_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }

    # 2. Translation (ZH -> EN)
    h, f, blocks = _build_translation_content()
    tr_filler = (
        "十、补充案例分析（编号 {idx:02d}）：在真实研发流水线中，工程团队对不同批量大小、分块深度与词表截断参数进行了系统回归测试。"
        "结果表明，当片上数据复用率提升至四倍且上下文切换控制在微秒级时，端侧设备的每瓦有效生成吞吐可以稳定领先传统图形处理器方案，"
        "为离线文档处理、代码审阅与专业翻译任务提供了可预测的低延迟保障。\n\n"
    )
    txt, ids = _pad_to_exact_tokens(tokenizer, h, f, blocks, tr_filler, TARGET_PROMPT_TOKENS)
    scenarios["translation"] = {
        "name": "技术长文翻译（3K 中文长文 → 英文）",
        "language": "zh_in -> en_out",
        "prompt_text": txt,
        "input_ids": ids,
        "input_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }

    # 3. Math
    h, f, blocks = _build_math_content()
    math_filler = (
        "【补充参考引理 #{idx:02d}】在数值分析与组合概率推导中，若递推数列满足 a_{{n+1}} = r a_n + c（r ≠ 1），"
        "可通过构造不动点 a* = c / (1 - r) 将其化为等比数列 a_n - a* = r^n (a_0 - a*)；"
        "检验概率模型时需同时验证所有互斥事件的概率非负且求和严格等于 1，并在关键边界点代入特例复核公式量纲与单调性。\n\n"
    )
    txt, ids = _pad_to_exact_tokens(tokenizer, h, f, blocks, math_filler, TARGET_PROMPT_TOKENS)
    scenarios["math"] = {
        "name": "高难度综合数学题（6 题完整推导：概率/数论/矩阵/博弈/优化）",
        "language": "zh_math_in -> zh_math_out",
        "prompt_text": txt,
        "input_ids": ids,
        "input_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }

    return scenarios


def _reader(stream, q, stderr_tail: list[str]):
    with stream:
        for line in stream:
            if line.startswith("@onwx "):
                try:
                    q.put(json.loads(line[6:]))
                except ValueError:
                    q.put({"failed": "invalid worker event"})
            else:
                text = line.strip()
                if text:
                    stderr_tail.append(text)
                    if len(stderr_tail) > 20:
                        del stderr_tail[0]
    q.put({"failed": "native worker exited", "stderr": stderr_tail[-8:]})


def _entry_from_report(report: dict, decoded: str, ext_wall_s: float | None = None,
                       ext_decode_tps: float | None = None) -> dict:
    prefill_tps = report["prompt_tokens"] / report["prefill_s"] if report["prefill_s"] > 0 else 0.0
    phases = {}
    mt = report.get("mtp_timing", "")
    for label in ("Prime", "Draft", "Verify", "Replay"):
        m = re.search(rf"{label}\s+\([^)]*\):\s+([0-9.]+)\s+ms", mt)
        if m:
            phases[label.lower() + "_ms"] = float(m.group(1))
    entry = {
        "prompt_tokens": report["prompt_tokens"],
        "completion_tokens": report["completion_tokens"],
        "prefill_s": round(report["prefill_s"], 4),
        "prefill_tps": round(prefill_tps, 2),
        "decode_s": round(report["decode_s"], 4),
        "decode_tps": round(report["decode_tps"], 2),
        "wall_s": round(report["wall_s"], 4),
        "mtp_draft_depth": report.get("mtp_draft_depth", 0),
        "mtp_cycles": report.get("mtp_cycles", 0),
        "mtp_acceptance": round(report.get("mtp_acceptance", 0.0), 4),
        "phases": phases,
        "token_ids": report["token_ids"],
        "output_preview": decoded[:320],
    }
    if ext_wall_s is not None:
        entry["external_wall_s"] = round(ext_wall_s, 4)
    if ext_decode_tps is not None:
        entry["external_decode_tps"] = round(ext_decode_tps, 2)
    return entry


def run_config_worker(spec: EngineSpec, model_dir: Path, context_length: int,
                      cfg_name: str, scenarios: dict[str, dict], out_dir: Path, tokenizer) -> dict:
    env = spec.build_env()
    cmd = [
        str(spec.runner.resolve()),
        str(model_dir.resolve()),
        str(spec.program_root.resolve()),
        "Qwen3.5-9B-NPU2",
        "--worker",
        str(context_length),
    ]
    print(
        f"\n=== Starting worker [{cfg_name}] {spec.label} "
        f"(runner={spec.runner.name}, progs={spec.program_root.name}, ctx={context_length}) ===",
        flush=True,
    )
    t_load0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", env=env,
    )
    q = Queue()
    stderr_tail: list[str] = []
    Thread(target=_reader, args=(proc.stderr, q, stderr_tail), daemon=True).start()
    ready = q.get(timeout=180)
    if not ready.get("ready"):
        raise RuntimeError(f"[{cfg_name}] worker failed to start: {ready}")
    load_s = time.perf_counter() - t_load0
    print(f"[{cfg_name}] worker ready in {load_s:.2f}s", flush=True)

    results = {}
    try:
        for key, sc in scenarios.items():
            print(f"[{cfg_name}] running {key} ({len(sc['input_ids'])} -> {TARGET_OUTPUT_TOKENS})...", flush=True)
            t_ext0 = time.perf_counter()
            payload = {
                "token_ids": sc["input_ids"],
                "steps": TARGET_OUTPUT_TOKENS,
                "stop_at_eos": False,
                "reuse_prefix": False,
            }
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()

            report = None
            t_first = None
            tok_count = 0
            while True:
                ev = q.get(timeout=300)
                if "failed" in ev or "error" in ev:
                    raise RuntimeError(f"[{cfg_name}/{key}] {ev}")
                if "token" in ev:
                    tok_count += 1
                    if tok_count == 1:
                        t_first = time.perf_counter()
                elif "result" in ev:
                    report = ev["result"]
                    break
            t_ext1 = time.perf_counter()

            ext_wall_s = t_ext1 - t_ext0
            ext_decode_s = (t_ext1 - t_first) if t_first else report["decode_s"]
            ext_decode_tps = (report["completion_tokens"] - 1) / ext_decode_s if ext_decode_s > 0 else 0.0

            decoded = tokenizer.decode(report["token_ids"], skip_special_tokens=True)
            (out_dir / f"{cfg_name}_{key}.txt").write_text(decoded, encoding="utf-8")
            (out_dir / f"{cfg_name}_{key}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

            entry = _entry_from_report(report, decoded, ext_wall_s=ext_wall_s, ext_decode_tps=ext_decode_tps)
            results[key] = entry
            print(
                f"  -> {key}: prefill={entry['prefill_tps']:.1f} tok/s ({entry['prefill_s']:.2f}s) | "
                f"decode={entry['decode_tps']:.2f} tok/s (ext {entry['external_decode_tps']:.2f}) | "
                f"wall={entry['wall_s']:.2f}s | accept={entry['mtp_acceptance']*100:.1f}%",
                flush=True,
            )
    finally:
        if proc.stdin:
            proc.stdin.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    meta = {
        "engine_mode": spec.mode,
        "engine_label": spec.label,
        "runner": str(spec.runner.relative_to(model_dir.resolve().parents[2]))
        if model_dir.resolve().parents[2] in spec.runner.resolve().parents else spec.runner.name,
        "program_root": spec.program_root.name,
        "auto_reason": spec.auto_reason,
        "load_s": round(load_s, 3),
        "draft": spec.draft,
        "draft_vocab": spec.draft_vocab,
    }
    (out_dir / f"{cfg_name}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {**meta, "runs": results}


def main():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=repo_root / ".build/weights/Qwen3.5-9B-rebuilt-Q4NX")
    parser.add_argument("--out-dir", type=Path, default=repo_root / "results/local/bench-3scenarios")
    parser.add_argument("--summary-out", type=Path, default=repo_root / "results/krackan-qwen35-3scenarios.json")
    parser.add_argument("--context", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--cooldown", type=float, default=5.0,
                        help="seconds to pause between worker configs for clean NPU teardown")
    parser.add_argument("--configs", nargs="+", default=["greedy", "mtp_32k", "mtp_248k"],
                        choices=["greedy", "greedy_l4", "mtp_32k", "mtp_248k"])
    parser.add_argument("--scenarios", nargs="+", default=["qa", "translation", "math"],
                        choices=["qa", "translation", "math"])
    parser.add_argument("--merge-existing", action="store_true",
                        help="merge previously saved out-dir JSON runs for configs/scenarios not run now")
    parser.add_argument("--build-prompts-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_chat_tokenizer(args.model_dir)
    scenarios = build_all_scenarios(tokenizer)

    for key, sc in scenarios.items():
        (args.out_dir / f"prompt_{key}.txt").write_text(sc["prompt_text"], encoding="utf-8")
        (args.out_dir / f"input_{key}.json").write_text(
            json.dumps(sc["input_ids"], separators=(",", ":")), encoding="utf-8"
        )
        print(f"Prompt [{key}]: {len(sc['input_ids'])} tokens, sha256={sc['input_sha256'][:16]}...", flush=True)

    if args.build_prompts_only:
        return

    cfg_defs = {
        "greedy": (0, 32768, False),
        "greedy_l4": (0, 32768, True),
        "mtp_32k": (3, 32768, False),
        "mtp_248k": (3, 248320, False),
    }
    selected_scenarios = {k: scenarios[k] for k in args.scenarios}
    all_runs = {}
    for idx, cfg in enumerate(args.configs):
        if idx > 0 and args.cooldown > 0:
            print(f"\nCooldown {args.cooldown:.1f}s before [{cfg}]...", flush=True)
            time.sleep(args.cooldown)
        draft, dv, same_engine = cfg_defs[cfg]
        spec = resolve_engine(
            repo_root=repo_root,
            model_dir=args.model_dir,
            draft=draft,
            draft_vocab=dv,
            chunk_layers=16,
            shared_head=True,
            force_same_engine=same_engine,
        )
        all_runs[cfg] = run_config_worker(
            spec, args.model_dir, args.context, cfg, selected_scenarios, args.out_dir, tokenizer
        )

    if args.merge_existing:
        for cfg in ("greedy", "mtp_32k", "mtp_248k"):
            if all((args.out_dir / f"{cfg}_{k}.json").is_file() for k in scenarios):
                draft, dv, same_engine = cfg_defs[cfg]
                spec = resolve_engine(
                    repo_root=repo_root, model_dir=args.model_dir, draft=draft, draft_vocab=dv,
                    chunk_layers=16, shared_head=True, force_same_engine=same_engine,
                )
                if cfg not in all_runs:
                    meta_path = args.out_dir / f"{cfg}_meta.json"
                    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {
                        "engine_mode": spec.mode,
                        "engine_label": spec.label,
                        "runner": str(spec.runner.relative_to(repo_root))
                        if repo_root in spec.runner.resolve().parents else spec.runner.name,
                        "program_root": spec.program_root.name,
                        "auto_reason": spec.auto_reason,
                        "load_s": None,
                        "draft": spec.draft,
                        "draft_vocab": spec.draft_vocab,
                    }
                    all_runs[cfg] = {**meta, "runs": {}}
                merged_runs = {}
                for k in ("qa", "translation", "math"):
                    if k in all_runs[cfg]["runs"]:
                        merged_runs[k] = all_runs[cfg]["runs"][k]
                    else:
                        rep = json.loads((args.out_dir / f"{cfg}_{k}.json").read_text(encoding="utf-8"))
                        txt_path = args.out_dir / f"{cfg}_{k}.txt"
                        dec = txt_path.read_text(encoding="utf-8") if txt_path.is_file() else ""
                        merged_runs[k] = _entry_from_report(rep, dec)
                all_runs[cfg]["runs"] = merged_runs
                print(f"Merged complete 3-scenario runs for [{cfg}] from {args.out_dir}", flush=True)

    ordered_cfgs = [c for c in ("greedy", "greedy_l4", "mtp_32k", "mtp_248k") if c in all_runs]
    all_runs = {c: all_runs[c] for c in ordered_cfgs}

    ref_greedy = "greedy" if "greedy" in all_runs else None
    ref_mtp = "mtp_248k" if "mtp_248k" in all_runs else ("mtp_32k" if "mtp_32k" in all_runs else None)
    summary = {
        "date": datetime.date.today().isoformat(),
        "device": "AMD Ryzen AI 5 430 / XDNA2 Krackan / 16GB DDR5-5600 / Windows 11 Build 26300 / XRT 2.19.0",
        "engine": "ONWX-OPEN-SOURCE auto-switch stack (L=1 Q4_K single-context for draft=0, FastMtp4 chunk_layers=16 for MTP)",
        "workload": {
            "prompt_tokens": TARGET_PROMPT_TOKENS,
            "completion_tokens": TARGET_OUTPUT_TOKENS,
            "context": args.context,
            "temperature": 0.0,
            "stop_at_eos": False,
            "reuse_prefix": False,
        },
        "scenarios": {
            k: {
                "name": v["name"],
                "language": v["language"],
                "prompt_tokens": len(v["input_ids"]),
                "input_sha256": v["input_sha256"],
            }
            for k, v in scenarios.items()
        },
        "results": {},
    }

    for cfg, data in all_runs.items():
        cfg_out = {
            "engine_mode": data["engine_mode"],
            "engine_label": data["engine_label"],
            "runner": data["runner"],
            "program_root": data["program_root"],
            "auto_reason": data["auto_reason"],
            "load_s": data["load_s"],
            "draft": data["draft"],
            "draft_vocab": data["draft_vocab"],
            "scenarios": {},
        }
        for k, entry in data["runs"].items():
            cur_ids = entry["token_ids"]
            clean_entry = {ek: ev for ek, ev in entry.items() if ek != "token_ids"}
            if ref_greedy:
                g_run = all_runs[ref_greedy]["runs"][k]
                g_ids = g_run["token_ids"]
                clean_entry["decode_speedup_vs_greedy"] = round(
                    entry["decode_tps"] / g_run["decode_tps"], 3
                ) if g_run["decode_tps"] > 0 else 0.0
                clean_entry["wall_speedup_vs_greedy"] = round(
                    g_run["wall_s"] / entry["wall_s"], 3
                ) if entry["wall_s"] > 0 else 0.0
                clean_entry["matching_vs_greedy"] = sum(a == b for a, b in zip(g_ids, cur_ids))
                clean_entry["first_diff_vs_greedy"] = next(
                    (i + 1 for i, (a, b) in enumerate(zip(g_ids, cur_ids)) if a != b), None
                )
            if ref_mtp:
                m_ids = all_runs[ref_mtp]["runs"][k]["token_ids"]
                clean_entry["matching_vs_" + ref_mtp] = sum(a == b for a, b in zip(m_ids, cur_ids))
                clean_entry["first_diff_vs_" + ref_mtp] = next(
                    (i + 1 for i, (a, b) in enumerate(zip(m_ids, cur_ids)) if a != b), None
                )
            cfg_out["scenarios"][k] = clean_entry
        summary["results"][cfg] = cfg_out

    args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark summary to {args.summary_out}", flush=True)


if __name__ == "__main__":
    main()

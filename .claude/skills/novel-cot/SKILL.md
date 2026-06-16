---
name: novel-cot
description: 操作 流水线（文库抓取 → 本地 QwQ 翻译日→中 → Style-Bert-VITS2 日语 TTS → 上传）时触发。说明怎么跑、认证怎么配、同步契约在哪、断点续传与 TTS 接法。
---

# 操作指南

思维链流水线：**文库** → 本地 **ollama QwQ** 翻译日→中 → **Style-Bert-VITS2 日语 TTS** → 上传图书库。完整设计见 [DESIGN.md](../../../DESIGN.md)。

## 依赖与环境

- 系统 python3 **无 pip/venv**；唯一硬依赖是 `requests`（通常已随系统装）。HTML 解析用标准库 `html.parser`，**不需要 bs4/lxml**；`.env` 用标准库兜底解析，**不需要 python-dotenv**。
- ollama QwQ 在本地 `:11434`，模型 `hf.co/bartowski/Qwen_QwQ-32B-GGUF:Q5_K_M`（即「qwen 5 km」）。

## 命令

- 只读自测（ollama + 文库解析 + 搜索 + TTS）：`python3 scripts/smoke_test.py`
- 列候选：`python3 scripts/run.py list --limit 10`
- 处理一部（`DRY_RUN=true` 只抓+译不写库）：`python3 scripts/run.py process`
- 一直跑（挑库里没有的逐部处理）：`python3 scripts/run.py loop [--max-books N] [--publish]`
- 测一句 TTS：`python3 scripts/run.py tts "こんにちは。"`
- **写库前看 `DRY_RUN`；写生产前必须先跟用户确认。** 默认不发布（`isPublished=false`），留人工复核。

## 认证（apikey，唯一模式）

- Key 在 manager 后台「」创建。
- 同步接口契约

## 其它

- 断点续传：每部书进度落 `state/<source>_<id>.json`，中断重跑自动接上；去重靠已有标题 + state 的 `completed`。
- **TTS = Style-Bert-VITS2**（`tts/sbv2.py`，16G 内日语首选；显存约 2GB，与 QwQ 分卡：SBV2→5060 Ti（`SBV2_CUDA_DEVICE=1`）、QwQ→5090，互不抢显存）：设 `.env` `TTS_PROVIDER=sbv2` 即可——`SBV2_AUTOSTART=true`（默认）会自动用 SBV2 的 `.venv` 拉起服务端、进程退出时关闭、已在跑则复用，**无需手动开进程**（SBV2 装在 `~/code/Style-Bert-VITS2`，`SBV2_*` 见 `.env.example`）。pipeline 在建句后逐句合成日文音频，断点续传记在 state 的 `audio`；仅真实上传（非 `DRY_RUN`）时合成。默认 `stub` 仍为占位。
  - SBV2 环境坑（已踩过）：5090(sm_120) 必须 `torch≥2.7 cu128`（旧 `torch<2.4` 不认卡）；`transformers` 必须 `4.44.2`（5.x 会让 BERT fp16 与合成网络 fp32 在 conv 处 dtype 冲突）；装依赖用 `requirements-infer.txt` 并剔掉其 torch 旧 pin。

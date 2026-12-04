# ComfyUI-Doctor

> 🌐 **免费在线工作流体检（免安装、纯浏览器本地运行不上传文件）**：https://gonewiththesakura-creator.github.io/comfyui-doctor/

零依赖（仅 Python 3.12 标准库）的 **ComfyUI 工作流体检、Wan 2.2 FPS/帧数对齐检测、12G 显存 OOM 风险诊断与一键修复工具**。同时支持标准 UI 导出格式（`nodes` / `links`）与 API Prompt JSON 格式。

A zero-dependency Python 3.12 CLI & library that diagnoses ComfyUI workflows (both UI and API formats) for broken links, Wan 2.2 `4k+1` frame / FPS mismatches, and 12G VRAM OOM risks, with a safe `--fix-12g` patcher and self-contained HTML reports.

## 核心检查项 / Diagnostics

1. **图结构完整性 (Graph Integrity)**: 检测断链 (`BROKEN_LINK_SOURCE` / `BROKEN_LINK_TARGET` / `MISSING_INPUT_LINK`)、孤立节点 (`ORPHAN_NODE`)、模型加载器未填 (`EMPTY_MODEL_INPUT`)。
2. **Wan 2.2 & 视频时序对齐 (FPS & Frame Alignment)**: 检查 Wan 系列视频长度是否符合 `4k+1` 规则（如 77、81、85），以及 `VHS_LoadVideo` 与 `VHS_VideoCombine` 之间的静态 FPS 不匹配 (`FPS_MISMATCH`)。
3. **12G 显存 OOM 风险检测 (12G VRAM OOM Risk)**: 识别超高分辨率、大于 1 的 `batch_size`、`fp32` 权重精度和过高采样步数。
4. **安全一键修复 (`--fix-12g`) & 深色 HTML 报告 (`--html`)**: 自动输出降显存/对齐帧率的安全修复副本，并生成单文件深色诊断报告。

## 快速开始 / Quick Start

```bash
python comfyui_doctor.py workflow.json
python comfyui_doctor.py workflow.json --html report.html
python comfyui_doctor.py workflow.json --fix-12g workflow_12g.json --json
```

运行测试 / Run Tests:
```bash
python -m unittest discover -s tests -v
```

## Windows 懒人拖拽包与支持 / Pro Pack & Support

- 核心脚本完全基于 MIT 协议开源。如需 **《12G 显存排坑参数清单》体验版（¥9.90）** 或 **Windows 双击拖拽一键修复批处理懒人包（¥29）**，可直接获取支持维护：[ComfyUI-Doctor 懒人实战包（¥9.90 起）](https://afdian.com/item/5099d848ef1c11f1931d525400c8052f) · [创作者主页](https://afdian.com/a/AIwenXZ)。

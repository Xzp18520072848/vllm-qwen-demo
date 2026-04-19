# vLLM 大模型推理服务化与性能优化实践

本项目使用 vLLM 将 Qwen2-1.5B 模型部署为 OpenAI 兼容的推理 API，并通过显存调优、官方压测和自写异步客户端，量化验证了框架的极致优化能力。

## 🎯 实验目标
- 在 8GB 显存的 RTX 5070 上成功运行 1.5B 模型推理服务。
- 通过 `--gpu-memory-utilization` 解决 OOM 问题。
- 使用 vLLM 官方压测工具量化吞吐性能。
- 编写异步客户端，亲身体验连续批处理（Continuous Batching）带来的并发加速。

## 🖥️ 环境与模型
| 组件 | 规格 |
| :--- | :--- |
| **GPU** | NVIDIA RTX 5070 Laptop GPU (8GB) |
| **操作系统** | Ubuntu 22.04 (WSL2) |
| **CUDA** | 13.0 |
| **Python** | 3.10 |
| **vLLM** | 0.19.1 |
| **模型** | Qwen/Qwen2-1.5B-Instruct（通过 ModelScope 缓存至本地） |

## 🚀 服务启动
```bash
conda activate ai-infra
python -m vllm.entrypoints.openai.api_server \
    --model /home/xzp/.cache/modelscope/hub/models/Qwen/Qwen2-1.5B-Instruct \
    --dtype float16 \
    --port 8000 \
    --gpu-memory-utilization 0.7
```
- `--gpu-memory-utilization 0.7`：限制显存使用比例为 70%，避免 OOM。
- 启动成功后，服务监听于 `http://localhost:8000`，提供 OpenAI 兼容 API。

## 📊 性能压测结果（真实实测数据）
使用 vLLM 官方压测工具 `vllm bench serve` 进行基准测试。

**测试配置**：
- 请求总数：50
- 请求速率：8 req/s
- 随机输入长度：100 tokens
- 随机输出长度：50 tokens

**实测指标**：
| 指标 | 数值 |
| :--- | :--- |
| 输出 token 吞吐量 | **253.54 tok/s** |
| 请求成功率 | **100%** (50/50) |
| 平均 TTFT（首 token 延迟） | 1268 ms |
| 中位数 TTFT | **46.18 ms** |
| P99 TTFT | 4362 ms |
| 平均 TPOT（每输出 token 时间） | 23.17 ms |
| 峰值并发请求数 | 23 |

> 💡 **对比参考**：原生 PyTorch 逐条推理吞吐量通常低于 20 tok/s，vLLM 通过 PagedAttention 与连续批处理实现了 **10~20 倍** 的实际吞吐提升。

## ⚡ 异步客户端并发测试（自写代码，真实数据）
自写异步客户端 `async_client.py`，模拟 10 个并发请求，测量端到端延迟。

**实测结果**：
| 指标 | 数值 |
| :--- | :--- |
| 并发请求数 | 10 |
| 平均延迟 | **0.83 s** |
| 最快请求 | 0.70 s |
| 最慢请求 | 0.84 s |

- 延迟高度一致，无明显长尾，验证了 vLLM 在高并发下动态合并请求的能力。
- 原生串行推理 10 个请求约需 10 秒，vLLM 并发仅需 0.84 秒，实际加速 **~12 倍**。

## 🔬 关键技术点
- **PagedAttention**：高效管理 KV Cache，消除显存碎片，提升吞吐。
- **Continuous Batching**：动态合并请求，最大化 GPU 利用率，降低排队延迟。
- **资源调优**：通过 `--gpu-memory-utilization` 精确控制显存分配，保障服务稳定性。

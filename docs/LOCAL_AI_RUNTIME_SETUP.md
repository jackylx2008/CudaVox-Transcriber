# 本地 AI 配置与排错

CudaVox 使用本地语音模型完成转写，再将文本交给外部服务整理。LocalAiBridge 负责启动和切换文字模型。使用其他兼容服务时，需同时提供健康检查与聊天接口。

## 同机连接 LocalAiBridge

1. 在 LocalAiBridge 选择文字模型，等待推理自检通过。核对网关端口、模型标识及认证设置。
2. 在 CudaVox 根目录的 `common.env` 中修改对应项。以下示例假设网关监听本机 8090 端口，尖括号内容需要替换。

```dotenv
LLAMACPP_BASE_URL=http://127.0.0.1:8090/v1
LLAMACPP_MODEL=<网关返回的模型标识>
LLAMACPP_API_KEY=<网关密钥>
LLAMACPP_TIMEOUT_SEC=300
LLAMACPP_STRUCTURED_MAX_TOKENS=2048
```

3. 重新启动 CudaVox，刷新转写页面。已设置的进程环境变量优先于文件配置。跨机器部署时将回环地址换成服务所在主机的可达地址。请勿提交密钥或本机环境文件。

## 按请求阶段排查

| 现象 | 检查方法 |
| --- | --- |
| 健康检查失败 | 对照两端日志中的 `GET /health`。检查网关地址、端口和文字模型状态。单次超时 15 秒，临时故障最多尝试 3 次，间隔 2 秒、4 秒。 |
| HTTP 401 或 403 | 核对密钥及环境变量覆盖情况。认证失败不会重复探测。 |
| HTTP 503 | 检查网关是否处于文字模式，等待模型加载完成。 |
| 推理超时 | 查看 `POST /v1/chat/completions` 的耗时和排队情况。可调整 `LLAMACPP_TIMEOUT_SEC`。超时后不会自动重发推理请求。 |
| 结构化解析失败 | 检查 `metadata.structured.raw` 是否截断。模型应返回包含 topics、decisions、action_items、open_questions、risks 五个数组的对象。 |

若页面显示转写完成并附有 AI 警告，先检查输出目录中的 TXT、SRT 和 JSON。需要补做结构化输出时，可使用[已保存转写的恢复组件](../FunASRNano/text_recovery.py)，无需重新识别音频。

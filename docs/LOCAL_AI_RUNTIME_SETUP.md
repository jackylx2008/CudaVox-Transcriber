# 外部本地 AI 服务

本项目不构建、启动或停止本地 AI 服务。负责 AI 的其他程序会先启动服务，再运行本项目；本项目只作为 OpenAI 兼容 HTTP 客户端连接该服务。

## 配置

模型服务地址、模型名和可选 API Key 仍从项目模型配置读取。输入音频和结果输出位置由 HTML 工作台当次选择，禁止用 YAML 或 env 文件指定输入/输出路径。

```yaml
qwen_text:
  enabled: true
  base_url: ${LLAMACPP_BASE_URL:-http://127.0.0.1:8080/v1}
  model: ${LLAMACPP_MODEL:-local-model}
  api_key: ${LLAMACPP_API_KEY:-}
```

启动应用：

```powershell
python main.py
```

在浏览器工作台选择本地音频文件或文件夹，并选择输出文件夹。音频文件只在本机回环地址提供的页面与 Python 服务之间传输；任务结束后，上传副本和中间文件随临时工作区清理。

## 服务职责

- 外部 AI 管理程序负责模型下载、服务进程、端口、CUDA 和生命周期。
- CudaVox 在使用文本模型前请求服务健康检查，再调用 `/v1/chat/completions`。
- 如果服务不可用，工作流记录错误并跳过可选文本后处理；不会尝试启动 llama-server。
- 退出 CudaVox 不会关闭外部 AI 服务。

## 连接检查

确认外部程序已启动，并且 `base_url` 指向其 OpenAI 兼容 API。配置 API Key 时，本项目会在请求中发送 Bearer token。服务健康检查失败时，先检查外部程序状态、监听地址、端口和密钥配置。

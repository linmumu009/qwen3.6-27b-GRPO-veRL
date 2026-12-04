# API接口文档

## 模型调用信息

| 项目 | 值 |
| --- | --- |
| 魔哈应用实例显示名称 | `logistics-llm-2` |
| HTTPS Base URL | `https://logistics-llm-step120-8npu.my.zspt.myzsjd.com/v1` |
| 请求中的 `model` | `logistics-llm-step120-8npu` |
| 查询模型 | `GET /models` |
| 对话生成 | `POST /chat/completions`，兼容 OpenAI Chat Completions |
| 鉴权 | 请求头 `Authorization: Bearer <8 卡实例 API Key>` |
| 上下文上限 | 128,000 token，包含输入及生成内容 |

## 获取测试 API Key

8 卡外部接口使用实例级 API Key，授权测试人员共用该 Key。魔哈个人访问令牌用于魔哈平台服务。

1. 测试人员向魔哈应用实例 `logistics-llm-2` 的维护人申请测试访问，由维护人通过团队的凭据共享渠道发放 Key。
2. 有实例配置读取权限的维护人可以在魔哈的「基地集群 → 顺丰工作空间 → 应用实例」打开该实例，在「操作 → 编辑 → JSON 编辑模式」的容器环境变量中查看 `VLLM_API_KEY`。查看后退出编辑页。 [打开 8 卡应用实例](http://111.9.119.15:5000/console/rune/tenants/shun-feng/clusters/ji-di-ji-qun/workspaces/ws-qlt98q/application/logistics-llm-step120-8npu)
3. 拿到 Key 后，按下文设置环境变量并运行[查询模型](#查询模型)。收到 HTTP `200` 且模型列表包含 `logistics-llm-step120-8npu`，即表示接口地址和 Key 可用。随后运行[普通对话](#普通对话)验证生成，预期回复 `OK`。

## 设置环境变量

在终端提示时输入发放的实例 Key。以下命令会隐藏输入，并将 Key 保存到当前终端的 `LOGISTICS_API_KEY` 环境变量。

Bash（Linux、macOS 或 Git Bash）

```bash
export LOGISTICS_BASE_URL='https://logistics-llm-step120-8npu.my.zspt.myzsjd.com/v1'
read -r -s -p '8 卡推理 API Key: ' LOGISTICS_API_KEY
printf '\n'
export LOGISTICS_API_KEY
```

PowerShell 7（可直接运行下文的 Python 示例）

```powershell
$env:LOGISTICS_BASE_URL = 'https://logistics-llm-step120-8npu.my.zspt.myzsjd.com/v1'
$env:LOGISTICS_API_KEY = Read-Host '8 卡推理 API Key' -MaskInput
```

## 使用 cURL

在已设置环境变量的 Bash 终端中执行。

### 查询模型

```bash
printf 'header = "Authorization: Bearer %s"\n' "$LOGISTICS_API_KEY" |
  curl --config - --fail-with-body --silent --show-error \
    "$LOGISTICS_BASE_URL/models"
```

返回的 `data` 列表中包含 `id` 为 `logistics-llm-step120-8npu` 的模型。

### 普通对话

```bash
printf 'header = "Authorization: Bearer %s"\n' "$LOGISTICS_API_KEY" |
  curl --config - --fail-with-body --silent --show-error \
    --header 'Content-Type: application/json' \
    --data-binary '{
      "model": "logistics-llm-step120-8npu",
      "messages": [{"role": "user", "content": "请只回复 OK。"}],
      "temperature": 0,
      "max_tokens": 32,
      "chat_template_kwargs": {"enable_thinking": false},
      "stream": false
    }' \
    "$LOGISTICS_BASE_URL/chat/completions"
```

从响应的 `choices[0].message.content` 读取回答。本例关闭思考模式，预期得到 `OK`。

### 流式对话

```bash
printf 'header = "Authorization: Bearer %s"\n' "$LOGISTICS_API_KEY" |
  curl --config - --fail-with-body --silent --show-error --no-buffer \
    --header 'Content-Type: application/json' \
    --header 'Accept: text/event-stream' \
    --data-binary '{
      "model": "logistics-llm-step120-8npu",
      "messages": [{"role": "user", "content": "请只回复 OK。"}],
      "temperature": 0,
      "max_tokens": 32,
      "chat_template_kwargs": {"enable_thinking": false},
      "stream": true
    }' \
    "$LOGISTICS_BASE_URL/chat/completions"
```

按顺序拼接各 SSE `data:` 事件里的 `choices[0].delta.content`，跳过无正文的事件。收到 `data: [DONE]` 时结束读取。外部网关可能会把多个事件一起送达。

## 使用 Python

将下面代码保存为 UTF-8 编码的 `call_logistics.py`，然后在已设置环境变量的终端运行 `python call_logistics.py`。示例只使用 Python 3 标准库，预期输出 `OK`。

```python
import json
import os
from urllib.request import Request, urlopen

base_url = os.environ["LOGISTICS_BASE_URL"].rstrip("/")
api_key = os.environ["LOGISTICS_API_KEY"]
payload = {
    "model": "logistics-llm-step120-8npu",
    "messages": [{"role": "user", "content": "请只回复 OK。"}],
    "temperature": 0,
    "max_tokens": 32,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
request = Request(
    f"{base_url}/chat/completions",
    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    },
    method="POST",
)
with urlopen(request, timeout=120) as response:
    result = json.load(response)

print(result["choices"][0]["message"]["content"])
```

## 常见错误

| 现象 | 检查项 |
| --- | --- |
| `401` | 核对 `Authorization` 请求头是否含 `Bearer` 前缀，确认 Key 来自 8 卡推理实例。 |
| `400` 或 `422` | 查看响应里的具体错误，检查模型名、JSON 字段和上下文预算。输入越长，可生成的 token 越少。 |
| `502`、`503` 或请求超时 | 检查魔哈里推理实例是否就绪。长输出需要为生成预留足够的客户端超时时间。 |

2026-12-04 已通过外部 HTTPS 地址验证模型查询、cURL 普通对话、cURL 流式对话和 Python 普通对话。部署与验收记录见[魔哈 10 号机 8 卡推理部署记录](./moha_step120_worker10_8npu_20261203.md)。

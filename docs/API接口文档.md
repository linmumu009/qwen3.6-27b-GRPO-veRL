# API接口文档

在可访问魔哈内网的环境中调用 `http://10.200.100.2:30750/v1`。模型名填写 `logistics-llm`。

把示例中的 `YOUR_API_KEY` 替换为发给你的 API Key，再把 `messages` 里的内容换成要问的问题。

## cURL

```bash
curl --no-buffer 'http://10.200.100.2:30750/v1/chat/completions' \
  -H 'Authorization: Bearer YOUR_API_KEY' \
  -H 'Content-Type: application/json' \
  --data '{
    "model": "logistics-llm",
    "messages": [{"role": "user", "content": "请只回复 OK。"}],
    "stream": false,
    "max_tokens": 32,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

## Python

使用 Python 3 标准库。两个示例都直接显示接口返回的内容。

```python
import json
from urllib.request import Request, urlopen

api_key = "YOUR_API_KEY"
url = "http://10.200.100.2:30750/v1/chat/completions"

payload = {
    "model": "logistics-llm",
    "messages": [{"role": "user", "content": "请只回复 OK。"}],
    "stream": False,
    "max_tokens": 32,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}
request = Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    },
    method="POST",
)

with urlopen(request, timeout=120) as response:
    for line in response:
        print(line.decode("utf-8"), end="", flush=True)
```

## 请求参数

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `model` | 字符串 | 必填，填写 `logistics-llm`。 |
| `messages` | 数组 | 必填。每条消息包含 `role` 和 `content`，单轮提问的 `role` 填 `user`。 |
| `stream` | 布尔值 | `false` 一次返回 JSON，正文在 `choices[0].message.content`。`true` 返回 SSE，按顺序读取 `choices[0].delta.content`，收到 `data: [DONE]` 后结束。 |
| `max_tokens` | 整数 | 可选，限制本次生成的 token 数。输入和输出合计最多 128,000 token。 |
| `temperature` | 数值 | 可选，调节输出随机性。示例设为 `0`。 |
| `chat_template_kwargs.enable_thinking` | 布尔值 | 可选，示例设为 `false` 关闭思考模式。 |

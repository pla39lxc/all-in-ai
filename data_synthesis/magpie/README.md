# Magpie 核心原理与流程
## 核心原理

- Instruct模型是通过固定的chat template训练的，会区分`user` 和`assistant` 两个不同的角色
- 大模型自回归生成的特性，只提供`user`即将开始的前缀模板，模型会继续补全出一个用户输入
  - 用户输入会被处理成`<|im_start|>user\n你是谁|im_end|>\n`格式进行拼接
  - 拼接`<|im_start|>assistant\n`后则自回归回答用户问题
  - `<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n你是谁|im_end|>\n<|im_start|>assistant\n`
  - 如果不提供用户输入，只拼接用户开始输入的模板`<|im_start|>user\n`，模型会自回归生成用户输入
  - `<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n`
- 把生成的用户输入给模型，让模型生成assistant response，就得到一条完整的指令数据

Instruct模型不是只学到了如何回答问题，还学到了：
- 用户输入一般长什么样
- assistant 回复一般如何接在 user 后面
- 多轮对话里不同角色如何交替出现
模板本身带有很强的结构先验。
## 生成流程

### 单论生成

- 生成instruction
把`user` 的起始模板传给模型，让模型继续生成，此时输出作为一个synthetic instruction。
- 生成 response
把刚才的 instruction 放回完整对话模板，让模型从`assistant` 位置继续生成回答。
### 多轮生成

- 先得到第一轮`user -> assistant`
- 再补一个新的`user` 开始前缀
- 让模型继续生成下一轮用户输入
- 再生成下一轮assistant 回复

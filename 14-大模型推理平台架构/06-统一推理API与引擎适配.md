# 06 同一个聊天接口，换台机器为什么就报错

客服程序发了一条流式请求，明确要求不返回用量统计。连到A机的vLLM，屏幕上已经显示“已收到”，随后程序报数组越界。连到H机的SGLang，同一句话正常结束。开发者把出错前的最后一条数据摘出来，看到`"choices":[]`。两边都说支持OpenAI风格的聊天接口，难道A机少算了一步？

先看下一栏。假如这一条还含有完整的`usage`，它很可能专门报告用量。程序每次都直接取`choices[0]`，就会在这里失败。接下来还得解释，为什么同一份请求只有一台机器返回这条数据。

本章给`help-chat`设计一份可以逐项验收的对外约定，再追到两个引擎的实现。报文、模型名、用量和故障都是合成样本。源码用vLLM v0.35.0和SGLang v1.0.1的Python服务作对照，没有在两台机器上运行这些版本。

## 1 业务调用一个名字，平台要查几件事

客服程序只认`POST /v1/chat/completions`和模型名`help-chat`。第41次发布用r7，第42次准备上r8，第43次又退回r7。调用方不改代码。为实现这一点，把接口路径、允许的输入、默认行为、返回格式、错误和用量规则合在一起，称为这项服务的**接口契约**。负责把约定翻译成具体引擎请求、再把结果翻回来的程序，叫作适配器。

|平台先查什么|本次取值示例|解决哪一类错误|
|---|---|---|
|经认证的调用方有权用什么|客服团队可调用`help-chat`的文本聊天|不能靠换一个内部模型名访问未经授权的模型|
|这次请求锁定了什么|已生效的路由允许走r7，使用r7对应的分词器、模板、停止规则和接口约定|请求在队里等待时，新的发布目标不会悄悄改写旧请求|
|哪份实例能完成本次调用|A机vLLM和H机SGLang各有一个通过验收的同机四卡副本|有地址、端口能连通，还要看这项能力是否通过验证|
|上游实际识别的名字|假设A机配置为`support-r7-a`，H机配置为`support-r7-h`|发往哪边就用哪边登记的服务名，返回给调用方的仍是`help-chat`|

[第1章](01-从单个引擎到统一平台.md)里的两条启动命令分别指定了这两个内部名字。用同一份公开请求调用两边，就能检验适配器能否正确转换。要把实际引擎配置、Pod和启动编号也记在内部请求记录里。单看响应中的`model: help-chat`，分不清这次用了r7还是r8。反过来，`GET /v1/models`即使列出了这个名字，也不能证明这个团队能调用它的所有功能，更不能证明有空闲副本。

### 兼容到哪一步才算可以互换

先拿一份小的验收表。每一格都限定到具体的模型修订、引擎版本和启动配置。下表是假定的验收结果，用来决定可开放的范围。

|调用方想做什么|A机r7|H机r7|本例对外承诺|
|---|---|---|---|
|对文本消息生成一份回答|通过|通过|可以返回一份完整JSON，也可以逐段返回|
|正常结束后核对用量|通过|通过|完整JSON含用量。流式按选项决定是否向客户端展示|
|按指定结构返回JSON|仅一种结构通过|未核验|这版统一接口不开放，不能悄悄降为普通文本|
|让模型发出工具调用|未核验|未核验|不接受`tools`，不能把工具参数当作聊天正文显示|
|把检索文本转成向量|不属于这项服务|不属于这项服务|另走`search-embed`和`POST /v1/embeddings`，按向量维度和顺序验收|

若以后只在A机开放一项新能力，可以用单独的服务约定，或明确按能力限制路由。即使H机闲着，也不能在A机故障时把这类请求转给未经验证的H机。放量前还要按A机单独能承受的流量复核。哪些副本现在可用，按[服务发现与端点更新](05-服务发现与端点更新.md)维护。

## 2 一条请求，哪些字段能原样送过去

先预测下面这条请求会走到哪里。示例省略域名和身份凭据，假定调用方已经通过认证，当前路由允许使用r7。正文特意选得很短，方便后面逐项核对。

```http
POST /v1/chat/completions HTTP/1.1
Content-Type: application/json

{
  "model": "help-chat",
  "messages": [{"role": "user", "content": "请只回复已收到"}],
  "max_completion_tokens": 8,
  "temperature": 0,
  "stream": false
}
```

只凭报文还选不出机器。适配前要让不同副本对这些字段有同一理解。下面是本例采用的文本聊天子集，实际服务可以有别的取值范围。

|按顺序核对|这份接口怎样规定|错例怎么处理|
|---|---|---|
|请求体和模型名|限制请求体大小，解析JSON对象，`model`是授权范围内的公开服务名|拒绝格式错误、未知字段或未经允许的引擎扩展参数|
|`messages`|非空数组，消息必须有角色和字符串正文。可先有一条系统说明，之后按用户、助手轮流排列，以用户结束|图片、工具消息和缺失正文都在转发前指出出错位置|
|`max_completion_tokens`|本例接受1到512的整数，省略时补128。只允许一份答案|不允许新旧上限字段同时传入，拒绝0、负数和字符串。若保留旧名`max_tokens`，只在语义一致时转换|
|`temperature`|本例开放0到1，省略时明确补0，再按已核验的配置传递|数字0是有效输入，不能用“值为假就取默认值”的写法覆盖它|
|`stream`和`stream_options`|前者是布尔值，省略取假。仅流式可传后者，本例只开放布尔值`include_usage`，默认假|非流式携带流式选项，或把`false`写成字符串，都返回参数错误|

再核一次模型实际会读到的长度。假设r7把这条合成对话连同角色标记和生成提示转成24个输入词元，允许的上下文为8192。本例按请求上限检查，24＋8＝32，能放下。换成8185个输入词元，8185＋8＝8193，超出1个位置。即使模型最后只会答3个词元，接单前也不能保证。除非对外另有约定，这里要报告超长。

### 适配器实际改了哪些字段

假设本次选中了H机。下面是发往已核验的SGLang聊天端点的JSON正文。沿用同一条聊天路径，调用方的身份凭据不透传给模型进程。

```json
{
  "model": "support-r7-h",
  "messages": [{"role": "user", "content": "请只回复已收到"}],
  "max_completion_tokens": 8,
  "temperature": 0,
  "stream": false,
  "n": 1
}
```

这次改了模型名，明确只取一份答案。换成A机就用`support-r7-a`。两边聊天入口都接收结构化消息，所以保留`messages`。平台可以用同一套模板预估长度，但别把渲染后的整段对话再塞回用户正文。引擎会再加一层角色标记。先用合成样本比对最终输入编号，再看长度与响应。

这两版的请求实现都能读`max_completion_tokens`，可对照[vLLM的参数选择](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/protocol.py#L716-L725)和[SGLang的参数选择](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/entrypoints/openai/protocol.py#L1340-L1367)。若接入另一种只认旧字段的服务，要单测停止词、长度截断和推理词元是否计入上限。[Chat Completions的上限定义](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)包含推理词元，不能向业务承诺一定得到8个可见文字。

省略参数也会产生行为。[vLLM的服务说明](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/)提到模型仓库的`generation_config.json`可能覆盖部分默认值。即便都传了温度0，还应核对有效停止条件、模板和其余采样配置。跨硬件、跨引擎的数值差异也可能改变选词。接口验收和答案质量验收要分别做。

## 3 一次返回，怎样知道拿到的是完整回答

假设引擎返回了正常结束的一份回答。适配器先核对上游身份、响应结构和结束原因，把上游名称换回公开名，把上游响应编号关联到对外编号，再返回下面的结果。时间字段是示例中的Unix秒数。

```json
{
  "id": "chatcmpl-demo1",
  "object": "chat.completion",
  "created": 1800000000,
  "model": "help-chat",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "已收到"},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 24, "completion_tokens": 3, "total_tokens": 27}
}
```

|这份响应回答了什么|本例证据|只改这一项会怎样|
|---|---|---|
|回答在哪里|唯一一项的`index`为0，正文在`message.content`|若整份非流式响应的`choices`为空，就缺了约定的回答|
|为什么停止|`stop`表示自然结束或命中约定的停止条件|若是`length`，协议可以正常结束，但内容可能被截断。保留原原因让业务判断|
|实际用了多少|输入24，输出3，合计27|8是输出上限，把它当实际输出就多算了5个|

这里的3取自题设中的引擎计数。文字恰好也是三个汉字，换一套分词器可能得到别的数字。即便`stop`、用量和格式都正常，如果用户要求回复“已收到”却拿到“已拒绝”，依然没有完成任务。

## 4 逐段返回，为什么结束原因后面还有数据

第二次请求保留消息、模型、温度和上限，只改为下面的流式选项。预测客户端要读到哪一项，才能同时确认正文、用量和流结束。

```json
{
  "stream": true,
  "stream_options": {"include_usage": true}
}
```

HTTP成功响应的内容类型为`text/event-stream`。服务端发送事件，简称SSE。按[事件流格式](https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation)，要读到空行再交付一个完整事件。下面每行`data:`之后都有一个空行，最后一项也一样。每次网络读取可能只拿到半行，也可能一次拿到好几项。

```text
data: {"id":"chatcmpl-demo2","object":"chat.completion.chunk","created":1800000001,"model":"help-chat","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-demo2","object":"chat.completion.chunk","created":1800000001,"model":"help-chat","choices":[{"index":0,"delta":{"content":"已"},"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-demo2","object":"chat.completion.chunk","created":1800000001,"model":"help-chat","choices":[{"index":0,"delta":{"content":"收到"},"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-demo2","object":"chat.completion.chunk","created":1800000001,"model":"help-chat","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null}

data: {"id":"chatcmpl-demo2","object":"chat.completion.chunk","created":1800000001,"model":"help-chat","choices":[],"usage":{"prompt_tokens":24,"completion_tokens":3,"total_tokens":27}}

data: [DONE]

```

|第几项|解析后该做什么|漏掉会怎样|
|---|---|---|
|1|记录助手角色，尚无正文|误把角色当首段文字，会低估等待时间|
|2、3|按`index`拼接`delta.content`，得到“已收到”|取最后一段只剩“收到”。两段文字也不能当作两个输出词元|
|4|记下这份答案以`stop`结束，继续读|立刻关连接会漏掉最终用量|
|5|先读`usage`，允许`choices`为空|无条件访问第一项就会重现开头的数组越界|
|6|识别`[DONE]`并核对之前是否出现错误、有没有结束原因和约定的用量|直接当JSON解析会报错。只看这个标志又可能把失败算成成功|

第五项是[请求流式用量时约定的附加事件](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)。实际引擎可以把最后一段正文和结束原因放在同一项，或额外附加统计。适配器按字段解析，依次处理数据、结束和错误，不能写死第几项。上游若给了未知扩展，先根据已验证的规则识别，绝不能把调试数据或隐藏推理内容拼进正文。

## 5 同一个false，为什么有一边仍在报用量

现在把`include_usage`改成`false`，先看**未经过平台转换**的两条上游路径。假设A机开启强制包含用量，H机开启默认包含用量。两个开关的名字只差“强制”和“默认”，行为却不同。

|请求里的用量选项|A机vLLM v0.35.0，开启强制包含|H机SGLang v1.0.1，开启默认包含|
|---|---|---|
|未传|包含|包含|
|显式传真|包含|包含|
|显式传假|仍包含|不包含|

顺着两处同名函数`should_include_usage`读。[vLLM的实现](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/serve/utils/api_utils.py#L273-L285)先检查强制开关，命中就同时开启最终用量与持续统计。[SGLang的实现](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/entrypoints/openai/utils.py#L269-L287)先分辨请求是否明确给值，只有没给时才沿用服务默认值。于是开头那次若直接透传假值，A机多回一条空数组的用量事件，H机没有。实际排查时还要先核实部署版本、开关和线上报文。

这套平台分开两个决定。**内部计量要不要拿**，本例两边都显式请求最终用量。**客户端要不要看**，按调用方选项决定。未请求展示时不向外发专门的用量事件，也不向外透传持续统计。请求展示时，把确认过的最终汇总发一次，再发正常结束标志。

再试一笔账。若上游依次上报累计输出1、3，最后又汇总3，实际输出是3。加成1＋3＋3＝7会多计4个。若报文只带累计统计，须先弄清统计范围和最终确认条件。每个尝试保留来源、输入、输出、是否最终确认和结束状态。重复送达的同一条汇总只核对一次。租户最终如何结算，另按[重试与幂等结算](../13-AI推理网关与流量治理/06-超时重试与幂等结算.md)处理。

## 6 什么时候还能返回错误码

先看客户端是否已经收到最终响应头。如果平台还没有发出成功响应，可以根据原因选择HTTP状态码。下表是本例的映射，参考[HTTP状态码语义](https://www.rfc-editor.org/rfc/rfc9110.html#section-15)和[429的定义](https://www.rfc-editor.org/rfc/rfc6585.html#section-4)。机器可读的错误名称由这套平台约定。

|发生了什么|对外状态和错误名|应保留的判断依据|
|---|---|---|
|向这版服务传了`tools`，或输入超长|400，`unsupported_parameter`或`context_length_exceeded`|具体字段、已公开的上限和本次长度|
|缺少有效身份，或身份有效但无权调用|401，`invalid_authentication`或403，`permission_denied`|认证与授权分别检查，401按协议带认证质询|
|调用方指定的公开模型不存在|404，`model_not_found`|查公开目录，避免把内部路径暴露出去|
|当前调用方超出速率额度|429，`rate_limit_exceeded`|记录受限的是谁，能给出合理等待时间时再给重试提示|
|上游返回了无法解析的成功报文|502，`invalid_upstream_response`|保存尝试编号、上游版本、异常字段和结构核对结果|
|服务存在，暂时没有可接单的合格副本|503，`service_unavailable`|查排空、发布许可和能力筛选结果|
|等待上游响应超过期限|504，`upstream_timeout`|定位超时发生在哪一次尝试，继续核对上游是否已停算|

例如调用方传了`tools`。下面这个400在转发前就能返回，调用方能据此修改请求。

```json
{
  "error": {
    "type": "invalid_request_error",
    "code": "unsupported_parameter",
    "param": "tools",
    "message": "help-chat当前仅支持文本对话，请移除tools。"
  }
}
```

再换一个条件。平台认得`help-chat`，却把它译成了不存在的内部名字，上游返回404。此时让客户更改公开名没有用。应按平台映射配置错误处理，例如返回500和内部错误编号，查映射与实例配置。错误正文不带模型存储位置、上游地址、凭据和调用方原文。

### 已经发出HTTP 200以后

假设用户只读到了“已”，上游随后报错。此时无法把已发的200改成502。本例与客户端约定，若仍能写出事件，就发一条可识别的错误并中止，客户端保留已收文字，明确显示回答中断。若连接已经断开，客户端也要把缺少正常结束的流判为中断。不能补一个假的`stop`，也不能另起一次生成接在“已”后面。

核对[vLLM序列化流式响应](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/serving.py#L501-L520)和[SGLang流式异常处理](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/entrypoints/openai/serving_chat.py#L3496-L3521)，某些错误路径在发出错误后仍会写`[DONE]`。适配器必须记住前面出现过错误。最后一个标志只能告诉你流到了末尾，不能擦除失败记录。

## 7 纸上实验与面试追问

重放第4节。每次都请求展示用量，前两段正文相同，除表中给出的信息外没有其他计量凭据。先分别填“回答是否按约定收完”和“实际用量能否确认”，再核对答案。

|只改变结尾|交付判断|本次用量|
|---|---|---|
|读完`stop`、最终用量和`[DONE]`|完整结束|24＋3＝27|
|刚读到`stop`就断线|知道模型的停止原因，响应仍不完整|缺最终用量，待核。不能填0或把上限8当成实际输出|
|最终用量已收到，`[DONE]`前断线|流中断|有可信最终汇总，仍可记录27|
|上游只在正文后发出错误再发`[DONE]`|失败，不能当成正常结束|没有最终用量，待核|

**再改一次**　保留全部上游事件，只把客户端的`include_usage`设为假。按第5节的转换规则，客户端会读到几项？平台记录多少？

客户端读到角色、两段正文、停止原因和结束标志，共5项。平台仍从上游拿到27个词元的汇总。若实际引擎合并了正文与停止原因，事件数还会变化，交付和计量的结论保持不变。

**面试追问　新版引擎能正确回答一道题，可以直接替换吗？**

先用同一组已授权的合成输入，逐项比较两边的有效参数、最终输入编号、停止原因、流式和非流式结果、错误类型及用量。加上恰好达到长度上限和超出1个位置、显式假值与省略、错误后仍有结束标志、断线后用量缺失这几组反例。只对通过核验的服务、修订和运行配置开放路由。要扩大流量，还需要独立的质量和容量结果。

[下一章　弹性伸缩与冷启动](07-弹性伸缩与冷启动.md)

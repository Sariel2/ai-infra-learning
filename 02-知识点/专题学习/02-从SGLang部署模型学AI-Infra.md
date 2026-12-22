# 专题02｜从SGLang部署一个模型，读懂它和vLLM的区别

客服系统有一份很长的退货说明。第一位顾客问“签收后几天能退”，第二位问“退货运费谁出”。两次都把说明放在问题前面。第一位等了100毫秒就看到第一段回答，第二位却等了145毫秒。你查到第二次还复用了大半段输入。

**既然少算了，为什么更慢？换成vLLM就能解决吗？** 这节课先用SGLang跑通一条请求，再让两个引擎处理同一组输入。上面的时间是练习数据。读到第04节，你能把多等的45毫秒算清楚。读到第08节，你能说清楚两台八卡机器该怎样测、什么证据才值得换引擎。

下载课程后[打开交互导图和随堂练习](../../从SGLang部署模型学AI-Infra.html) · [回到学习指南](../转岗指南/README.md) · [补读专题01的流式验收](01-从vLLM部署模型学AI-Infra.md)

## 从哪一节开始

先修只需要会发一次流式请求，能找到第一段文字和结束标志。专题选修，难度从入门到进阶，约160分钟。没有GPU也能先做第03到08节的纸面题和交互练习。以下命令只供已有模型和独立测试环境使用。两台服务器的显存规格、互连和吞吐都要现场核对。

```mermaid
mindmap
  root((同一份材料问两次))
    先跑通
      01 单卡启动
        确认两边读到同一个模型
      02 跟着请求走
        找出谁在排队和谁在算
    找到差异
      03 改一个编号
        观察树分叉与整块命中
      04 插入长请求
        算清首段多等的时间
    比较代价
      05 算显存
        看谁还在引用共享内容
      06 重新计分
        数按时完成的有效回答
    回到两台八卡
      07 决定副本去向
        比较排队与重算的代价
      08 做选择
        确认切回旧池还能接得住
```

|你现在要解决什么|读哪几节|完成标志|
|---|---|---|
|第一次进服务进程|01、02，共40分钟|画得出请求在哪儿变成编号，又在哪儿变回文字|
|命中了还慢，想查原因|03、04，共45分钟|算得出能省几个位置、排队多久会抵消收益|
|准备调参或做评测|05、06，共40分钟|能用同一批请求说明显存和按时完成数怎样变化|
|准备给两台机器分工|07、08，共35分钟|带着一张分机型的对照表和回退条件去评审|

## 01 先让SGLang回答一句，再换同一张卡跑vLLM

第一轮只借一张已分配的A100。把模型固定为[Qwen2.5-0.5B-Instruct的同一份配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json)。模型小，便于先验证服务和缓存。它不能代表几十B参数的模型会跑多快。之后在一张H200上完整重做一遍。

先按[共用课的环境自检](../../03-经典框架与实战/README.md)确认当前进程只看得到分给它的那张卡，模型、分词器和模板已经在本地。两套环境分开，用各自的`serve --help`检查选项。本课用[SGLang 1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)和[vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)的Python前端路径做对照。

按[SGLang 1.0的升级说明](https://www.lmsys.org/blog/2026-12-04-sglang-v1/)，NVIDIA上的PyPI版需要支持CUDA 13的驱动和系统CUDA Toolkit 13.0或以上。使用该版本官方容器时，主机侧的CUDA要求主要落在驱动。`nvidia-smi`显示的CUDA版本不能单独证明系统装了对应工具包。先确认环境，再启动SGLang。

```bash
REV=7ae557604adf67be50417f59c2c2f167def9a775
HF_HUB_OFFLINE=1 sglang serve --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --revision "$REV" --host 127.0.0.1 --port 30000 \
  --dtype bfloat16 --context-length 4096 --enable-metrics
```

读启动日志，看实际加载的修订、权重精度、注意力后端、KV缓存精度、每页位置数、可用词元容量和预热是否结束。权重加载完，服务还可能在编译算子或准备图回放。另开终端，在同一台机器上做下面两次请求。第一次核对名称，第二次检查服务能否读懂一段明确的说明。

```bash
PORT=30000
curl --noproxy 127.0.0.1 -fsS --max-time 15 "http://127.0.0.1:$PORT/v1/models"
curl --noproxy 127.0.0.1 -sS -i -N --max-time 60 \
  "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"练习规则规定签收后七天内能退。只回答几天。"}],"temperature":0,"max_tokens":48,"stream":true,"stream_options":{"include_usage":true}}'
```

看到“七天”或等价答案后继续看流尾。把内容正确、正常停止、收到`[DONE]`分别打勾。只返回角色信息时还没看到答案。若只看到模型名却没有回答，先保留错误正文，检查请求里的模型名和对话模板，再去看GPU。判读细节回[专题01第02节](01-从vLLM部署模型学AI-Infra.md)。

记好结果，结束自己这次启动的测试进程，确认显存已释放。换到vLLM环境运行下列命令。把上面请求里的`PORT=30000`改成`PORT=8000`，其余输入不动。两套引擎轮流使用同一张卡，避免另一套的权重和缓存挤占空间。

```bash
REV=7ae557604adf67be50417f59c2c2f167def9a775
HF_HUB_OFFLINE=1 VLLM_USE_RUST_FRONTEND=0 vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --revision "$REV" --tokenizer-revision "$REV" --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 4096 \
  --enable-prefix-caching --enable-prompt-tokens-details
```

|部署时问什么|SGLang|vLLM|怎样核对|
|---|---|---|---|
|谁在接请求|`sglang serve --model-path`|`vllm serve`后接模型名|核对端口、模型列表和真实回答|
|一条请求最多多长|`--context-length`|`--max-model-len`|模板也占位置。输入4000时，4096只剩96个位置|
|怎样证明复用过|本课查原生返回的`meta_info`|开启前缀缓存和输入用量明细|第03节用完全可控的编号检查|
|怎样做关闭复用的对照|增加`--disable-radix-cache`|把启用项替换为`--no-enable-prefix-caching`|新建独立测试实例，仅改此项，核实实际后端和日志|
|以后想给一份模型两张卡|`--tp-size 2`|`--tensor-parallel-size 2`|先做第07节的整除和通信检查|

**第一次验收的陷阱**　两边`prompt_tokens`都是36，只能说明长度相同。比如把“七天”换成“三天”，长度可能一样，意思已经变了。对齐模板版本、特殊词元与分词结果，再谈缓存。完整参数见[SGLang启动参数](https://docs.sglang.io/docs/advanced_features/server_arguments)和[vLLM服务参数](https://docs.vllm.ai/en/v0.35.0/cli/serve/)。换版本时以当前帮助和生效日志为准。

## 02 从聊天窗口跟到GPU，再跟回来

![SGLang 1.0的路由、前端、运行时与算子](https://www.lmsys.org/images/blog/sglang-v1/serving-stack.png)

图1 · SGLang 1.0的路由、前端、运行时与算子　[看原图](https://www.lmsys.org/images/blog/sglang-v1/serving-stack.png)

[SGLang 1.0架构说明](https://www.lmsys.org/blog/2026-12-04-sglang-v1/)。先看左侧第三行的调度器与缓存，再向下看真正执行计算的算子。上方的路由器决定发给哪个副本。图中标为实验性的Rust前端默认关闭，第01节直连Python服务。

请把“退货运费谁出”当作一条有编号的后台任务。浏览器等的是文字。模型接收的是一串整数，每个整数表示一个词元，也叫token。中间至少要过三关。先把消息变成编号，再等调度器分给它计算机会，最后把生成的编号拼回文字。

```mermaid
mindmap
  root((一条消息经过哪些地方))
    进入服务
      SGLang
        TokenizerManager准备输入
      vLLM
        对话处理器交给AsyncLLM
    等待执行
      SGLang
        Scheduler组织批次交给工作进程
      vLLM
        EngineCore按本轮预算派工
    回到客户端
      服务器
        采样产生编号再还原文字
      客户端
        记录首段和结束事件
```

|要找的事实|SGLang从哪里读|vLLM从哪里读|
|---|---|---|
|消息变成了哪些输入|[对话转换](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/openai/serving_chat.py#L1210-L1245)后到[TokenizerManager](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L1072-L1088)|[对话处理](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/openai/chat_completion/serving.py#L290-L333)后由[AsyncLLM提交](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/async_llm.py#L594-L612)|
|本轮轮到谁|[调度循环](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler.py#L2190-L2248)取请求、选批、执行、处理结果|[EngineCore.step](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/core.py#L710-L740)调用调度器，执行后更新状态|
|谁真正运行模型|[工作进程前向和采样](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tp_worker.py#L680-L774)|[GPU Worker](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu_worker.py#L1518-L1562)交给模型执行器|
|为什么有编号还没见字|[反分词](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/detokenizer_manager.py#L406-L440)处理后按请求返回|[请求输出队列](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/async_llm.py#L801-L839)把结果交回对话前端|

**跟一次实际计算。** 假设输入有513个位置，其中512个有可用的KV。KV是注意力层之前为每个位置算好的键和值。最后一个位置仍要通过各层。它算出自己的查询向量，从前面缓存的键里判断要关注谁，再把相应的值合起来。最后一层给出下一个词元的分数，采样选出一个编号。只要还要继续写，下一轮就要把新编号再送进去。

这解释了两件事。省掉前512个位置的重复计算，最后一个位置仍要读历史。输出很长时，后面一轮轮生成的时间也还在。想看小矩阵怎样相乘，直接读[跟着一个词元算完一层](../K05-跟着一个词元算完一层.md)。想看编号到可见文字的边界，读[首个输出去哪了](../K07-首个输出去哪了.md)。

![SGLang调度线程和GPU交错处理相邻批次](https://www.lmsys.org/images/blog/sglang_v0_4/scheduler.jpg)

图2 · SGLang调度线程和GPU交错处理相邻批次　[看原图](https://www.lmsys.org/images/blog/sglang_v0_4/scheduler.jpg)

[SGLang作者的调度原图](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)。沿黄色的第二批计算向上看，CPU同时在处理第一批结果和准备后面的工作。依赖上一轮输出的计算仍须等到数据就绪。图讲的是重叠方式，不能据此给两个版本排速度名次。

顺着图想一个反例。第一批已经算完，CPU却忙着准备下一批，文字来不及发出去。此时只看GPU计算时间会漏掉等待。SGLang可以沿`event_loop_overlap`读结果队列，vLLM也有异步调度和批队列。上表刻意选了便于入门的路径。排查时要核对运行分支，详细调用链分别见[SGLang实战第二步](../../03-经典框架与实战/SGLang/README.md)和[vLLM实战第一步](../../03-经典框架与实战/vLLM/README.md)。

## 03 把问题往前移一个位置，缓存会少命中多少

![同一组例子和不同问题怎样共享开头](https://www.lmsys.org/images/blog/sglang/sharing_wide.jpg)

图3 · 同一组例子和不同问题怎样共享开头　[看原图](https://www.lmsys.org/images/blog/sglang/sharing_wide.jpg)

[SGLang作者列出的四种共享方式](https://www.lmsys.org/blog/2024-01-17-sglang/)。看左上角的蓝色例子和绿色问题。把蓝色换成退货说明，绿色换成顾客各自的问题，就得到了本课的请求。再看左下角，多轮聊天多出来的历史也可能进入下一轮的共同开头。

**先分清存放和查找。** 大段KV放在显存里。引擎要先找出哪些位置已经算过，再让注意力算子读到对应的显存位置。分页管的是第二件事。RadixAttention里的基数树和vLLM自动前缀缓存的块哈希，主要在回答第一件事。两边都可以分页，也都可以跨请求复用。拿RadixAttention直接和PagedAttention比命中率，会把两个问题混在一起。

![SGLang基数树怎样在共同开头处分叉并淘汰叶子](https://www.lmsys.org/images/blog/sglang/radix_attn.jpg)

图4 · SGLang基数树怎样在共同开头处分叉并淘汰叶子　[看原图](https://www.lmsys.org/images/blog/sglang/radix_attn.jpg)

[RadixAttention原图](https://www.lmsys.org/blog/2024-01-17-sglang/)。从第3格看到第4格，两段对话共享系统提示，用户开口时分叉。第5格橙色虚线表示一个旧分支被回收。只要还有人在读公共开头，它就有继续保留的理由。

**SGLang怎样找。** 想象先写好一串编号`10 20 30 40`，树可以把这一整段压在一条边上。第二次来了`10 20 30 90`，匹配到30时分叉。页长为1时，共同的三个位置仍指向原来的KV，树只需要把路分开。实际还要核对[共享范围和页对齐](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/mem_cache/radix_cache.py#L369-L407)，再看[分裂发生在哪一步](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/mem_cache/radix_cache.py#L658-L682)。这里读的是Python的RadixCache路径。

![vLLM块表里已分配的块与可再分配的块](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/assets/design/prefix_caching/example-time-5.png)

图5 · vLLM块表里已分配的块与可再分配的块　[看原图](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/assets/design/prefix_caching/example-time-5.png)

[vLLM自动前缀缓存原图](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/prefix_caching.md)。找上排的0、1号块，再看空闲队列中的2、3号块。可重新分配的块还可能带着旧标识，下一次分配前仍有机会被找到。图中一块画了4个字母，下面另设每块16个位置。

**vLLM怎样找。** 本课的普通全注意力路径把前一块的标识、本块编号以及必要的隔离信息一起算成查找用的键。第一块不一样，即使第二块碰巧一模一样，第二块携带的历史也变了。按块查到连续的已计算前缀，后面的请求就可以引用这些物理块。块表负责把逻辑顺序对到显存，详见[缓存分块课](../K06-把缓存分成小块.md)。

### 先猜再测，别让聊天模板替你改题

每组先送一条旧请求，等它结束后再送新请求。新旧各有相同的前缀和一个不同的末尾编号。假设同实例、同模型、同隔离范围、没有驱逐。以SGLang页长1和vLLM有效命中粒度16为教学假设，再补一列SGLang页长16作检验。

|相同的开头|SGLang页长1|vLLM块长16|SGLang页长16|为什么|
|---|---|---|---|---|
|31个位置|31|16|16|第二段只凑到15个|
|32个位置|32|32|32|第二段刚好凑满|
|33个位置|33|32|32|第三段只多了1个|
|第一个编号就不同|0|0|0|后面的材料再长也接不上原历史|

表里的“块长16”专指复用时按16个位置对齐。vLLM这个版本的[命中粒度定义](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/cache.py#L350-L364)区分了块哈希粒度与实际命中对齐，有些路径允许更细的部分命中。不能只读启动参数`--block-size`就断定能复用多少。

从31变成32，块长16的两列都多命中16个位置。**差别来自对齐粒度。** 这组数没有测量树和哈希的查找耗时。再换一道题，两次都是完全一样的32个编号，没有额外后缀。普通生成要重新取得末位分数，[SGLang先限制可匹配长度](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/schedule_batch.py#L1215-L1224)，[vLLM也给最后一个位置留空间](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_manager.py#L339-L355)。按本题假设，上限先变31，再分别对齐到31、16、16。

下面的脚本分别在两个测试时段运行。SGLang用`ENGINE=sglang`，vLLM只把首行的`ENGINE=sglang`改成`ENGINE=vllm`。每组开头不同，避免上一组替下一组预热。使用保存好配置的新实例，每套只跑一次。手写编号只验证缓存，不考核文字质量。

```bash
ENGINE=sglang python3 -B - <<'PY'
import json, os, urllib.request as http
engine = os.environ["ENGINE"]
assert engine in ("sglang", "vllm")
sg = engine == "sglang"
url = "http://127.0.0.1:" + ("30000/generate" if sg else "8000/v1/completions")
client = http.build_opener(http.ProxyHandler({}))
for n in (31, 32, 33):
    prefix = [1000 + n] + [200] * (n - 1)
    for label, ids in (("old", prefix + [501]), ("new", prefix + [502]),
                       ("control", [2000 + n] + prefix[1:] + [502])):
        if sg:
            data = dict(input_ids=ids, stream=False,
                        sampling_params=dict(temperature=0, max_new_tokens=1))
        else:
            data = dict(model="Qwen/Qwen2.5-0.5B-Instruct", prompt=ids, add_special_tokens=False,
                        temperature=0, max_tokens=1, stream=False)
        req = http.Request(url, json.dumps(data).encode(),
                           {"Content-Type": "application/json"})
        with client.open(req, timeout=60) as resp:
            obj = json.load(resp)
        usage = obj["meta_info" if sg else "usage"]
        details = usage if sg else usage.get("prompt_tokens_details") or {}
        assert usage["prompt_tokens"] == len(ids), "check template or special tokens"
        print(engine, n, label, len(ids), details.get("cached_tokens"))
PY
```

`old`先留下历史，`new`只换末尾，`control`改第一个编号。看[SGLang原生结果](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L2916-L2923)与[vLLM单条补全的输入明细](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/openai/completion/serving.py#L812-L827)。输出`None`表示缺少读数，不能填0。若对照也命中，先核查是否重跑、是否确实发给同一空闲实例。若两套都命中32却耗时不同，继续查调度。这里两个接口不同，不能拿这段脚本比端到端速度。

## 04 八个人正在等下一个字，这时来了一份长文

把调度器想成负责决定“下一轮送什么给GPU”的那段程序。八条短回答已经开始，一条新来的长文还有600个输入位置没读。长文要一次读完才轮到短答吗？把长文切开对谁有好处？

```mermaid
mindmap
  root((下一轮GPU处理什么))
    先看请求
      已经开始回答
        等下一个位置的计算机会
      新来的长文
        先减掉可以复用的开头
    再看本轮
      SGLang
        能否组成预填充批次
      vLLM
        运行中请求用完还剩多少预算
    最后看人
      等第一段的人
        关心还要排多久
      已经看到字的人
        关心下一段会不会停太久
```

**先读SGLang。** [普通选批路径](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler.py#L4395-L4440)会看是否暂缓预填充。若能组出新批次，就有机会先读一段新输入。否则可以继续处理运行中的解码。假设这次能接纳长文，分块上限128，其他预算足够，本轮先读128，还剩472。单独预填充这一轮，八条短答没有推进。开启[混合分块](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler.py#L4963-L4985)后，还要满足输入类型、显存等条件，短答才可能和长文一起跑。CPU和GPU的重叠与同一批里混合两种工作，是两件不同的事。

**再读vLLM。** 在V1的[运行中请求循环](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L813-L854)里，先给已经在跑的请求安排工作。假设本轮有效预算是128，每条短答只需推进一个位置，没有其他限制。八条用去8，[等待中的长文](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L1365-L1424)还能得到120。它还剩480个位置。运行中的请求也可能是没读完的长文，下一轮不能再把“运行中”直接等同于“短答”。

|简化的一轮|短答共推进|长文读入|长文还剩|下一步看什么|
|---|---|---|---|---|
|SGLang这轮选到独立预填充批次|0|128|472|短答的可见文字间隔是否变长|
|SGLang这轮暂缓预填充，只跑解码|8|0|600|长文等了几轮才开始读|
|vLLM在上述假设下分配128个位置|8|120|480|长文能否持续拿到剩余预算|

**这三行不能用来比速度。** 前两行的128是给长文的分块上限，第三行的128是整轮预算。读128个相邻位置和给128条不同的历史各续一个位置，访存和计算量相差很大。改变上限后，看同一批短答的停顿和同一批长文的首段，才能知道谁受益。接着读[连续批处理与分块预填充](../K08-连续批处理与分块预填充.md)。

### 两组名字很像的参数，怎么用才不误伤

|想改的行为|SGLang|vLLM|先查的风险|
|---|---|---|---|
|让长文少占一次计算|`--chunked-prefill-size`，另查`--max-prefill-tokens`|`--max-num-batched-tokens`，核对实际调度上限|设得太小，长文要更多轮才能读完|
|减少同时在跑的请求|`--max-running-requests`|`--max-num-seqs`|队列可能变长。请求与序列在多输出时也未必一一对应|
|优先利用已有前缀|比较`--schedule-policy fcfs`和`lpm`|保留自动前缀缓存，另看`--scheduling-policy`|缓存开关不负责把长前缀请求排到队首|
|优先服务着急的请求|开启`--enable-priority-scheduling`后默认大值优先，方向可改|`priority`策略下小值优先|直接照搬数字可能让优先级倒置|

SGLang的`fcfs`按到达次序考虑请求，`lpm`会考虑哪个请求匹配得更长。[策略代码](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/schedule_policy.py#L237-L334)里还有窗口与回退条件。优先让相似材料进来，可能让少见的问题一直等。把请求分成常见材料、罕见材料两组，分别看最慢的那批。参数以[SGLang调度定义](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/arg_groups/fields/schedule.py#L27-L131)、[vLLM调度配置](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/scheduler.py#L196-L211)和[实际预算取值](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L148-L161)为准。调度器之外还可能有[网关排队](../../13-AI推理网关与流量治理/03-公平排队与长短请求.md)。

### 回到那多出来的45毫秒

把两位顾客各自的记录按请求串起来。为了手算，把首段前的时间切成三个互不重叠的区间。这里给的是假设已经拿到的逐请求记录。

|请求|入队到第一次获调度|第一次获调度到首个编号|其余时间合计|客户端首段|
|---|---|---|---|---|
|第一次，未命中|10毫秒|75毫秒|15毫秒|100毫秒|
|第二次，命中|110毫秒|20毫秒|15毫秒|145毫秒|
|只把第二次排队恢复到10毫秒|10毫秒|20毫秒|15毫秒|45毫秒|

第二次从第一次获调度到拿到编号少花55毫秒，却多排了100毫秒。合起来多等45毫秒。**本题能定位到排队，仍然不知道是谁把队列压长了。** 下一步固定路由和前缀，单独撤掉合成的长请求，再看短答的等待是否恢复。中间区间还可能包括多轮调度，不能把它全记成GPU执行时间。

要是手里只有五分钟的队列平均值，就不能把它填进第二位顾客那一行。用同一请求的事件和各端自身计时对齐，不把不同机器未经校准的时间戳相减。具体办法见[五种工具的逐请求对账](../../12-AI-Infra-Benchmark与性能评测实战/15-五种工具的逐请求对账.md)。

## 05 客人已经走了，为什么显存还没降

先看两条请求都在生成时的一个瞬间。每条已有576个位置写入KV，前512个位置完全相同，后64个各自不同。单卡、全注意力、BF16的KV，本模型每个位置12KiB。推导见[专题01第04节](01-从vLLM部署模型学AI-Infra.md)。假设无页尾浪费且公共段确实只分配一次。

|时刻|必须保留的位置|对应KV|哪些空间能再给别人用|
|---|---|---|---|
|完全分开存|576 × 2 = 1152|13.5MiB|两个请求都在用|
|两条共享开头|512 + 64 + 64 = 640|7.5MiB|共享节省6MiB|
|第一条结束，第二条继续|512 + 64 = 576|6.75MiB|第一条独有的64个位置，即0.75MiB，可进入回收范围|
|两条都结束，无其他引用|0|0MiB必须保留|引擎仍可留着旧内容，等下次命中或再分配|

注意表头里的“必须”。一个进程可以向GPU申请一大片空间，再在内部把小块借给不同请求。请求结束时，小块先还给引擎。下一条请求能用这片空间，即使`nvidia-smi`显示的进程显存几乎没动。要判断泄漏，得在反复取消、排空后观察可用容量和活跃引用能否恢复。

```mermaid
mindmap
  root((同一片KV还能不能给别人用))
    活动中
      SGLang
        正在使用的树路径有引用保护
      vLLM
        仍有请求引用的物理块不能覆盖
    请求结束
      可再次命中
        仍保有内容和有效索引
      容量吃紧
        选择可回收项腾出位置
    容量仍不够
      等待增加
        新请求拿不到所需空间
      已运行的也受影响
        检查退回或抢占和重复计算
```

SGLang沿[树上的引用和淘汰逻辑](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/mem_cache/radix_cache.py#L559-L626)检查哪些叶子可移走。vLLM按[缓存块和空闲队列](https://docs.vllm.ai/en/v0.35.0/design/prefix_caching/)追踪引用与重新分配。翻回图5，尝试解释一个空闲块为何还能有标识。再读[缓存复用与回收](../K06-缓存复用与回收.md)的反例。

|观察到的症状|SGLang先查|vLLM先查|先做的小实验|
|---|---|---|---|
|刚加载就放不下|权重、静态空间、图回放预留|权重、启动分析和缓存预算|同一环境先查实际剩余显存，再查初始化失败位置|
|长问答混在一起才卡|可用和可回收位置、解码退回记录|KV占用、抢占与重算记录|只降低在跑数量上限，看退回是否减少，同时记排队|
|人已断开仍占着容量|取消是否到达调度器，树路径是否解锁|请求是否结束，块引用是否释放|只取消一条合成请求，观察排空后容量能否恢复|

SGLang的`--mem-fraction-static`为权重、KV等静态部分留空间。vLLM的`--gpu-memory-utilization`限制当前实例使用的显存预算，权重、运行开销等还要从里面扣。两边都填0.85不能保证KV一样大。增加静态占比还可能挤压运行时的临时空间。按启动日志记录**可用KV位置数和剩余安全空间**，比较默认配置与限制到相近容量的结果时分开报告。取消过程见[流式背压与取消回收](../../13-AI推理网关与流量治理/05-流式背压与取消回收.md)。

## 06 两个引擎怎样比，才能决定改哪个参数

先分开两个问题。第03节验证“这段输入能省几步”，走的是两个不同接口。现在验证“顾客多久能看完一句正确的话”，两个引擎都走同一个聊天接口，用同一台机器上的同一个客户端。先测原始配置，再一次只改一项。

|先跑哪一组|只改什么|要存哪些证据|能推翻什么判断|
|---|---|---|---|
|材料在前和问题在前|把带编号的问题移到材料前面|展开后的输入长度、共同开头、每条命中数|内容一样就能命中|
|第一次和后续请求|相同路由，先等上一条结束|首次单列，后续逐条看复用和首段|服务预热等于材料已经算过|
|并发1到并发4|新建同条件的实验，分别只开一档|开始时刻、队列、首段和最大文字间隔|并发越高，每条都更快|
|加入一条长文|固定短问答的到达计划|长文首段、短答停顿、退回和抢占|平均吞吐能代表两类人|

### 先采一份能对账的记录

从课程根目录运行已有的[流式采样程序](../../03-经典框架与实战/实验/stream_bench.py)。这里只用它内置的订单索引材料，正确答案是“订单号”。两边先各用相同且不含该材料的短句完成预热，缓存历史和测试轮次要能对应。先在SGLang的测试时段运行。

```bash
python3 -B 03-经典框架与实战/实验/stream_bench.py \
  --port 30000 --layout material-first --requests 8 --concurrency 1 \
  --metrics --output a100-sglang-first-01.jsonl
```

换到同卡的vLLM测试时段，再运行下面一组。程序只创建新文件，换机、改布局和重跑时给文件换名。H200上用同样次序和相反次序各复测，A100也补齐相反次序。每次重新准备对应的初始缓存。

```bash
python3 -B 03-经典框架与实战/实验/stream_bench.py \
  --port 8000 --layout material-first --requests 8 --concurrency 1 \
  --metrics --output a100-vllm-first-01.jsonl
```

第一轮看`status`和`finish`，把失败也列出来。下面的离线读数只摘出需要对照的几列。没有`cached_tokens`会显示`None`。程序没有把回答正文存入文件，质量需要用相同合成输入另行核验，不能把`ok`直接当答对。

```bash
python3 -B - <<'PY'
import json
for name in ("a100-sglang-first-01.jsonl", "a100-vllm-first-01.jsonl"):
    print(name)
    with open(name, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["kind"] == "request":
                print(*(row.get(k) for k in ("index", "status", "prompt_tokens",
                      "cached_tokens", "first_ms", "max_gap_ms", "completion_tokens")))
PY
```

再把`material-first`换成`question-first`，用新的两份文件。最后把并发改成4，重做这两种排列。并发4时，几条请求可能在第一条写完缓存前就到了。此时要按实际到达和命中情况看，不能把编号最小的一条以外全算成热请求。八条只够验证流程，不能靠它宣布P99更好。

|看见哪个数|它能告诉你什么|最容易读错的地方|
|---|---|---|
|`first_ms`和`max_gap_ms`|客户端等到首段非空文字的时间、相邻有效文字段的最大间隔|一个流事件可能装多个词元，最大文字间隔和逐词元延迟分开记|
|`sglang:cache_hit_rate`|实例报告的缓存命中统计|先核对统计窗口。单条命中要回到请求明细|
|`vllm:prefix_cache_hits_total`和`vllm:prefix_cache_queries_total`|同一实例、同一组标签的命中增量除以查询增量|检查进程重启、分母为零和延迟上报。不能直接拿累计值和另一边的当前值相减|
|`sglang:num_queue_reqs`和`vllm:num_requests_waiting`|采样当时队列里有多少请求|采样点之间的短暂拥堵可能漏掉，更不能据此还原某条排队时间|

**两个名字都像首词延迟的字段，起点还不一样。** 在这两个固定版本里，启用相应统计时，[SGLang原生响应](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/observability/req_time_stats.py#L512-L572)的`first_token_latency`从请求创建算到首个编号，按秒记。[vLLM单请求明细](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/generate/base/serving.py#L41-L89)的`time_to_first_token_ms`从调度算起，排队另列。即使都换成毫秒，前者也可能包含后者没算的等待。这一差异只针对这里的字段。给用户比较体验，统一采用同一客户端的首段非空文字。

需要看指标定义时查[SGLang生产指标](https://docs.sglang.io/docs/references/production_metrics)和[vLLM计数器](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/metrics/loggers.py#L675-L692)。两套都用闭环并发4，慢的一方会晚一些才发出下一条。固定并发并不保证到达率相同。要验证同一时刻涌入的流量，回[并发和到达率](../../12-AI-Infra-Benchmark与性能评测实战/06-并发和到达率.md)改用相同的发出计划，并核对实际发出时间。

### 把结果算成用户关心的数

换一组独立算例。两组都在60秒内提交100条，观察窗结束时结账，每条只计一次。约定首段不超过120毫秒、回答正确、完整且在窗内结束才达标。假设所有完整答案都正确，完整但超时限的都只超首段。两组代号与显卡型号、引擎无关。

|组别|提交|完整|完整但超时限|未完整|达标|每秒达标回答|
|---|---|---|---|---|---|---|
|A组|100|96|6|4|90|90 ÷ 60 = 1.50|
|B组|100|94|1|6|93|93 ÷ 60 = 1.55|

按这条标准，B组多交了3条。若要求完整率至少95%，B组先出局。若A组完整但超时限的从6降到3，两边就打平。**先把不可接受的失败写清楚，再比较每秒达标数。** 用[同机交替实验](../../12-AI-Infra-Benchmark与性能评测实战/13-同机交替与配对实验.md)和[八对记录](../../12-AI-Infra-Benchmark与性能评测实战/14-用八对记录判断波动.md)检查差距能否重复，用[质量回归](../../12-AI-Infra-Benchmark与性能评测实战/09-模型效果与质量回归.md)单独验收回答。

## 07 两台八卡，先决定一份模型占几张，再决定请求去哪

假设有一台8卡A100和一台8卡H200。第一步是把同一份实验在两台机上各做一遍。假设A100只测vLLM，H200只测SGLang，差距可能来自卡、驱动、算子或缓存容量。下面这四格需要全部填完。

|同一批合成输入|SGLang测试时段|vLLM测试时段|只在本行作比较|
|---|---|---|---|
|A100同一张已分配的整卡|先测一次，再反序测一次|同样的模型和初始状态|填可用KV、首段、最大停顿、每秒达标数|
|H200同一张已分配的整卡|用同一份请求清单|与本行的SGLang交替测|另记实际算子和显存余量，查结果是否反转|

**A100上先练控制容量。** 用[第一次读八卡服务器](../K03-第一次读八卡服务器.md)核实显存规格、整卡或切分实例、空闲空间和互连。固定并发和输出上限，把输入由短变长。若在跑数量下降、KV接近耗尽并发生退回，先降低同时在跑的请求数。若始终没有容量压力，就保留这个结果，别把卡型当成原因。

**H200上再把两个问题拆开。** 第一轮沿用相同精度、长度和并发，核对实际注意力后端和图回放。如果两台选到了不同内核，报告写明测的是各自的软件组合。第二轮在本机逐步提高并发，观察多出的可用显存是否真的能换来更多按时回答。若长回答逐步变慢，先看每步读取的历史和带宽，再查CPU发批空隙。需要时从[请求时间线追到GPU指令](../../03-经典框架与实战/从请求时间线追到GPU指令.md)。

### 一台八卡怎样拆

张量并行简称TP。一份模型跨两张卡一起算，叫TP2。两份模型各自在一张卡上接单，叫两个单卡副本。它们都用两张卡。前者一次回答牵涉两张卡和通信，后者可以各自有一批请求与一份缓存。

|每台都假设8张整卡可用|每份模型怎样分|机内最多几份|先做哪项检查|
|---|---|---|---|
|单卡副本|每卡14个查询头、2个KV头|8份|模型和缓存装得下，CPU与入口也能跟上|
|TP2|每卡7个查询头、1个KV头|4份|按拓扑选卡对，测新增通信能否换来收益|
|TP4或TP8|14个查询头无法均分|本课标准实现不采用|不能只看服务器有几张卡|

查[Qwen2注意力的分头代码](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/models/qwen2.py#L175-L194)。这个小模型先用单卡，TP2作为通信代价的对照。若已分配两张互连合适的卡，只把第01节命令各自加上对应的TP2参数，复查两个工作进程确实属于同一份模型。比较时用同样两张卡的两份单卡副本作对照。**两台机器共16张卡，不会自动合成一个缓存池。** 更大模型另算，见[两台八卡的部署选择](../K09-两台八卡的推理部署选择.md)和[两台八卡的推理实验](../../03-经典框架与实战/两台八卡的推理实验.md)。

### 副本越多，同一份说明可能被读得越多

![相同前缀分散或集中到不同工作进程](https://www.lmsys.org/images/blog/sglang_v0_4/cache_aware.png)

图6 · 相同前缀分散或集中到不同工作进程　[看原图](https://www.lmsys.org/images/blog/sglang_v0_4/cache_aware.png)

[SGLang作者的路由示意](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)。追踪两条蓝色请求。上半图分开，下面让相同颜色尽量去一处。这个早期例子解释选路的动机，单独启动一个推理进程不会自动得到图中的多副本路由。

在一台机器放八个独立副本。假设同一段材料连续被问八次，每次都等上一条结束，起初没有缓存，忽略模板和驱逐。严格轮询一圈，每个副本都要第一次读材料。全送到同一副本，理论上后七次能复用。但八位顾客同时来，集中投递又可能让最后一位多排很久。

|两条可选路径，其他开销相同|预计排队|读入剩余内容到首个编号|合计|
|---|---|---|---|
|有缓存的副本|90毫秒|12毫秒|102毫秒|
|空闲的冷副本|5毫秒|58毫秒|63毫秒|

热副本省46毫秒计算，却多排85毫秒。这次冷副本早39毫秒。冷副本仍需63毫秒时，热副本排队低于51毫秒才更划算。实际还要考虑估计误差、隔离要求和输出负载。路由只能在允许共享的范围内选择，不能为提高命中率跨租户混用私有历史。

```mermaid
mindmap
  root((把下一条退货问题交给谁))
    先筛掉不能接的
      模型与模板
        版本正确且副本就绪
      共享边界
        租户和适配器允许复用
    再比较开销
      热副本
        估算多排几毫秒
      冷副本
        估算重读要几毫秒
    最后验证
      每个副本分开看
        排队与命中是否符合预期
      全部请求合起来看
        完整率和达标数有没有下降
```

SGLang的`sgl-router`能在运行时之外做缓存感知选路。vLLM也可以接入掌握缓存信息的外部路由层。比较两个引擎时先固定直连，比较路由时再固定引擎。二者一起换了，就难解释收益。继续练[异构路由与前缀缓存](../../13-AI推理网关与流量治理/04-异构路由与前缀缓存.md)和[双副本排障](../../03-经典框架与实战/双副本排障.md)。

## 08 怎么选引擎，怎么知道应该停下来

现在你要给同事一个决定。先说清楚任务，再说准备改哪一处。每次只动一个因素，复测同一批数据。下表给出的是下一步实验，任何一行都不能单独证明哪套引擎更快。

|业务现象|SGLang这一轮怎么试|vLLM这一轮怎么试|什么时候撤销|
|---|---|---|---|
|同一份说明被反复问|固定路由，从先到先服务改为最长前缀优先|固定路由，先比较自动前缀缓存开与关|命中多了，罕见问题却持续超时|
|短回答常在长文到来后停顿|只减小预填充分块，再单独测混合批次|只减少本轮总预算，确认分块预填充启用|短答改善但长文首段超出约定|
|并发一高就反复重算|只降低同时运行的请求上限|只降低序列上限|重算少了，入口排队反而使达标数降低|
|都是长输出，首段已经很快|核实解码批次、实际后端和图回放|固定同一输出分布检查每步访存和调度|只省了首段，整条完成时间没有改善|

表中前两列的实验分别用来定位各自瓶颈。最终把各自通过质量和稳定性检查的配置带回第06节，给两边相同的资源和调参机会，再比较。原始配置的成绩也要保留。可分别回读[图回放](../K10-CUDA-Graph与推理执行.md)和[推理性能优化追问](../../05-面试题收集/推理性能优化追问.md)。

### 回退也要算一次

举一个独立的上线题。现有vLLM池每秒最多稳定接20条，准备给SGLang分10%的新流量。入口每秒18条。团队约定旧池即使接回所有请求，也必须留出总容量的20%。这里的数字都是练习条件，和第06节的两组样本无关。

|状态|旧池每秒承接|允许上限|判断|
|---|---|---|---|
|分出10%之后|18 × 0.9 = 16.2条|16条|连分流时也没留足余量|
|全部切回|18条|16条|能接下18条，只剩10%余量|
|把入口控制到16再切回|16条|16条|正好满足，仍要核实突发和在途请求|

先不放量。要保持每秒18条入口和20%余量，旧池总能力至少要有`18 ÷ 0.8 = 22.5`条每秒。也可以先减少获准进入的请求。假如新旧两边共用同一批GPU，挪走两张卡后必须重测旧池，不能沿用原来的20。已经输出一半的流要在原副本排空或按约定终止，不能把后半句交给另一套引擎续写。

```mermaid
mindmap
  root((满足哪些条件才切换))
    正确性
      两边读到同一份输入
        模板和精度有记录
      用户读到完整答案
        质量和结束原因过关
    体验与成本
      同型号交替复测
        比较首段与达标数
      混合请求分组看
        长文和短答都能接受
    可恢复
      旧池留足余量
        按挪卡后的能力计算
      出现异常能停止
        新请求改路并排空旧流
```

把切换条件放进[统一推理API与引擎适配](../../14-大模型推理平台架构/06-统一推理API与引擎适配.md)，再去做[双机发布与故障回退](../../14-大模型推理平台架构/09-双机发布与故障回退.md)。平台课另用大模型的四卡分组练习，这里的小模型仍按第07节的分头条件部署。

## 选型单与面试

拿下面四行当作交付物。没有数据就留空，并写清下一次要采什么。本课没有在A100或H200服务器上运行模型，也没有给两套引擎排出性能名次。

|要交代什么|填到什么程度才够|
|---|---|
|复现实验|两台机器各自的可用卡、实际显存、软件版本、模型修订、模板、精度、注意力后端、页长或命中粒度|
|定位证据|同一请求的输入长度、命中数、队列等待、首段、最大文字间隔、完整性及独立质量检查|
|选择依据|四格对照中逐组的失败数、每秒达标数和多轮波动，明确哪些工作负载受益，哪些受损|
|停止条件|允许的错误和超时、旧池可用容量、切回时流量、在途流怎么处理|

**面试一。为什么同样31个公共词元，一边能复用31个，另一边只复用16个？** 先说清两边的实际命中粒度和剩余后缀。再用相同粒度重算，说明树和块哈希分别怎样查找。继续做[缓存与调度前两轮](../../05-面试题收集/推理性能优化追问.md)。

**面试二。明明省了55毫秒，顾客为什么多等了45毫秒？** 不看表，从排队、首次调度、首个编号、可见文字四个时刻把账讲清楚。再说一个能验证长文干扰的对照。继续做[测量记录判断瓶颈](../../05-面试题收集/从测量记录判断瓶颈.md)。

**面试三。八张卡为什么不全给一份模型？** 用14个查询头说明整除条件，再比较两个单卡副本与一份TP2的通信、缓存和故障范围。继续做[两台八卡的选型追问](../../05-面试题收集/两台八卡的选型追问.md)。

**下一篇**　带着第07节的51毫秒分界，去[从单卡读数到八卡服务](../../03-经典框架与实战/从单卡读数到八卡服务.md)检查增加副本后的实际代价。想按全课程顺序接着读，回[转岗指南](../转岗指南/README.md)。

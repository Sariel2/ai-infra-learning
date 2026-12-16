# SGLang｜同样的材料，放在哪里才有机会复用

设想一个后台连续向模型提交同一份文档，每次问题不同。把问题放在文档前面和后面，会怎样影响首字时间？先把文字换成一组能精确控制的 token，单独检验前缀复用。

## 第一步　区分对话与原生接口（K01、K04、K07）

教学版本为 [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)，源码固定在 `168f85b`。先完成[共用实验的环境自检](../README.md)。在独立的测试环境中核对 `python3 -m pip show sglang` 与 `sglang serve --help`，再启动服务。保留日志中的设备、精度、上下文长度、页大小、缓存后端和统计开关。若卡在编译，核查日志要求的工具链与当前环境。在[NVIDIA环境安装说明](https://docs.sglang.io/docs/get-started/install)中区分驱动支持的CUDA版本和实际安装的工具包，后者可用 `nvcc --version` 辅助确认。

```bash
sglang serve --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --host 127.0.0.1 --port 30000 --context-length 4096 --enable-metrics
```

先用[共用对话请求](../README.md)验证模型ID、首段、停止原因。如果模型列表可读但对话报错，检查响应正文中的模型名与模板错误。原生编号请求正常而聊天失败时，优先比较两者在进入调度器之前的处理。

对话接口接收消息。模板会在用户输入前后加上角色和分隔符。下文用原生 `/generate` 的 [input_ids](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/io_struct.py#L220-L236) 直接传 token 编号，排除模板和分词边界的干扰。

## 第二步　纸上画出分叉（K02、K03、K05、K06）

假设已有序列 [10, 20, 30, 40, 50]，页大小为 1，忽略其他请求。新序列 [10, 20, 30, 60, 70] 从第四个位置开始分叉。前面三项的因果注意力只能看见相同历史，因此可以共享对应的 K、V。再来一条 [11, 20, 30, 40, 50]，虽然末尾四项相同，历史从第一步就变了，公共前缀长度为 0。

把共同开头压缩成一条边，分叉处保存不同后续，就得到这里要读的基数树。按这个顺序追源码。

1. [HTTP 入口](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/http_server.py#L963-L1025) 验证原生请求，按是否流式选择响应方式。[TokenizerManager](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L1072-L1088) 准备输入、发送到调度器并等待返回。
2. 先看 [event_loop_normal](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler.py#L2190-L2235) 的接收、选批、执行和处理结果，再看相邻的重叠执行循环如何交错处理上一批结果。
3. [init_next_round_input](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/schedule_batch.py#L1168-L1193) 触发匹配。以 Python 的 [RadixCache.match_prefix](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/mem_cache/radix_cache.py#L369-L404) 为例，匹配还要满足缓存命名空间和页对齐条件。[匹配循环](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/mem_cache/radix_cache.py#L658-L682) 在只命中边的一部分时拆分节点。启用其他缓存实现时应回查实际后端。

### 匹配之后，谁决定何时执行

给刚才的分叉图添三列，分别记下命中长度、还要处理的位置数、进入哪一批。下面按本课的单机文本生成路径读。

1. **把两种入口放到同一张图**。[聊天路由](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/http_server.py#L1873-L1897)先做[内部请求转换](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/openai/serving_chat.py#L1210-L1245)。原生接口可以直接传编号。看[发送请求](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L1982-L2013)之前的输入，到这里再比较共同前缀最可靠。
2. **区分等待与命中**。[选批代码](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler.py#L4390-L4436)先筛选仍在运行的请求。在普通路径上，如果形成了新预填充批次，可以选择该批。否则再看运行中的解码批次。预填充也可能被暂缓。即使只需补算一个位置，请求仍可能等到下一轮。
3. **追踪一次前向**。[run_batch](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler.py#L5354-L5443)派发批次。沿[工作进程的前向与采样](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tp_worker.py#L680-L774)找出模型怎样产生下一轮编号，再回到[结果处理](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler.py#L5865-L5874)。注意预填充和逐步解码有各自的结果分支。
4. **分开编号和可见文字**。阅读[反分词处理](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/detokenizer_manager.py#L406-L440)与[单请求输出流](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L2242-L2291)。客户端看见的是解码后的事件，一个事件可包含多个编号，单个编号也可能还拼不出文字。

### 活跃请求为什么能影响缓存回收

回到页大小为1的纸面例子。两条长度为5的分支共享前3个位置，一共占7个位置。假设只剩第二条在生成，它还要读公共的3个位置和自己的2个位置。第一条已经结束并解除引用，最多可以先收回第一条独占的2个位置。若此时需要再腾3个位置，只删第一条尾部仍然不够。

**源码练习**　检查[RadixCache的淘汰和引用计数](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/mem_cache/radix_cache.py#L559-L626)。在分叉图上画出根到活动分支的路径，标出哪些节点还被引用、哪些叶子可以淘汰。释放引用允许后续回收，不能据此认为所有缓存已立即删除。若两条请求都结束，能被回收的范围又如何变化？

## 第三步　对照三个请求（K08、K11）

在单个新启动的空闲测试实例上按 A、B、C 顺序运行一次。示例只测复用，合成 token 没有业务语义。

```bash
python3 - <<'PY'
import json, urllib.request as http
p = [100, 200, 300, 400] * 128
cases = {"A": p + [501], "B": p + [502], "C": [503] + p[1:] + [502]}
for label, ids in cases.items():
    body = {"input_ids": ids, "stream": False,
            "sampling_params": {"temperature": 0, "max_new_tokens": 2}}
    req = http.Request("http://127.0.0.1:30000/generate",
                       json.dumps(body).encode(), {"Content-Type": "application/json"})
    with http.urlopen(req, timeout=60) as result:
        meta = json.load(result)["meta_info"]
        print(label, meta["prompt_tokens"], meta["cached_tokens"])
PY
```

三个输入各 513 个 token。B 只改 A 的最后一项，最长公共前缀为 512。C 与 B 只差第一项，公共前缀为 0。若缓存生效、可按 512 对齐且无驱逐，预期 B 的 [cached_tokens](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L2916-L2923) 大于 C。直接重跑时 C 也可能命中上轮的自己。做反向验证时另起全新测试进程，给原启动命令增加 `--disable-radix-cache`，重复同一组输入。

## 从一条请求分清三种缓存读数

聊天请求会经过模板和分词。为了只考察前缀，实验改用 `/generate`，在 `input_ids` 中直接给出编号。`sampling_params` 里的 `max_new_tokens` 让输出最多再长 2 个 token。`stream` 设为 `false`，这样可以一次拿到结果及 `meta_info`，不必拼接多个流式事件。手写的编号用来控制输入差异，输出文本是否通顺不参与判断。

启动时的 `--context-length 4096` 留出了容纳 513 个输入和少量输出的位置。`--enable-metrics` 用来开放统计。关闭前缀缓存的对照组只额外加 `--disable-radix-cache`，保留原有统计开关、输入和顺序。在另一个副本上直接发 B，会同时改变缓存历史，无法作为这个对照。

试读一组假设结果。新实例上 A、B、C 各输入 513 个 token，返回的 `cached_tokens` 依次为 0、512、0。以下三种说法回答不同的问题。

- **B 自己复用了多少**　按该条响应的 `cached_tokens` 除以 `prompt_tokens`，得到 512 ÷ 513，约为 99.8%。
- **这三个请求一共复用了多少**　总共 1539 个输入 token，复用了 512 个，按输入长度加权约为 33.3%。这是用三条响应手算的结果。
- **采集器这次看到了什么**　`sglang:cache_hit_rate` 是服务暴露的当前统计值。若同时有别的流量，或统计窗口覆盖了其他请求，它就可能与前两项都不同。先核对采样时间、实例和标签，再用对应请求的元数据解释。

若 B 的复用量很高，首段却没有变快，下一步把排队时间与首段等待对齐。即使省下了前缀计算，队列仍可能消耗更多时间。

请求字段见 [原生接口](https://docs.sglang.io/docs/basic_usage/native_api)，对照实验的开关见 [启动参数](https://docs.sglang.io/docs/advanced_features/server_arguments)，采集类型和标签见 [生产指标](https://docs.sglang.io/docs/references/production_metrics)。

## 第四步　迁移到真实服务（K09 至 K12）

切换到[共用的流式采样](../README.md)。下面两次各用独立、初始缓存相同的测试实例，端口相同，分时进行。先各自用一条不含测试材料的相同短问答预热，再执行相应命令。已有其他服务的环境不做重启操作。

```bash
python3 -B 03-经典框架与实战/实验/stream_bench.py --port 30000 --layout material-first --requests 8 --concurrency 1 --metrics --output material-first.jsonl

python3 -B 03-经典框架与实战/实验/stream_bench.py --port 30000 --layout question-first --requests 8 --concurrency 1 --metrics --output question-first.jsonl
```

两组都使用相同的订单索引材料和带序号的问题。前一组先放材料，问题序号较晚才分叉。后一组先放问题，序号较早打断公共前缀。先用并发1让前一条请求完整结束，再单独考察并发4。把每组第一条与后续请求分开。两组的模板边界可能引起输入长度变化，先核对 `prompt_tokens`。若流式用量未提供 `cached_tokens`，回到第三步的原生编号实验验证匹配能力，不可以用窗口平均值填入单条记录。

**反例**　假设材料在前时复用512个位置，首段反而多等80ms。核对同一时间窗的[等待队列和缓存命中指标](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/observability/metrics_collector.py#L377-L412)。队列只在两个采样点为零，也可能漏掉两次采样之间的积压。下一次先固定请求顺序与路由，收集逐请求排队时长或独立窗口的[排队时间统计](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/observability/metrics_collector.py#L885-L897)，再判断复用收益是否被等待抵消。

固定材料，分别把问题置于材料前后，用聊天接口再次测量。预先确认移动内容不会改变消息权限或业务含义。记录首段时间、输出质量、缓存命中和命中所在实例。多副本分流可能让下次请求落在另一台机器。采用固定路由前先检查热点副本的排队时间。更换并行策略、精度或算子时，分别重测容量、正确性和延迟。

**验收**　画出 A、B、C 的分叉，逐条记录 token 数。能指出哪项观测会推翻“重复材料必然命中”的说法，并解释为何 `/metrics` 中的 `sglang:cache_hit_rate` 汇总读数不足以判断某一条请求。以上均为实验设计，尚无 GPU 实测数据。

[模型课](../../04-经典模型分析/README.md) · [官方更新](官方更新/)

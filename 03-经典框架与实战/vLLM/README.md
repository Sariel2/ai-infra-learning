# vLLM｜重复提问为何还要计算

目标是把一次首字变慢定位到请求处理、调度或模型计算中的一个环节。以下按 [v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) 的 Python 前端和 V1 引擎讲解，源码固定在 `4cc0dd4`。

## 第一步　从 API 到引擎（K01、K04、K07）

在独立测试环境中先做[共用实验的三项自检](../README.md)。确认 `python3 -m pip show vllm` 显示本节版本，再用 `vllm serve --help` 确认命令可用。下列命令明确使用Python前端。保留启动日志里的模型、上下文上限、实际精度、缓存块大小和可用KV容量。若进程能启动但没有模型响应，先确认日志已经完成加载与初始化，再调用模型列表和短对话。

```bash
REV=7ae557604adf67be50417f59c2c2f167def9a775
VLLM_USE_RUST_FRONTEND=0 vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 8000 --max-model-len 4096 \
  --revision "$REV" --tokenizer-revision "$REV" --enable-prefix-caching
```

先跑共用实验，再把对话请求里的 `messages` 改成空数组。保留响应头和错误正文。第二次应收到错误，不把HTTP失败当作超时。

```bash
curl --noproxy 127.0.0.1 -sS -i --max-time 15 http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[],"temperature":0,"max_tokens":48,"stream":true}'
```

若响应提示消息不能为空，能把范围缩小到请求校验。若失败原因是连接被拒、鉴权或模型不存在，先恢复正常对照。单凭状态码不能判定执行到了哪一行。沿着以下位置找出拒绝发生在哪一步。

1. [API 路由](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/openai/chat_completion/api_router.py#L43-L85) 把请求交给对话处理器，再根据返回类型选择 JSON 或流式响应。
2. [create_chat_completion](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/openai/chat_completion/serving.py#L290-L333) 检查空消息，随后渲染正常请求。普通采样路径通过 [engine_client.generate](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/openai/chat_completion/serving.py#L399-L430) 提交生成任务。前置校验也可能更早拒绝请求。
3. 读引擎侧最简循环 [EngineCore.step](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/core.py#L710-L740)。每轮先调度，再执行模型，最后用结果更新请求状态。跨进程交接和异步批队列在这里省略。

### 顺着一条普通请求读到GPU，再读回来

只跟单机、单进程执行器、普通采样的教学路径。API服务与引擎仍可跨进程。把每步写成“接收什么，改变什么，交给谁”。先读最简循环，再看批队列，避免把多条异步请求误读成同一条调用栈。

1. **登记请求**。[AsyncLLM.generate](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/async_llm.py#L801-L839)取到本请求的输出队列。[提交入口](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/async_llm.py#L594-L612)把请求送入核心。请求能在这里等待结果，其他请求仍可继续进入服务。
2. **决定本轮执行量**。在调度器中找[入队事件](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L3224-L3241)、[查询已计算块](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L1256-L1273)和[调度事件](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L1626-L1640)。等待队列中的请求需要拿到本轮预算与缓存槽，才能把应执行的位置交给模型。请求数相同，实际工作量仍可不同。
3. **执行与采样**。[UniProcExecutor](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/executor/uniproc_executor.py#L90-L141)把执行任务交给[GPU Worker](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu_worker.py#L1518-L1562)。沿[GPUModelRunner](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/model_runner.py#L2184-L2287)看普通前向如何调用模型、留下隐藏状态，再找采样入口。启用图回放时检查实际分支，不能假定每轮都走同一条Python调用。
4. **回写并返回**。[update_from_output](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L2397-L2447)将结果关联回调度中的请求。回到第一步的输出队列，跟踪 `yield out`。对话前端向客户端发送增量，最后可携带[用量统计](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/openai/chat_completion/serving.py#L890-L943)。

**源码练习**　画两条时间线。一条在消息校验时失败，另一条正常入队后，客户端在首段文本到达时断开。分别圈出哪些步骤已经发生，再检查 `generate` 处理取消时能否拿到队列中的请求ID。前者不应提交给GPU，后者可能已经计算并占用了缓存。要证明取消已生效，还需追到[结束请求的处理](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L3242-L3289)和后续资源释放，单看客户端断开不能下结论。

## 第二步　算一遍能复用多少（K02、K03、K05、K06）

缓存存放注意力的 K、V 张量。分页管理把一条请求的逻辑块映射到显存块，允许不同请求引用已算好的公共前缀。解码仍需为新 token 生成结果。

[KVCacheManager.get_computed_blocks](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_manager.py#L315-L355) 查找完整的已计算块。对这里的标准密集注意力，假设每块 16 个 token、缓存足够且全程在同一实例。重复发送长度 64 的相同输入，为取得下一个 token 的分数，需要保留至少最后一个输入位置参与计算。命中上限为 63，向下对齐后可复用 48 个 token。改为 65 时可复用 64 个。16 是演算假设，实际块大小依后端而定。

[Scheduler.schedule](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L735-L764) 按每条序列已计算和待计算的 token 数分配当轮预算。即使有命中，新位置仍要[分配缓存槽](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L1518-L1541)。空闲槽不足会影响新请求进入批次。

## 第三步　用计数器验证（K08、K11）

在没有其他流量的单实例上运行。依次查看初值、首次提交后、重复提交后、首段变化后的指标。若计数异步上报，等读数稳定后再发下一条。

```bash
python3 - <<'PY'
import json, time, urllib.request as http
base = "http://127.0.0.1:8000"
for label in ("初值", "A", "A", "B"):
    if label != "初值":
        body = {"model": "Qwen/Qwen2.5-0.5B-Instruct",
                "messages": [{"role": "user", "content": label + " index" * 256}],
                "max_tokens": 4, "temperature": 0}
        req = http.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                           {"Content-Type": "application/json"})
        with http.urlopen(req, timeout=60) as result:
            print(label, json.load(result)["usage"])
        time.sleep(6)
    with http.urlopen(base + "/metrics", timeout=10) as data:
        for line in data:
            if line.startswith((b"vllm:prefix_cache_hits_total",
                                b"vllm:prefix_cache_queries_total")):
                print(line.decode().strip())
PY
```

取相同实例和标签的相邻读数，用命中增量除以查询增量，分母为零或进程重启时跳过。两个[计数器](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/metrics/loggers.py#L675-L692)都按 token 计。第二次 A 的命中增量通常高于 B，B 仍可能复用模板。若未看到计数，先看 `/metrics` 原文和版本，再查是否启用了统计与缓存。

## 从启动参数读到监控结果

启动时的 `--max-model-len 4096` 给单条序列的输入和输出划定总长度上限。假设模板展开后有 4000 个输入 token，最多还剩 96 个位置。若想完整生成 128 个，就要先缩短输入或重新评估上下文配置。这里的 4096 也不承诺显存能同时放下多条这样的序列。

`--max-num-batched-tokens` 限制每轮可以处理的 token 总量。假设启用了分块预填充，本轮预算 512，已有 32 条解码请求各占 1 个位置，其他条件都允许，本轮最多还可给一条长输入分配 480 个 token。把这项预算调大，可能减少长输入跨越的轮数，同时拉长某轮耗时。要同时观察首段等待和已开始生成的请求是否变慢。

**读一次简化的采样**　同一实例上，第一次采样累计查询 10000 个 token、命中 2000 个。第二次分别为 11000 和 2800。这个窗口内的命中比例是 800 ÷ 1000 = 80%。直接用 2800 ÷ 11000 得到约 25.5%，混入了之前的流量。若期间还有其他请求，80% 也无法归到单条 A 上。

等待数和缓存占用率要换一种读法。假设 `vllm:num_requests_waiting` 从 0 变成 3，`vllm:kv_cache_usage_perc` 从 0.62 变成 0.94。第二次采样时有 3 条等待，缓存占用 94%。两个数反映当时的状态。仅凭两次快照，既算不出窗口内总共等待过几条请求，也不能断定排队由显存引起。

参数可查 [服务配置](https://docs.vllm.ai/en/latest/cli/serve/)，指标含义对照 [指标设计](https://docs.vllm.ai/en/latest/design/metrics/) 和 [指标类型清单](https://docs.vllm.ai/en/latest/usage/metrics/)。文档会随版本更新，复现实验时用教学版本实际暴露的名称和单位。

## 第四步　决定怎么调（K09 至 K12）

先用[共用流式脚本](../README.md)完成两组短答。打开同一组中按时间排列的 `metrics` 记录，找 `vllm:request_queue_time_seconds_sum` 和对应的 `_count`。例如同一标签的累计排队时长从1.2秒升到2.0秒，请求计数从100升到108，窗口中平均每条排队100ms。两个差值必须来自同一进程生命周期且计数增加。若服务晚一轮才导出计数，延长观察并核对增量，切勿直接按发出的请求数作分母。[指标源码](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/metrics/loggers.py#L983-L1013)说明了时间单位。

**选择下一次实验**。假设并发从1变为4，首段P95从140ms升至420ms，命中比例近似不变，排队均值从10ms升到100ms。能判断排队加重。不能从P95中减去均值并把剩余量称为模型时间。先固定并发4和输入输出条件，检查慢请求的排队记录，再单独调整一项调度预算。若长输入的首段改善，但短输入的 `max_gap_ms` 超出约定上限，要记录这项代价。

固定输入输出分布，分别以并发 1 和 4 观察首段时间、`vllm:num_requests_waiting` 和 `vllm:kv_cache_usage_perc`。若等待增加且缓存接近满载，先减小并发复测。若仅长输入拖慢首段，检查预填充分块和每轮 `--max-num-batched-tokens` 预算，记录解码间隔是否随之变化。多卡方案还要计入通信，量化方案另验回答质量。

**验收**　能画出一次正常请求和一次被拒请求的分界，给出按 token 计算的命中比例，并用等待与首段时间解释一次效果不及预期的对照。实验尚待在测试设备上执行。

[下一课 SGLang](../SGLang/README.md) · [官方更新](官方更新/)

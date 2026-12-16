"""K14. Standard library by default. Only --live uses a local Qwen snapshot and CUDA."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
BASE = "Qwen/Qwen2.5-0.5B-Instruct"
# Official Git blob IDs, except the LFS SHA256 for model.safetensors.
FILES = {
    "config.json": "0dbb161213629a23f0fc00ef286e6b1e366d180f",
    "generation_config.json": "dfc11073787daf1b0f9c0f1499487ab5f4c93738",
    "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
    "tokenizer_config.json": "07bfe0640cb5a0037f9322287fbfc682806cf672",
    "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}
PROMPT = "给工单分队列。快递查件输出A，发票服务输出B。只写一个大写字母。"
EVENTS = [
    ("快递何时到站", "发票抬头写错了"), ("快递还没揽收", "发票金额不对"),
    ("快递状态停在中转", "发票何时能开"), ("快递能改配送时间吗", "发票能改成纸质吗"),
    ("快递送到哪了", "发票怎么重新开"), ("快递单号查不到", "发票开给个人还是公司"),
    ("快递签收人是谁", "发票如何下载"), ("快递已发出几天了", "发票需要填写税号吗"),
    ("快递到了自提点吗", "发票邮箱要更正"), ("快递为什么被退回", "发票能分两张开吗"),
    ("快递到哪个分拨中心了", "发票被冲红了怎么办"), ("快递显示签收却没收到", "发票申请怎么撤回"),
]
PREFIXES = ("", "请问，", "帮忙看看，", "想咨询一下，")
IGNORE, LIMIT, MICRO = -100, 128, 2
ADAPTER_SIZE = 24 * 8 * ((896 + 896) + (896 + 128))


def dataset():
    out = {"train": [], "valid": [], "test": []}
    for event, pair in enumerate(EVENTS):
        split = "train" if event < 8 else "valid" if event < 10 else "test"
        for prefix in PREFIXES[:4 if split == "train" else 2]:
            for label, msg in zip("AB", pair):
                out[split].append((f"{label}{event}", prefix + msg, label))
    return out


def collate(prompt, target, pad, width):
    """Return ids, attention mask and aligned targets. Causal shifting happens in the LM."""
    if not prompt or not target or len(prompt) + len(target) > width:
        raise ValueError("缺提示、缺目标或长度超限，不能直接截断。")
    active = len(prompt) + len(target)
    extra = width - active
    return (prompt + target + [pad] * extra, [1] * active + [0] * extra,
            [IGNORE] * len(prompt) + target + [IGNORE] * extra)


def encode(tokenizer, text, letter):
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": letter}],
                                         tokenize=True, add_generation_prompt=False)
    label = tokenizer.encode(letter, add_special_tokens=False)
    if len(label) != 1 or tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("检查标签词元、填充和结束标记。")
    target = label + [tokenizer.eos_token_id]
    # The fixed Qwen template adds a newline after the first assistant EOS.
    if full[:len(prompt) + len(target)] != prompt + target:
        raise ValueError("提示前缀或回答边界不一致。")
    return prompt, target, collate(prompt, target, tokenizer.pad_token_id, LIMIT)


def microbatches(cards, rank):
    if cards not in (1, 2, 4, 8) or not 0 <= rank < cards:
        raise ValueError("检查本机进程数与序号。")
    return [list(range(start, start + MICRO))
            for start in range(rank * MICRO, 64, cards * MICRO)]


def features(text):
    return (int("快递" in text), int("发票" in text))


def objective(rows, a, b):
    """Two logits [z, 0], z = W x + b (a x). Frozen W = [-0.2, 0.2]."""
    loss = db = 0.0
    da = [0.0, 0.0]
    hits = 0
    for _, text, label in rows:
        x = features(text)
        h = a[0] * x[0] + a[1] * x[1]
        z = -0.2 * x[0] + 0.2 * x[1] + b * h
        p = 1 / (1 + math.exp(-z))
        y = int(label == "A")
        loss -= math.log(p if y else 1 - p)
        hits += (p >= 0.5) == bool(y)
        db += (p - y) * h
        for j in range(2):
            da[j] += (p - y) * b * x[j]
    n = len(rows)
    return loss / n, hits, [d / n for d in da], db / n


def demo():
    rows = dataset()
    print("标准库二分类练习。未调用大模型或GPU。")
    _, _, labels = collate([10, 11, 12, 13], [20, 99], 0, 7)
    scored = [(i - 1, x) for i, x in enumerate(labels) if x != IGNORE]
    print("训练、验证、测试条数", *(len(x) for x in rows.values()))
    print("输出位置与目标ID", scored)
    nll = -math.log(0.8) - math.log(0.5)
    print(f"targets={len(scored)} loss={nll / len(scored):.6f} "
          f"prompt_included={(nll - 3 * math.log(.95)) / 5:.6f}")
    a, b = [1.0, -1.0], 0.0
    for step in range(9):
        loss, _, da, db = objective(rows["train"], a, b)
        _, hits, _, _ = objective(rows["valid"], a, b)
        if step in (0, 1, 2, 8):
            print(f"step={step} loss={loss:.6f} a0={a[0]:.6f} b={b:.6f} valid={hits}/8")
        if step < 8:
            a, b = [v - g for v, g in zip(a, da)], b - db
    print(f"Qwen LoRA训练参数={ADAPTER_SIZE}")
    for cards in (1, 2, 4, 8):
        print(f"cards={cards} micro={MICRO} accumulation={len(microbatches(cards, 0))} global=64")


def verify_snapshot(root):
    # An additional template or PEFT config can override the verified files at load time.
    for name in ("chat_template.jinja", "adapter_config.json", "added_tokens.json",
                 "special_tokens_map.json"):
        if (root / name).exists():
            raise ValueError(f"固定快照不应包含{name}，请另外使用未混入模板或适配器的基座目录。")
    for name, expected in FILES.items():
        path = root / name
        if not path.is_file():
            raise ValueError(f"本地模型缺少{name}。")
        if name.endswith(".safetensors"):
            digest = hashlib.sha256()
        else:
            digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"{name}与课程固定修订不一致。")


def adapter_checks(path):
    record = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    if record["revision"] != REVISION:
        raise ValueError("适配器对应的基础权重修订不符。")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != record["hashes"][name]:
            raise ValueError("适配器文件与训练记录不符。")
    return record


def evaluate(torch, model, encoded, device):
    """Greedy two-token decoding from prompts only. No forced labels or EOS."""
    model.eval()
    first = exact = 0
    outputs = []
    with torch.no_grad():
        for prompt, target, _ in encoded:
            generated = []
            for _ in range(2):
                x = torch.tensor([prompt + generated], device=device)
                scores = model(input_ids=x, use_cache=False).logits[0, -1]
                generated.append(int(scores.argmax().item()))
            first += generated[0] == target[0]
            exact += generated == target
            outputs.append(generated)
    return {"n": len(encoded), "first": first, "exact": exact, "ids": outputs}


def train(args, rank, torch, dist, peft, transformers):
    device = torch.device("cuda", rank)
    torch.manual_seed(42)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False)
    rows = dataset()
    held = [encode(tokenizer, text, y) for _, text, y in rows["valid"]]
    base = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        torch_dtype=torch.bfloat16, attn_implementation="eager").to(device)
    base.config.use_cache = False
    if base.num_parameters() != 494032768:
        raise ValueError("基础模型参数数量不符。")
    baseline = evaluate(torch, base, held, device)
    if args.test_adapter:
        record = adapter_checks(args.test_adapter)
        if baseline != record["base_valid"]:
            raise ValueError("基础模型验证输出变化，先查版本与精度。")
        model = peft.PeftModel.from_pretrained(base, str(args.test_adapter), local_files_only=True)
        if evaluate(torch, model, held, device) != record["valid"]:
            raise ValueError("重载后验证集生成的ID变化，先查版本与精度。")
        test = [encode(tokenizer, text, y) for _, text, y in rows["test"]]
        with model.disable_adapter():
            original = evaluate(torch, model, test, device)
        print(json.dumps({"test_base": original, "test_adapter": evaluate(torch, model, test, device)}))
        return

    cfg = peft.LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                          target_modules=["q_proj", "v_proj"], lora_dropout=0.0, bias="none")
    model = peft.get_peft_model(base, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != ADAPTER_SIZE:
        raise ValueError("可训练参数量异常，先检查LoRA目标层。")
    if evaluate(torch, model, held, device) != baseline:
        raise ValueError("零初始化适配器已改变验证结果。")
    net = (torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])
           if args.cards > 1 else model)
    net.train()
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    data = [encode(tokenizer, text, y)[2] for _, text, y in rows["train"]]
    chunks = microbatches(args.cards, rank)
    batches = [[torch.tensor([data[i][j] for i in ids], device=device)
                for j in range(3)] for ids in chunks]
    history = []
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, args.steps + 1):
        if args.cards > 1:
            dist.barrier()
        torch.cuda.synchronize(device)
        started = perf_counter()
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for m, (ids, mask, labels) in enumerate(batches):
            # Every sample has exactly two targets, so microbatch means weigh equally.
            skip_sync = args.cards > 1 and m + 1 < len(batches)
            with net.no_sync() if skip_sync else nullcontext():
                loss = net(input_ids=ids, attention_mask=mask, labels=labels,
                           use_cache=False).loss / len(batches)
                loss.backward()
                total += loss.detach()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize(device)
        timing = torch.tensor([perf_counter() - started,
                               torch.cuda.max_memory_allocated(device) / 2**30], device=device)
        if args.cards > 1:
            dist.all_reduce(timing, op=dist.ReduceOp.MAX)
            dist.all_reduce(total)
        value = total.item() / args.cards
        if not math.isfinite(value):
            raise ValueError("损失不是有限值。")
        history.append({"step": step, "loss": value, "max_seconds": timing[0].item(),
                        "peak_allocated_gib": timing[1].item()})
        if rank == 0:
            print(json.dumps(history[-1]), flush=True)
    if rank == 0:
        result = evaluate(torch, model, held, device)
        out = args.out
        out.mkdir(exist_ok=False)
        model.peft_config["default"].base_model_name_or_path = BASE
        model.save_pretrained(str(out), safe_serialization=True, save_embedding_layers=False)
        hashes = {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                  for name in ("adapter_config.json", "adapter_model.safetensors")}
        metrics = dict(revision=REVISION, gpu=args.gpu, cards=args.cards, batch=64, micro=MICRO,
                       accumulation=len(batches), trainable=ADAPTER_SIZE, base_valid=baseline,
                       valid=result, steps=history, hashes=hashes, torch=torch.__version__,
                       cuda=torch.version.cuda, peft=peft.__version__, transformers=transformers.__version__)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"base_valid": baseline, "valid": result, "trainable": ADAPTER_SIZE}))


def live(args):
    from collective_probe import check_devices, launch_rank
    if args.cards == 1:
        if "RANK" in os.environ or "LOCAL_RANK" in os.environ or os.environ.get("WORLD_SIZE", "1") != "1":
            raise ValueError("单卡请直接使用python3运行。")
        rank = 0
    else:
        rank = launch_rank(os.environ, args.cards)
    verify_snapshot(args.model)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    import torch.distributed as dist
    import transformers
    import peft
    check_devices(torch.cuda, args.cards, args.gpu)
    torch.cuda.set_device(rank)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("本实验要求BF16。")
    if args.cards > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=5))
    try:
        train(args, rank, torch, dist, peft, transformers)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="只在已分配的单机测试卡上启用")
    parser.add_argument("--gpu", choices=["A100", "H200"])
    parser.add_argument("--cards", type=int, choices=[1, 2, 4, 8])
    parser.add_argument("--model", type=Path, help="本地固定快照")
    parser.add_argument("--steps", type=int, choices=range(1, 33), default=8, metavar="1..32")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="不存在的新目录")
    mode.add_argument("--test-adapter", type=Path, help="单卡重载本次实验产生的可信适配器")
    args = parser.parse_args()
    if not args.live:
        if any((args.gpu, args.cards, args.model, args.out, args.test_adapter)) or args.steps != 8:
            parser.error("实机参数需要显式指定--live。")
        demo()
        return
    if not all((args.gpu, args.model, args.cards, args.out or args.test_adapter)):
        parser.error("需要--gpu、--cards、--model和--out或--test-adapter。")
    if args.test_adapter and args.cards != 1:
        parser.error("重载检查只用单卡。")
    if args.out and (args.out.exists() or not args.out.parent.is_dir()):
        parser.error("请在已有目录内选择尚未使用的输出名。")
    try:
        live(args)
    except (OSError, ValueError, ImportError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

"""K14. One SFT objective, three update policies. Local snapshot only. Default: paper plan."""
import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import timedelta
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import finetune as lesson
from sft_lab import state_bytes

MODES = ("full", "lora", "qlora")
TOTAL = 494032768
TARGETS = 128
LORA = lesson.ADAPTER_SIZE


def plan(cards):
    groups = [lesson.microbatches(cards, r) for r in range(cards)]
    if sorted(i for rank in groups for chunk in rank for i in chunk) != list(range(64)):
        raise ValueError("64条训练工单必须各用一次")
    return groups


def nf4_options():
    return dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)


def quantization_record(model):
    from bitsandbytes.nn import Linear4bit
    modules = [m for m in model.modules() if isinstance(m, Linear4bit)]
    if len(modules) != 168 or not all(m.compute_type_is_set for m in modules):
        raise ValueError("请核实七种投影的量化范围，或是否已经完成前向")
    if not all(m.weight.quant_state is not None and m.weight.quant_state.quant_type == "nf4"
               and m.weight.quant_state.nested for m in modules):
        raise ValueError("实际权重的NF4或双重量化未生效")
    return dict(requested="torch.bfloat16", layer_compute=dict(Counter(str(m.compute_dtype) for m in modules)),
                embedding=str(model.get_input_embeddings().weight.dtype))


def compare_predictions(old,new):
    if not old or len(old)!=len(new):
        raise ValueError("两次验证未逐条配对")
    return {"fixed":[j for j,(a,b) in enumerate(zip(old,new)) if not a and b],
            "lost":[j for j,(a,b) in enumerate(zip(old,new)) if a and not b]}


def decode(torch,net,rows,device):
    # No teacher-forced answer is passed to the model at validation time.
    labels={target[0] for _,target,_ in rows}
    if len(labels)!=2:
        raise ValueError("本例验证集需要同时包括A和B")
    net.eval()
    outputs, margins, passed=[],[],[]
    first=formatted=0
    with torch.no_grad():
        for prompt,target,_ in rows:
            result=[]
            for pos in range(2):
                ids=torch.tensor([prompt+result],device=device)
                logits=net(input_ids=ids,use_cache=False).logits[0,-1].float()
                if not torch.isfinite(logits).all():
                    raise ValueError("生成分数非有限")
                if pos==0:
                    competing=logits.clone()
                    competing[target[0]]=-torch.inf
                    margins.append(float(logits[target[0]]-competing.max()))
                result.append(int(logits.argmax()))
            first+=int(result[0]==target[0])
            formatted+=int(result[0] in labels and result[1]==target[1])
            passed.append(result==target)
            outputs.append(result)
    return dict(n=len(rows),first=first,formatted=formatted,exact=sum(passed),
                passed=passed,ids=outputs,margin=margins)


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def snapshot(folder, mode):
    required = ["config.json","model.safetensors"] if mode == "full" else [
        "adapter_config.json","adapter_model.safetensors"]
    names = sorted(p.name for p in folder.iterdir()
                   if p.name.endswith((".safetensors", ".json", ".bin")) and p.name != "metrics.json")
    if not set(required) <= set(names) or any(n.endswith(".bin") for n in names):
        raise ValueError("缺少预期权重或配置，或目录内存在额外的bin文件")
    return {n:digest_file(folder/n) for n in names}


def verify(folder, mode):
    record = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
    if (record["revision"] != lesson.REVISION or record["mode"] != mode or
            record["hashes"] != snapshot(folder,mode)):
        raise ValueError("基础修订、实验模式或文件指纹与训练记录不同")
    return record


def encode_rows(tok, rows):
    encoded = [lesson.encode(tok, text, y) for _,text,y in rows]
    for _, _, (ids,mask,labels) in encoded:
        if (len(ids)!=lesson.LIMIT or sum(v!=lesson.IGNORE for v in labels[1:])!=2
                or any(y!=lesson.IGNORE and (not m or y!=v) for v,m,y in zip(ids,mask,labels))):
            raise ValueError("提示掩码或两个监督位置不符")
    return encoded


def setup_base(args, torch, tr, rank, source):
    opt = dict(local_files_only=True, use_safetensors=True, trust_remote_code=False,
               attn_implementation="eager",
               torch_dtype=torch.float32 if args.mode=="full" else torch.bfloat16)
    if args.mode == "qlora":
        opt["quantization_config"] = tr.BitsAndBytesConfig(**nf4_options(),
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
        opt["device_map"] = {"":rank}
    model = tr.AutoModelForCausalLM.from_pretrained(str(source),**opt)
    if args.mode=="qlora":
        import peft
        if not getattr(model,"is_loaded_in_4bit",False):
            raise ValueError("没有启用4位基座")
        model = peft.prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
    else:
        model.to(torch.device("cuda",rank))
        if model.num_parameters()!=TOTAL:
            raise ValueError("基座大小异常")
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise ValueError("请先核实共享词表是否仍然绑定")
    model.config.use_cache=False
    return model


def training_model(args, torch, base):
    if args.mode == "full":
        base.requires_grad_(True)
        model = base
    else:
        import peft
        cfg = peft.LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                              target_modules=["q_proj","v_proj"], lora_dropout=0., bias="none")
        torch.manual_seed(14)
        model = peft.get_peft_model(base,cfg)
    active = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    expected = TOTAL if args.mode=="full" else LORA
    if sum(p.numel() for _,p in active)!=expected or any(p.dtype!=torch.float32 for _,p in active):
        raise ValueError("可训练参数总数或精度与FP32对照不符")
    if args.mode!="full" and (len(active)!=96 or any("lora_" not in k for k,_ in active)):
        raise ValueError("预期只训练24层各两对LoRA矩阵")
    return model,active


def amp(args,torch):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if args.mode=="full" else nullcontext()


def train_or_check(args,torch,dist,tr,rank):
    device=torch.device("cuda",rank)
    tok=tr.AutoTokenizer.from_pretrained(str(args.model),local_files_only=True,trust_remote_code=False)
    split=lesson.dataset()
    valid=encode_rows(tok,split["valid"])
    base=setup_base(args,torch,tr,rank,args.model)
    def score(net,rows):
        with amp(args,torch):
            return decode(torch,net,rows,device)
    baseline=score(base,valid)
    quant=quantization_record(base) if args.mode=="qlora" else None
    if rank==0 and quant:
        print(json.dumps(quant),flush=True)
    if args.check:
        record=verify(args.check,args.mode)
        if record["baseline"]["ids"]!=baseline["ids"] or quant!=record["quantization"]:
            raise ValueError("起点复测不符，请检查设备、基座和量化方式")
        if args.mode=="full":
            del base
            gc.collect()
            model=setup_base(args,torch,tr,rank,args.check)
        else:
            import peft
            model=peft.PeftModel.from_pretrained(base,str(args.check),is_trainable=False,
                                                  local_files_only=True)
        check=score(model,valid)
        if check["ids"]!=record["valid"]["ids"]:
            raise ValueError("重载后逐条验证集生成ID改变")
        held=encode_rows(tok,split["test"]) if args.test else []
        test_model=score(model,held) if held else None
        raw=None
        if held and args.mode=="full":
            del model
            gc.collect()
            raw=score(setup_base(args,torch,tr,rank,args.model),held)
        elif held:
            with model.disable_adapter():
                raw=score(model,held)
        print(json.dumps(dict(reloaded=check,test_base=raw,test_tuned=test_model)))
        return
    model,named=training_model(args,torch,base)
    if score(model,valid)["ids"]!=baseline["ids"]:
        raise ValueError("更新前生成ID已变化")
    params=[p for _,p in named]
    net=torch.nn.parallel.DistributedDataParallel(model,device_ids=[rank],broadcast_buffers=False) if args.cards>1 else model
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.,foreach=False)
    data=encode_rows(tok,split["train"])
    order=plan(args.cards)[rank]
    batches=[tuple(torch.tensor([data[i][2][j] for i in ids],device=device)
                   for j in range(3)) for ids in order]
    net.train()
    history=[]
    for step in range(1,args.steps+1):
        opt.zero_grad(set_to_none=True)
        if args.cards>1:
            dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        start=perf_counter()
        total=torch.zeros((),device=device)
        for j,(ids,mask,labels) in enumerate(batches):
            last=j+1==len(batches)
            with net.no_sync() if args.cards>1 and not last else nullcontext():
                with amp(args,torch):
                    # Each microbatch has exactly four active, shifted labels.
                    loss=net(input_ids=ids, attention_mask=mask, labels=labels,
                             use_cache=False).loss / len(batches)
                loss.backward()
                total+=loss.detach()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        summary=torch.tensor([perf_counter()-start,torch.cuda.max_memory_allocated(device)/2**30,
                              torch.cuda.max_memory_reserved(device)/2**30],device=device,dtype=torch.float64)
        if args.cards>1:
            dist.all_reduce(summary,op=dist.ReduceOp.MAX)
            dist.all_reduce(total)
        value=total.item()/args.cards
        sec,alloc,reserved=summary.tolist()
        if not math.isfinite(value) or sec<=0:
            raise ValueError("损失或耗时异常")
        event=dict(step=step,loss=value,pre_clip_norm=norm.item(),max_seconds=sec,
                   peak_allocated_gib=alloc,peak_reserved_gib=reserved,targets_per_sec=TARGETS/sec)
        history.append(event)
        if rank==0:
            print(json.dumps(event),flush=True)
    if rank==0:
        valid_result=score(model,valid)
        out=args.out
        out.mkdir(exist_ok=False)
        if args.mode=="full":
            model.save_pretrained(str(out),safe_serialization=True,max_shard_size="4GB")
        else:
            model.peft_config["default"].base_model_name_or_path=lesson.BASE
            model.save_pretrained(str(out),safe_serialization=True,save_embedding_layers=False)
        from importlib.metadata import version
        packages=["transformers","torch"]+([] if args.mode=="full" else ["peft"])
        if args.mode=="qlora":
            packages+=["bitsandbytes","accelerate"]
        record=dict(revision=lesson.REVISION,mode=args.mode,lr=args.lr,steps=history,
                    samples=64,active_targets=TARGETS,nonpad=sum(sum(item[2][1]) for item in data),
                    trainable=sum(p.numel() for p in params),micro=lesson.MICRO,
                    accumulation=len(order),gpu=args.gpu,cards=args.cards,seed=14,
                    versions={p:version(p) for p in packages},cuda=torch.version.cuda,
                    quantization=quant,baseline=baseline,valid=valid_result,hashes=snapshot(out,args.mode),
                    changes=compare_predictions(baseline["passed"],valid_result["passed"]))
        (out/"metrics.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({"baseline":baseline,"valid":valid_result}))
    if args.cards>1:
        dist.barrier()


def live(args):
    from collective_probe import launch_rank,check_devices
    if args.cards==1:
        if any(k in os.environ for k in ("RANK","LOCAL_RANK")) or os.environ.get("WORLD_SIZE","1")!="1":
            raise ValueError("单卡验证直接启动Python，不使用torchrun")
        rank=0
    else:
        rank=launch_rank(os.environ,args.cards)
    lesson.verify_snapshot(args.model)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    import torch
    import torch.distributed as dist
    import transformers
    check_devices(torch.cuda,args.cards,args.gpu)
    torch.cuda.set_device(rank)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("本课需支持BF16的已分配测试设备")
    torch.manual_seed(14)
    if args.cards>1:
        dist.init_process_group("nccl",timeout=timedelta(minutes=5))
    try:
        train_or_check(args,torch,dist,transformers,rank)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live",action="store_true")
    ap.add_argument("--mode",choices=MODES)
    ap.add_argument("--gpu",choices=["A100","H200"])
    ap.add_argument("--cards",type=int,choices=[1,2,4,8])
    ap.add_argument("--model",type=Path)
    ap.add_argument("--steps",type=int,choices=range(1,33),metavar="1..32")
    ap.add_argument("--lr",type=float)
    paths=ap.add_mutually_exclusive_group()
    paths.add_argument("--out",type=Path)
    paths.add_argument("--check",type=Path)
    ap.add_argument("--test",action="store_true")
    a=ap.parse_args()
    if not a.live:
        if any(v is not None and v is not False for v in vars(a).values()):
            ap.error("实机参数需要--live")
        print("仅推算，未加载模型或设备。计算精度见配套实验。")
        for k,b in zip(MODES,state_bytes()):
            print(k, "MiB", round(b/2**20,2))
        for n in (1,2,4,8):
            print("cards",n,"micro",lesson.MICRO,"accumulation",len(plan(n)[0]),"targets",TARGETS)
        return
    if not all((a.mode,a.gpu,a.cards,a.model,a.out or a.check)):
        ap.error("需要模式、型号、卡数、已有快照，以及--out或--check")
    if a.test and not a.check:
        ap.error("选定方案后才可在重载验证时指定--test")
    if a.check and (a.cards!=1 or a.lr is not None or a.steps is not None):
        ap.error("重载仅单卡，不接受训练参数")
    if a.out and (a.out.exists() or not a.out.parent.is_dir() or a.model.resolve() in a.out.resolve().parents):
        ap.error("请在快照外选择上级目录已存在的新目录")
    if a.lr is not None and not 0<a.lr<=.01:
        ap.error("教学学习率超出可用范围")
    a.lr=a.lr if a.lr is not None else (1e-5 if a.mode=="full" else 2e-4)
    a.steps=a.steps or 8
    try:
        live(a)
    except (ValueError,ImportError,OSError,KeyError) as e:
        ap.error(str(e))


if __name__=="__main__":
    main()

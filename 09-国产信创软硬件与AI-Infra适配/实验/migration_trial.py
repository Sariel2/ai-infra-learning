"""查件服务的离线迁移验收题。所有时延均为合成输入，无网络、模型或厂商依赖。"""
import argparse
from math import ceil

CASES = {"clean":"基准", "cast":"查询结果转整数", "template":"模板转整数",
         "stream":"漏掉结束事件", "slow":"尾部排队", "timeout":"最慢两条超时",
         "retry":"结果重复入账"}


def sample(case):
    """二十条请求在十秒内全部结算，按请求号排列。单条时延单位毫秒。"""
    if case not in CASES:
        raise ValueError("未知案例")
    rows=[]
    for i in range(20):
        expected = "0097" if i==0 else str(2000+i)
        query = str(int(expected)) if case=="cast" else expected
        prompt = str(int(query)) if case=="template" else query
        delay=100+10*i
        if case=="slow" and i>=18:
            delay+=300
        complete=not(case=="stream" and i==0)
        if case=="timeout" and i>=18:
            complete=False
            delay=None
        rows.append({"id":i+1,"expected":expected,"query":query,"prompt":prompt,
                     "answer":prompt if delay is not None else None,
                     "finish":complete, "ttft":delay,
                     "writes":2 if case=="retry" and i==0 else int(complete)})
    return rows


def issue(row):
    if row["query"]!=row["expected"]:
        return "查询结果"
    if row["prompt"]!=row["query"]:
        return "模板输入"
    if row["ttft"] is None:
        return "首段前超时"
    if row["answer"]!=row["expected"]:
        return "回答内容"
    if not row["finish"]:
        return "流式结束"
    if row["writes"]!=1:
        return "业务记账"
    return ""


def assess(case, budget=300):
    if budget not in (200,300,600):
        raise ValueError("本题只提供200、300、600毫秒三档")
    rows=sample(case)
    times=sorted(r["ttft"] for r in rows if r["ttft"] is not None)
    count=sum(not issue(r) for r in rows)
    useful=sum(not issue(r) and r["ttft"]<=budget for r in rows)
    p95=times[ceil(.95*len(times))-1]
    return {"case":case,"budget":budget,"count":count,"useful":useful,"rate":useful/10,
            "p95":p95,"observed":len(times),"passed":count==20 and useful>=19,
            "rows":[dict(r,fault=issue(r) or ("首段超预算" if r["ttft"]>budget else "")) for r in rows]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",choices=list(CASES)+["all"],default="all")
    parser.add_argument("--budget",type=int,choices=(200,300,600),default=300)
    args=parser.parse_args()
    for case in (CASES if args.case=="all" else [args.case]):
        r=assess(case,args.budget)
        bad=next((row for row in r["rows"] if row["fault"]),None)
        print(CASES[case], "首段样本",r["observed"],"P95",r["p95"],"业务正确",r["count"],
              "全项合格",r["useful"],"每秒",r["rate"],"通过" if r["passed"] else "待处理")
        if bad:
            print("首个问题",bad["id"],bad["fault"])

"""Recompute the included tables without torch, the trace archive, or a network connection."""
import csv
from decimal import Decimal
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def require(ok, context):
    if not ok:
        raise ValueError(context)


def rows(name):
    with (HERE / (name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def close(actual, expected, context):
    require(isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=0.00000051),
            (context,actual,expected))


def main():
    for line in (HERE/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ",1)
        require(Path(name).name==name, name)
        # Windows checkouts may represent LF as CRLF.
        payload = (HERE/name).read_text(encoding="utf-8").encode()
        require(sha256(payload).hexdigest()==digest,name)

    info = json.loads((HERE/"summary.json").read_text(encoding="utf-8"))
    pairs = rows("steady")
    require(len(pairs)==8,"four pairs")
    times = {}
    for r in pairs:
        pair, arm = int(r["pair"]),r["arm"]
        require(r["order"]==("ab" if pair%2 else "ba"),(pair,arm))
        elapsed = max(float(r[f"rank{i}_s"]) for i in (0,1))
        times[pair,arm] = elapsed*1000/50
        close(r["ms"],times[pair,arm],"step time")
        close(r["sps"],2048*50/elapsed,"samples/s")
    baseline=median(times[p,"a"] for p in range(1,5))
    ratio=median(times[p,"a"]/times[p,"b"] for p in range(1,5))
    target=baseline/10
    close(info["measured_baseline_median_ms"],baseline,"denominator")
    close(info["measured_direct_ratio_median"],ratio,"paired median")
    close(info["target_ceiling_ms"],target,"10x budget")

    roles=rows("roles")
    require(len(roles)==36 and len({(r["phase"],r["offset"]) for r in roles})==36,"roles")
    require(sum(int(r["observations"]) for r in roles)==12096 and
            sum(int(r["pmu_valid"]) for r in roles)==12095,"coverage")
    phases={phase:28*sum(int(r["mac"]) for r in roles if r["phase"]==phase)
            for phase in ("original","replay","backward")}
    mac=sum(phases.values())
    expect=(163840*3*1024**2+32768*1024*(6144+32)+2*1024*16*32**2*128)*28
    require(phases==info["per_chip_per_step_mac"] and mac==4*expect==info["all_mac"],"logical work")
    kv=28*sum(int(r["mac"]) for r in roles if r["phase"]=="original" and r["role"] in ("K","V"))
    require(kv==info["removed_original_KV_mac"] and mac-kv==info["q_accounted_mac"],"KV")
    close(info["all_tflops"],mac*2e-12,"all logical TFLOP")
    close(info["q_accounted_tflops"],(mac-kv)*2e-12,"Q logical TFLOP")
    steps=rows("steps")
    require(len(steps)==36 and sum(r["level"]=="0" for r in steps)==24,"steps")
    for r in steps:
        require(int(r["encoder_mac"])==mac and int(r["all_matrix"])==1008,"inventory")
        require((int(r["main_gmm"]),int(r["replay_gmm"]))==
                ((224,0) if r["arm"]=="a" else (168,56)),"GMM streams")
        t = [int(r[k+"_ns"]) for k in ("fwd_begin","fwd_end","later_begin","later_end","adam","cast_end")]
        require(t==sorted(t),"phase collision")
    counters=rows("pmu")
    complete=[]
    missing=[]
    for r in counters:
        cycles=float(r["valid_mac_ms"])*20*1.65e6
        eff=int(r["valid_logical_mac"])/cycles
        require(abs(eff-float(r["effective_mac_per_mac_cycle"]))<0.00006, "PMU")
        if r["section"]=="all":
            require(int(r["all_logical_mac"])==mac,"PMU work")
            if r["n"]==r["valid"]:
                complete.append(float(r["valid_mac_ms"]))
            else:
                missing.append((r["run"],r["card"],r["step"],r["missed_tasks"]))
    require(len(complete)==11 and complete==info["complete_steps_mac_ms"] and
            missing==[("db","7","4","42093")],"PMU coverage")

    picks=rows("minima")
    require(len(picks)==48 and sum(int(r["observations"]) for r in picks)==30960,"positions")
    for r in picks:
        require(int(r["observations"])==24*int(r["per_step"]),"position sample size")
        close(r["minimum_ms"],int(r["duration_ns"])*int(r["per_step"])/1e6,"minimum")
    def total(predicate):
        return float(sum(Decimal(r["minimum_ms"]) for r in picks if predicate(r)))
    E=total(lambda r:r["offset"] in "-6 -2 -1 1 2 4 8 9 10".split())
    S=total(lambda r:r["segment"] not in ("query_norm","query_cos","softmax","update"))
    Q=total(lambda r:r["segment"]!="update")
    U=total(lambda r:r["segment"]=="update")
    for name,v in (("expert",E),("shared",S),("vector",Q),("update",U)):
        close(info[name+"_minimum_sum_ms"],v,name)
    def matrix(n,p):
        return n*1000/(20*1.65e9*p)
    scenarios = rows("sensitivity")
    require(len({(r["mac_per_cycle"],r["vector_speed"]) for r in scenarios})==70,"scenarios")
    for r in scenarios:
        p,v=float(r["mac_per_cycle"]),float(r["vector_speed"])
        all_ms,q_ms=matrix(mac,p),matrix(mac-kv,p)
        e,s,q=all_ms+E/v,all_ms+S/v,q_ms+Q/v
        t=max(e,s,q)
        expected=dict(every_matrix_ms=all_ms,q_matrix_ms=q_ms,expert_only_ms=e,
            expert_only_cap_x=baseline/e,shared_ms=s,shared_cap_x=baseline/s,q_ms=q,
            q_vectors_ms=Q/v,post_update_ms=U/v,no_update_min_ms=t,no_update_cap_x=baseline/t,
            with_update_min_ms=t+U/v,with_update_cap_x=baseline/(t+U/v))
        for name,val in expected.items():
            close(r[name],val,(p,v,name))
    for field,value in (("all_mac_per_cycle_required",matrix(mac,1)/target),
            ("required_expert_speed_when_8192",E/(target-matrix(mac,8192))),
            ("required_shared_speed_when_8192",S/(target-matrix(mac,8192))),
            ("required_speed_over_minima_when_8192_no_update",Q/(target-matrix(mac-kv,8192))),
            ("required_speed_over_minima_when_8192_with_update",(Q+U)/(target-matrix(mac-kv,8192))),
            ("required_mac_rate_if_vectors_4x_with_update",matrix(mac-kv,1)/(target-(Q+U)/4))):
        close(info[field],value,field)
    print(f"PASS 4 pairs, 36 rank steps, 70 scenarios. Observed {ratio:.6f}x. Target budget {target:.6f} ms.")


if __name__=="__main__":
    main()

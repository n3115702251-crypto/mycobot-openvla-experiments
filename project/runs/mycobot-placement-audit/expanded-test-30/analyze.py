"""Classify the first unmet milestone from observed object motion and executed commands."""
from argparse import ArgumentParser
from collections import Counter
from math import dist
from pathlib import Path
import json
import statistics

LIFT_M = .025
FORWARD_M = .030
LIFT_ACTION_M = .008
DESCENT_ACTION_M = -.006


def first(rows, predicate):
    return next((s for s in rows if predicate(s)), None)


def timing(row):
    return None if row is None else round(row["timestamp"],3)


def summarize(case):
    if case["status"]!="complete":
        return {"shape":case["shape"],"seed":case["seed"],"appearance":case["appearance"],
                "outcome":"evaluation_error"}
    e=json.loads(Path(case["episode"]).read_text())
    steps=e["steps"]
    if any(abs(y["timestamp"]-x["timestamp"]-.2)>1e-6 for x,y in zip(steps,steps[1:])):
        raise ValueError(f"Unexpected control interval in {case['episode']}")
    frames=[x for x in steps if "policy" in x]
    valid_commands=[x for x in frames if not x["terminal"]]
    a,g=e["start_m"],e["goal_m"]
    d=dist(a[:2],g[:2])
    axis=[(g[i]-a[i])/d for i in range(2)]
    def forward(obj):
        return sum((obj[i]-a[i])*axis[i] for i in range(2))
    close=first(valid_commands,lambda s:s["action"][6]==0)
    closed=[] if close is None else [s for s in valid_commands if s["timestamp"]>=close["timestamp"] and s["action"][6]==0]
    requested_lift=first(closed,lambda s:s["policy"]["requested_action"][2]>=LIFT_ACTION_M)
    first_lift=first(frames,lambda s:s["policy"]["object_m"][2]-a[2]>=LIFT_M)
    post=[] if first_lift is None else [s for s in frames if s["timestamp"]>=first_lift["timestamp"]]
    carry=first(post,lambda s:forward(s["policy"]["object_m"])>=FORWARD_M and s["policy"]["object_m"][2]-a[2]>=.015)
    above=first(post,lambda s:s["policy"]["inside_goal"] and s["policy"]["object_m"][2]-g[2]>=.020)
    descent=None if above is None else first(
        post,lambda s:s["timestamp"]>=above["timestamp"] and s["policy"]["inside_goal"]
        and s["action"][2]<=DESCENT_ACTION_M)
    at_rest=first(post,lambda s:s["policy"]["inside_goal"] and s["policy"]["resting"])
    open_command=first(post,lambda s:not s["terminal"] and s["action"][6]==1)
    opened=None if open_command is None else first(post,lambda s:s["timestamp"]>=open_command["timestamp"]
                                                     and s["policy"]["gripper_open"])
    terminal=frames[-1]["policy"]
    last_object=terminal["object_m"]
    close_height=None if close is None else close["tcp"][2]
    tool_rise=max((s["tcp"][2]-close_height for s in closed),default=0) if close is not None else 0
    max_requested_lift=max((s["policy"]["requested_action"][2] for s in closed),default=0)
    close_to_lift=None if first_lift is None or close is None else round(first_lift["timestamp"]-close["timestamp"],3)
    above_to_descend=None if above is None or descent is None else round(descent["timestamp"]-above["timestamp"],3)
    stop=e.get("workspace_stop")
    if case["success"]:
        outcome="success"
    elif case["reason"]=="policy_target_outside_workspace":
        stage="approach" if close is None else "grasp_or_lift" if first_lift is None else "carry_or_place"
        outcome="workspace_"+stage
    elif case["reason"]=="policy_ik_failed":
        outcome="ik_failure"
    elif close is None:
        outcome="close_not_commanded"
    elif first_lift is None:
        if tool_rise>=LIFT_M:
            outcome="tool_rose_object_did_not"
        else:
            outcome="lift_small_commands" if requested_lift is None else "lift_incomplete_after_command"
    elif above is None and at_rest is None:
        outcome="carry_did_not_reach_target" if carry is not None else "no_effective_carry"
    elif above is not None and descent is None and at_rest is None and opened is None:
        outcome="hover_no_descent"
    elif opened is not None and not terminal["inside_goal"]:
        outcome="released_outside_target"
    elif at_rest is None:
        outcome="descent_or_landing_incomplete"
    elif opened is None:
        outcome="release_not_verified"
    else:
        outcome="resting_or_settle_not_verified"
    return {"shape":case["shape"],"seed":case["seed"],"appearance":case["appearance"],
            "outcome":outcome,"reason":case["reason"],"episode":case["episode"],
            "elapsed_s":case["sim_seconds"],"close_s":timing(close),
            "first_lift_command_s":timing(requested_lift),"first_lift_s":timing(first_lift),
            "close_to_lift_s":close_to_lift,"carry_s":timing(carry),"above_goal_s":timing(above),
            "descent_s":timing(descent),"above_to_descend_s":above_to_descend,
            "resting_in_goal_s":timing(at_rest),"open_command_s":timing(open_command),
            "measured_open_s":timing(opened),"maximum_object_lift_mm":round(case["max_lift_m"]*1000,3),
            "maximum_tool_rise_while_closed_mm":round(max(tool_rise,0)*1000,3),
            "max_requested_up_mm":round(max_requested_lift*1000,3),
            "terminal_object_error_mm":[round(1000*(x-y),3) for x,y in zip(last_object,g)],
            "floor_projections":case["projected_steps"],"workspace_stop":stop}


def group(rows):
    lifts=[r["close_to_lift_s"] for r in rows if r.get("close_to_lift_s") is not None]
    desc=[r["above_to_descend_s"] for r in rows if r.get("above_to_descend_s") is not None]
    count=sum(r["outcome"]=="success" for r in rows)
    return {"cases":len(rows),"successes":count,
            "outcomes":dict(Counter(r["outcome"] for r in rows)),
            "stages":{k:sum(r.get(k+"_s") is not None for r in rows) for k in
                      ("close","first_lift","carry","above_goal","descent","resting_in_goal","measured_open")},
            "median_close_to_lift_s":None if not lifts else statistics.median(lifts),
            "lift_delays_over_2s":sum(x>2.0 for x in lifts),
            "median_above_goal_to_descent_s":None if not desc else statistics.median(desc),
            "floor_projected_steps":sum(r.get("floor_projections",0) for r in rows)}


def main():
    cli=ArgumentParser()
    cli.add_argument("summary",type=Path)
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    source=json.loads(args.summary.read_text())
    rows=[summarize(row) for row in source["results"]]
    report={"checkpoint":source["checkpoint"],"horizon_seconds":source["horizon_seconds"],
            "floor_margin_m":source["floor_margin_m"],"thresholds":{"lift_mm":25,"carry_forward_mm":30,
            "lift_request_mm":8,"descent_request_mm":-6,"late_lift_s_after_close":2.0},
            "all":group(rows),
            "by_shape":{k:group([r for r in rows if r["shape"]==k]) for k in ("cube","box","cylinder")},
            "by_appearance":{k:group([r for r in rows if r["appearance"]==k]) for k in ("nominal","everyday")},
            "cases":rows}
    if args.output:
        temp=args.output.with_suffix(".json.partial")
        temp.write_text(json.dumps(report,indent=2)+"\n")
        temp.replace(args.output)
    print(json.dumps({k:v for k,v in report.items() if k!="cases"},indent=2))
    for row in rows:
        if row["outcome"]!="success":
            print(row["shape"],row["seed"],row["outcome"],row.get("close_to_lift_s"),
                  row.get("maximum_object_lift_mm"),row.get("max_requested_up_mm"),row.get("terminal_object_error_mm"))


if __name__=="__main__":
    main()

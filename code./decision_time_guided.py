"""Decision time per task, one CPU core, 3 episodes after a warm-up episode. python decision_time_guided.py <main models>"""
import sys, time, numpy as np, torch
sys.argv=[sys.argv[0],sys.argv[1],'guided/models','0','/tmp']
src=open('robustness_guided.py').read().split('S = [')[0]; exec(src)
for n in ["Guided DQN","AW-DQN","DQN-Def","Backlog-aware","Greedy cost"]:
    t=[]
    for e in range(4):
        env=E.EdgeFogEnv(300,load="Medium"); env.reset(seed=95000+e); done=False
        while not done:
            s=time.perf_counter_ns(); a=P[n][0](env); u=time.perf_counter_ns()-s
            if e: t.append(u/1000)
            _,_,done,_,_=env.step(a)
    print(n, round(np.mean(t),1), round(np.percentile(t,99),1))

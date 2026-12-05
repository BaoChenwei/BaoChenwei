"""Probe every trained destination network on the same star-ego fixture."""
import json
from pathlib import Path
import sys
import os
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'source_snapshot'))
import torch
import pandas as pd
from ablation_model import AblationGAT

torch.set_num_threads(1)
manifest=json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
n=66
def fixture(destination):
    center=(destination+1)%n
    observed=[center,*[(center+j)%n for j in (1,2,3)]]
    x=torch.zeros(1,n+1,dtype=torch.double);x[0,center]=1
    adj=torch.zeros(1,n,n,dtype=torch.bool)
    for j in observed[1:]:adj[0,center,j]=adj[0,j,center]=True
    delay=adj[...,None].double()*.3
    queues=torch.zeros(1,n,2,dtype=torch.double)
    queues[0,observed,:]=torch.tensor([[.2,.1],[.1,.2],[.3,.2],[.2,.3]],dtype=torch.double)
    # Keep the combined queue fraction below capacity in both perturbations.
    neighbor=queues.clone();neighbor[0,observed[1],:]+=torch.tensor([.2,.1],dtype=torch.double)
    current=queues.clone();current[0,center,:]+=torch.tensor([.2,.1],dtype=torch.double)
    return x,adj,delay,queues,neighbor,current
rows=[]
for seed in manifest['seeds']:
    for variant in manifest['variants']:
        state=torch.load(HERE/f'{variant}_seed{seed}/checkpoint.pt',map_location='cpu',weights_only=True)
        model=AblationGAT(n,1,variant).double().eval()
        trace=[]
        hook=model.tanh.register_forward_pre_hook(lambda module,args:trace.append(args[0].detach().clone()))
        for dest,weights in enumerate(state['policies']):
            assert all(torch.isfinite(value).all() for value in weights.values()), 'Non-finite trained weights'
            model.load_state_dict(weights)
            x,adj,delay,queues,neighbor,current=fixture(dest)
            trace.clear()
            with torch.no_grad():
                base=model(x,adj,queues,delay)
                assert torch.isfinite(base).all(), 'Non-finite trained output'
                neighbor_delta=(model(x,adj,neighbor,delay)-base).abs().max().item()
                current_delta=(model(x,adj,current,delay)-base).abs().max().item()
            rows.append(dict(variant=variant,seed=seed,destination=dest,
                neighbor_queue_delta=neighbor_delta,current_queue_delta=current_delta,
                neighbor_pre_tanh_delta=(trace[1]-trace[0]).abs().max().item(),
                current_pre_tanh_delta=(trace[2]-trace[0]).abs().max().item(),
                neighbor_post_tanh_delta=(trace[1].tanh()-trace[0].tanh()).abs().max().item(),
                saturated_hidden_fraction=(trace[0].abs()>10).double().mean().item()))
        hook.remove()
df=pd.DataFrame(rows)
df.to_csv(HERE/'trained_star_sensitivity.csv',index=False,encoding='utf-8-sig')
summary=df.groupby('variant')[['neighbor_queue_delta','current_queue_delta']].agg(['min','median','max'])
summary.to_csv(HERE/'trained_star_sensitivity_summary.csv',encoding='utf-8-sig')
counts=df.assign(neighbor_insensitive=df.neighbor_queue_delta<1e-9,
                 current_insensitive=df.current_queue_delta<1e-9).groupby('variant')[['neighbor_insensitive','current_insensitive']].sum()
counts.to_csv(HERE/'trained_star_insensitive_counts.csv',encoding='utf-8-sig')
report_path=HERE/'REPORT.md'
if report_path.exists():
    marker='\n\n## 训练后信息传递检查'
    text=report_path.read_text(encoding='utf-8').split(marker)[0]
    lines=[marker,'',
        '对每个种子的全部 66 个目标网络，在匹配的星形一跳子图上关闭 Dropout，用 float64 检查。',
        '每个目标选取不同于目的节点的中心节点；三种结构使用相同的节点 ID 与队列状态。',
        '扰动为发送队列比例增加 0.2、接收队列比例增加 0.1；扰动后总队列比例低于容量。',
        '最大动作 Q 变化小于 1e-9 记为在该测试输入上不敏感。不能将单个测试点的不敏感推广为所有输入均不敏感。','',
        '| 结构 | 被测网络数 | 邻居扰动不敏感数 | 自身扰动不敏感数 |',
        '|---|---:|---:|---:|']
    for variant in manifest['variants']:
        total=int((df.variant==variant).sum())
        lines.append(f'| {variant} | {total} | {int(counts.loc[variant,"neighbor_insensitive"])} | {int(counts.loc[variant,"current_insensitive"])} |')
    report_path.write_text(text+'\n'.join(lines),encoding='utf-8')
print(summary.to_string())
print(counts.to_string())
diagnostics=df.assign(neighbor_blocked_at_tanh=(df.neighbor_pre_tanh_delta>1e-8)&(df.neighbor_post_tanh_delta<1e-12),
                      current_pre_tanh_insensitive=df.current_pre_tanh_delta<1e-9).groupby('variant').agg(
    median_saturated_hidden_fraction=('saturated_hidden_fraction','median'),
    neighbor_blocked_at_tanh_count=('neighbor_blocked_at_tanh','sum'),
    current_pre_tanh_insensitive_count=('current_pre_tanh_insensitive','sum'))
diagnostics.to_csv(HERE/'trained_saturation_diagnostics.csv',encoding='utf-8-sig')
print(diagnostics.to_string())

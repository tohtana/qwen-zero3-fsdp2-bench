from pathlib import Path

s = Path("bench_zero_stages_probe.py").read_text()
pos = s.index("    prof_result = None")
s = (
    s[:pos]
    + """    from collections import defaultdict
    from time import thread_time_ns,perf_counter_ns
    stats=defaultdict(lambda:[0,0.,0.])
    offload=engine.optimizer.parameter_offload
    def wrap(fn,name):
        def record(*args,**kwargs):
            begin=perf_counter_ns()
            cpu=thread_time_ns()
            result=fn(*args,**kwargs)
            cpu=thread_time_ns()-cpu
            wall=perf_counter_ns()-begin
            row=stats[name]
            row[0]+=1
            row[1]+=wall*1e-6
            row[2]+=cpu*1e-6
            return result
        return record
    for phase in ('forward','backward'):
        for when in ('pre','post'):
            name=f'{when}_sub_module_{phase}_function'
            setattr(offload,name,wrap(getattr(offload,name),name))
    phases=[torch.cuda.Event(enable_timing=True) for i in range(4)]
    rows=[]
    for i in range(11):
        batch=synthetic_batch(args.micro_batch,args.seq_len,vocab,device)
        torch.cuda.synchronize()
        start=time.perf_counter()
        phases[0].record()
        loss=engine(**batch).loss
        phases[1].record()
        engine.backward(loss)
        phases[2].record()
        engine.step()
        phases[3].record()
        torch.cuda.synchronize()
        ms=1000*(time.perf_counter()-start)
        assert math.isfinite(loss.item())
        rows.append(dict(total=ms,phases=[a.elapsed_time(b) for a,b in zip(phases,phases[1:])],hooks=dict(stats)))
        stats.clear()
    Path(prefix+'.light').write_text(json.dumps(rows[1:]))
"""
    + s[pos:]
)
Path("bench_light.py").write_text(s)

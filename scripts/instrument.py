from pathlib import Path

for name in ("bench_zero_stages", "bench_fsdp"):
    ds = "zero" in name
    src = Path(name + ".py").read_text()
    src = src.replace("    t_build =", "    torch.manual_seed(1234)\n    t_build =")
    assert "manual_seed(1234)" in src
    src = src.replace(
        "    engine, _, _, _ =",
        """    import os
    if os.getenv("LEAF"):
        from deepspeed.utils import set_z3_leaf_modules
        leaf = set_z3_leaf_modules(model, [type(model.model.layers[0])])
        log(f"leaf count {len(leaf)}")
    ds_config["zero_optimization"].update(json.loads(os.getenv("TUNE","{}")))
    if os.getenv("NOGC"):
        model.gradient_checkpointing_disable()
    engine, _, _, _ =""",
    )
    src = src.replace(
        "    apply_fsdp2(model, dtype, reshard=args",
        """    import os
    if os.getenv("MATCH"):
        model.float()
    if os.getenv("NOGC"):
        model.gradient_checkpointing_disable()
    apply_fsdp2(model, dtype, reshard=args""",
    )
    import re

    src = re.sub(
        r"(?m)^( +)optim.step\(\)",
        r'\1if os.getenv("MATCH"):\n\1    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)\n\1optim.step()',
        src,
    )
    param = "p.ds_tensor" if ds else "p.to_local()"
    opt = "engine.optimizer.optimizer" if ds else "optim"
    src = src.replace(
        "    step_times:",
        """    from pathlib import Path
    import math
    outdir = Path("/work/artifacts")
    torch.cuda.manual_seed(9000+rank())
    losses = []
    def snapshot():
        with torch.no_grad():
            return torch.cat([("""
        + param
        + """).detach().view(-1)[::max(1,("""
        + param
        + """).numel()//64)][:64] for p in model.parameters()]).cpu().float()
    initial = snapshot()
    step_times:""",
    )
    src = src.replace(
        "            if step >= args.warmup:",
        """            losses.append(loss.item())
            assert math.isfinite(losses[-1])
            if step == args.warmup-1:
                cold = torch.cuda.max_memory_allocated(device)/1024**3
                torch.cuda.reset_peak_memory_stats(device)
            if step >= args.warmup:""",
    )
    src = src.replace(
        "    prof_result = None",
        """    assert not oom
    final = snapshot()
    assert torch.isfinite(final).all() and not torch.equal(initial, final)
    optimizer = """
        + opt
        + """
    state_dtypes = sorted({str(v.dtype) for st in optimizer.state.values() for k,v in st.items() if k=='exp_avg'})
    prefix = str(outdir / (args.tag+"-"+str(rank())))
    import numpy as np
    np.savez_compressed(prefix,initial=initial.numpy(),final=final.numpy())
    Path(prefix+".json").write_text(json.dumps(dict(loss=losses,times=step_times,alloc=peak_alloc,cold=cold,res=peak_reserved,adam=state_dtypes,optim=type(optimizer).__name__)))
    prof_result = None""",
    )
    src = src.replace("in range(5):", "in range(1):").replace("(5 steps)", "(1 step)")
    start = src.index("                batch = synthetic_batch")
    stop = src.index("        prof_result = nccl_share")
    window = src[start:stop]
    measured = window
    for line, label in [
        ("loss = engine(**batch).loss", "forward"),
        ("loss = model(**batch).loss", "forward"),
        ("loss.backward()", "backward"),
        ("engine.backward(loss)", "backward"),
        ("optim.step()", "update"),
        ("engine.step()", "update"),
    ]:
        measured = measured.replace(
            "                " + line,
            '                with torch.profiler.record_function("phase_'
            + label
            + '"):\n                    '
            + line,
        )
    src = (
        src[:start]
        + measured
        + """        if rank()==0:
            import subprocess
            prof.export_chrome_trace(prefix+".trace")
            subprocess.run(["gzip","-1",prefix+".trace"],check=True)
        torch.distributed.barrier()
        import cProfile
        with cProfile.Profile() as cpu:
            for _ in range(1):
"""
        + window
        + """        if rank()==0:
            cpu.dump_stats(prefix+".pstats")
"""
        + src[stop:]
    )
    if ds:
        pos = src.index("        prof_result = nccl_share")
        src = (
            src[:pos]
            + """        from hookwatch import watch
        hooks=watch(engine.optimizer.parameter_offload)
        torch.distributed.barrier()
        for i in range(3):
            batch = synthetic_batch(args.micro_batch,args.seq_len,vocab,device)
            torch.cuda.synchronize()
            t0=time.perf_counter()
            loss=engine(**batch).loss
            engine.backward(loss)
            engine.step()
            torch.cuda.synchronize()
            with open(prefix+'.hooks','a') as file:
                print(json.dumps(dict(ms=(time.perf_counter()-t0)*1000,hooks=hooks)),file=file)
            hooks.clear()
"""
            + src[pos:]
        )
    src = src.replace(
        "    model = build_model(args.model, dtype, random_init=not args.real_weights)",
        """    import os
    def seeded_model():
        cache = '/dev/shm/seed1234.pt'
        if os.path.isfile(cache):
            return torch.load(cache,weights_only=False,mmap=True)
        m=build_model(args.model, dtype, random_init=True)
        if rank()==0:
            torch.save(m,cache+'.tmp')
            os.rename(cache+'.tmp',cache)
        return m
    model = seeded_model()""",
    )
    compile(src, name, "exec")
    Path(name + "_probe.py").write_text(src)

from time import perf_counter_ns
from collections import defaultdict
def watch(offload):
    stats=defaultdict(lambda:[0,0.])
    def wrap(name,fn):
        def record(*args,**kw):
            begin=perf_counter_ns()
            result=fn(*args,**kw)
            s=stats[name]
            s[0]+=1
            s[1]+=(perf_counter_ns()-begin)/1e6
            return result
        return record
    for part in ('forward','backward'):
        for when in ('pre','post'):
            name=f'{when}_sub_module_{part}_function'
            setattr(offload,name,wrap(name,getattr(offload,name)))
    return stats

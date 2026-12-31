"""Static contraction graph and schedule descriptors. No GPU or tensor allocations."""
from math import prod

from .joint import workspace_bytes


def describe(candidate, l2_bytes):
    p = candidate.schedule
    dims, inputs, output = p.signature
    dims, labels = dict(dims), dict(inputs)
    codes = {}
    def axes(ids):
        return [codes.setdefault(i,len(codes)) for i in ids]
    graph = [[axes(ids) for _,ids in inputs], axes(output)]
    sizes = [dims[i] for i in codes]
    refs = {name:i for i,(name,_) in enumerate(inputs)}
    def size(ids):
        return prod(dims[i] for i in ids)
    half = candidate.precision == "fp16"
    item = 2 if half else 4
    casts = 6*(sum(size(ids) for _,ids in inputs)+size(output)) if half else 0
    steps = []
    for s in p.steps:
        a,b = labels[s.left], labels[s.right]
        z = tuple(s.output_indices)
        repeat = p.tiles if p.axis in z else 1
        sets = [set(a),set(b),set(z)]
        batch = sets[0] & sets[1] & sets[2]
        reduce = (sets[0] | sets[1])-sets[2]
        traffic = item*sum(size(ids)*(1 if p.axis in ids else repeat) for ids in (a,b,z))
        active = item*sum(size(ids)*p.width//dims[p.axis] if p.axis in ids else size(ids)
                          for ids in (a,b,z))
        steps.append(dict(parents=[refs[s.left],refs[s.right]], output=axes(z),
                          batch=size(batch), reduction=size(reduce), repeat=repeat,
                          flops=2*size(sets[0]|sets[1]), logical_bytes=traffic,
                          working_l2=active/l2_bytes))
        refs[s.output] = len(refs)
        labels[s.output] = z
    return dict(graph=graph, sizes=sizes, steps=steps, precision=candidate.precision,
                sms=candidate.sms, placement=candidate.placement,
                axis=codes.get(p.axis), width=p.width, cast_bytes=casts,
                workspace=workspace_bytes(candidate), flops=sum(s["flops"] for s in steps),
                logical_bytes=casts+sum(s["logical_bytes"] for s in steps),
                calls=sum(s["repeat"] for s in steps)+(len(inputs)+1 if half else 0))

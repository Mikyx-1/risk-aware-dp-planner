"""Vectorized implementation of the released geometric SIM filter.

This accelerates the reference algorithm; it does not propose a better filter.
Its control flow, candidate ordering, floating-point accumulation order, and
the source's border test are retained. No random draws are used.
"""
import numpy as np


def distance_row(env, paths, reference):
    """Source view_distance_with_cosine(p, reference)[0] for every p."""
    if not paths:
        return np.empty(0,dtype=np.float64)
    lengths=np.asarray([len(p) for p in paths],dtype=np.int64)
    if np.any(lengths<2) or len(reference)<2:
        raise ValueError("Source similarity requires paths with transitions")
    longest=max(int(lengths.max()),len(reference))
    raw=np.asarray([list(p)+[p[-1]]*(longest-len(p)) for p in paths],dtype=np.int64)
    ref=np.asarray(list(reference)+[reference[-1]]*(longest-len(reference)),dtype=np.int64)
    delta=raw[:,1:]-raw[:,:1]
    ref_delta=ref[1:]-ref[:1]
    dot=np.sum(delta*ref_delta[None],axis=2)
    norm=np.linalg.norm(delta,axis=2)
    ref_norm=np.linalg.norm(ref_delta,axis=1)
    with np.errstate(divide='ignore',invalid='ignore'):
        cosine=dot/(norm*ref_norm[None])
    cosine_cost=-cosine+1
    # Source distance is between absolute positions, not start-relative ones.
    distance=(2/(env.height+env.width))*np.sum(np.abs(raw[:,1:]-ref[None,1:]),axis=2)
    costs=np.minimum(cosine_cost,distance)
    # Python sum of numpy.float64 values adds from left to right. np.sum uses
    # a different reduction on long rows; cumsum retains the source order.
    accumulated=np.cumsum(costs,axis=1)
    steps=np.maximum(lengths,len(reference))-1
    return accumulated[np.arange(len(paths)),steps-1]/steps


def geometric_filter(env,path_set,beta=.5):
    """SIM's exact ordered selection with batched distance-row evaluation."""
    if not path_set:
        return []
    min_length=min(len(path) for path in path_set)
    base_paths=[path for path in path_set if len(path)==min_length]
    verge=[]
    for path in base_paths:
        count=0
        for point in path:
            if 0 in point or (hasattr(env,'size') and env.size[0]-1 in point):
                count+=1
        verge.append(count)
    max_verge=max(verge)
    base_paths=[path for path,vp in zip(base_paths,verge) if vp==max_verge]
    better_path=base_paths.copy()
    remaining=[p for p in path_set if p not in better_path]
    if not remaining:
        return better_path
    values=np.array([distance_row(env,remaining,bp) for bp in better_path])
    while len(remaining)>1:
        mean=np.mean(values,axis=1,keepdims=True)
        mask=np.all(values>=beta*mean,axis=0)
        indices=np.where(mask)[0]
        if indices.size==0:
            break
        remaining=[remaining[i] for i in indices]
        values=values[:,indices]
        minimum=np.min(values,axis=0)
        best=np.argmax(minimum)
        selected=remaining[best]
        better_path.append(selected)
        remaining.pop(best)
        values=np.delete(values,best,axis=1)
        new_row=distance_row(env,remaining,selected)
        values=np.vstack([values,new_row]) if values.size else new_row.reshape(1,-1)
    return better_path

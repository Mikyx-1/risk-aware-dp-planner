"""Vectorized implementation of the released geometric SIM filter.

The default preserves source control flow, ordering, floating-point accumulation
and its border test exactly. The separately identified repaired profile checks
the final candidate and uses both dimensions for rectangular borders. Neither
profile changes geometric distances or uses random draws.
"""
import numpy as np


def _encode_paths(paths, longest):
    raw=np.asarray([list(p)+[p[-1]]*(longest-len(p)) for p in paths],dtype=np.int64)
    delta=raw[:,1:]-raw[:,:1]
    return raw,delta,np.linalg.norm(delta,axis=2)


def _encoded_distance_row(env, raw, delta, norm, lengths, reference, ref_delta, ref_norm, ref_length):
    if not len(raw):
        return np.empty(0,dtype=np.float64)
    dot=np.sum(delta*ref_delta[None],axis=2)
    with np.errstate(divide='ignore',invalid='ignore'):
        cosine=dot/(norm*ref_norm[None])
    cosine_cost=-cosine+1
    distance=(2/(env.height+env.width))*np.sum(np.abs(raw[:,1:]-reference[None,1:]),axis=2)
    costs=np.minimum(cosine_cost,distance)
    accumulated=np.cumsum(costs,axis=1)
    steps=np.maximum(lengths,ref_length)-1
    return accumulated[np.arange(len(raw)),steps-1]/steps


def distance_row(env, paths, reference):
    """Source view_distance_with_cosine(p, reference)[0] for every p."""
    if not paths:
        return np.empty(0,dtype=np.float64)
    lengths=np.asarray([len(p) for p in paths],dtype=np.int64)
    if np.any(lengths<2) or len(reference)<2:
        raise ValueError("Source similarity requires paths with transitions")
    longest=max(int(lengths.max()),len(reference))
    raw,delta,norm=_encode_paths(paths,longest)
    ref,ref_delta,ref_norm=_encode_paths([reference],longest)
    return _encoded_distance_row(env,raw,delta,norm,lengths,
                                 ref[0],ref_delta[0],ref_norm[0],len(reference))


def geometric_filter(env,path_set,beta=.5,*,repaired=False):
    """Batched SIM selection, with explicit opt-in control-flow repairs."""
    if not path_set:
        return []
    min_length=min(len(path) for path in path_set)
    base_paths=[path for path in path_set if len(path)==min_length]
    verge=[]
    for path in base_paths:
        count=0
        for point in path:
            border=(point[0] in (0,env.width-1) or point[1] in (0,env.height-1)
                    if repaired else
                    0 in point or (hasattr(env,'size') and env.size[0]-1 in point))
            if border:
                count+=1
        verge.append(count)
    max_verge=max(verge)
    base_paths=[path for path,vp in zip(base_paths,verge) if vp==max_verge]
    better_path=base_paths.copy()
    remaining=[p for p in path_set if p not in better_path]
    if not remaining:
        return better_path
    # Encode once: selected references repeatedly compare the same candidates.
    # Padding beyond each pair's true length is ignored by the same cumulative
    # reduction/index used by distance_row, retaining source addition order.
    longest=max(map(len,path_set))
    if min_length<2:
        raise ValueError("Source similarity requires paths with transitions")
    raw,delta,norm=_encode_paths(remaining,longest)
    lengths=np.asarray([len(p) for p in remaining],dtype=np.int64)
    refs,ref_delta,ref_norm=_encode_paths(better_path,longest)
    values=np.array([_encoded_distance_row(env,raw,delta,norm,lengths,
        refs[i],ref_delta[i],ref_norm[i],len(bp)) for i,bp in enumerate(better_path)])
    while len(remaining)>(0 if repaired else 1):
        mean=np.mean(values,axis=1,keepdims=True)
        mask=np.all(values>=beta*mean,axis=0)
        indices=np.where(mask)[0]
        if indices.size==0:
            break
        remaining=[remaining[i] for i in indices]
        values=values[:,indices]
        raw,delta,norm,lengths=raw[indices],delta[indices],norm[indices],lengths[indices]
        minimum=np.min(values,axis=0)
        best=np.argmax(minimum)
        selected=remaining[best]
        better_path.append(selected)
        remaining.pop(best)
        values=np.delete(values,best,axis=1)
        reference,reference_delta,reference_norm,reference_length=raw[best],delta[best],norm[best],lengths[best]
        raw,delta,norm,lengths=(np.delete(value,best,axis=0) for value in (raw,delta,norm,lengths))
        new_row=_encoded_distance_row(env,raw,delta,norm,lengths,
            reference,reference_delta,reference_norm,reference_length)
        values=np.vstack([values,new_row]) if values.size else new_row.reshape(1,-1)
    return better_path

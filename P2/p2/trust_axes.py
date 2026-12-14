"""V27 directional state-trust rules. Radii are numerical, never physical limits."""
from math import isfinite


def bounds(p):
    lo=(float(p.get('v27_xy_min_m', .1)),float(p.get('state_trust_min_m', .05)))
    initial=(float(p.get('v25_xy_trust_initial_m', 2)),float(p.get('state_trust_initial_m', 1)))
    hi=(float(p.get('v25_xy_trust_max_m', 5)),float(p.get('state_trust_max_m', 2)))
    if not all(isfinite(a) and isfinite(b) and isfinite(c) and 0<a<=b<=c for a,b,c in zip(lo,initial,hi)):
        raise ValueError('Invalid V27 trust radius bounds')
    return lo,initial,hi


def initial_axes(p, incoming=None):
    lo,initial,hi=bounds(p)
    if incoming is None:return initial
    try:
        v=tuple(float(incoming[k]) for k in ('xy_m','z_m'))
        if not all(isfinite(x) and x>0 for x in v):return initial
    except (KeyError,TypeError,ValueError):return initial
    return tuple(max(a,min(c,b)) for a,b,c in zip(lo,v,hi))


def normalized_defects(diag, radii, composite=False):
    if not diag or not diag.get('available'):return None
    prefix='max_composite_' if composite else 'max_'
    try:
        vals=tuple(float(diag[prefix+axis+'_defect_component_m'])/r for axis,r in zip(('xy','z'),radii))
        if all(isfinite(v) and v>=0 for v in vals):return vals
    except (KeyError,TypeError,ValueError):pass
    return None


def update_axes(p,radii,raw,composite,ratio,audit,pmax,repair=None,actual=None):
    lo,_,hi=bounds(p)
    raw_d=normalized_defects(raw,radii)
    comp_d=normalized_defects(composite,radii,True)
    # Repaired steps require both parent-model and composite evidence for expansion.
    complete=raw_d is not None and (repair is None or comp_d is not None)
    if 'min_sinr_rel_margin' in audit and audit['min_sinr_rel_margin'] is not None:
        try: margin=float(audit['min_sinr_rel_margin'])
        except (TypeError,ValueError): margin=float('nan')
    else:
        try: margin=1-float(audit['max_pmin_W'])/float(pmax)
        except (KeyError,TypeError,ValueError,ZeroDivisionError):margin=float('nan')
    difficult=bool(repair and (int(repair.get('repair_iterations',1))>=2 or repair.get('trigger_mode') in ('EXTENDED_GUARDED','ROBUST_DAMPED','ALTITUDE_LOCK_JOINT','TAIL_FD')))
    result=[];reasons=[]
    for i,(axis,r) in enumerate(zip(('xy','z'),radii)):
        d=max([v[i] for v in (raw_d,comp_d) if v is not None],default=None)
        try:util=float((actual or raw)['max_'+axis+'_component_m'])/r
        except (KeyError,TypeError,ValueError):util=float('nan')
        if (d is not None and d>float(p.get('state_trust_defect_shrink_ratio',.35))) or (isfinite(margin) and margin<float(p.get('state_trust_isac_margin_shrink',.05))):
            new=max(lo[i],r*float(p.get('state_trust_shrink',.75)));why='CONTRACT_DEFECT_OR_RF_MARGIN'
        elif complete and d is not None and not difficult and ratio is not None and isfinite(ratio) and ratio>=float(p.get('state_trust_expand_ratio_min',.85)) and d<=float(p.get('state_trust_defect_expand_ratio',.10)) and isfinite(margin) and margin>=float(p.get('state_trust_isac_margin_expand',.12)) and isfinite(util) and util>=float(p.get('state_trust_expand_utilization_min',.55)):
            new=min(hi[i],r*float(p.get('state_trust_expand',1.15)));why='EXPAND_GOOD_MODEL'
        else:new=r;why='HOLD'
        result.append(new);reasons.append(why)
    return tuple(result),tuple(reasons)


def transferable(p,result):
    """Transfer only verified accepted-stage state radii, never control trust or curvature."""
    if not p.get('v27_trust_warmstart',False) or not result.get('final',{}).get('feasible') or int(result.get('accepted',0))<=0:return None
    if result.get('status') in {'BASELINE_RECOURSE_FAILURE','RECOURSE_FAILURE','ENDPOINT_JACOBIAN_INCONSISTENT','CHECKED_ADJOINT_FAILED','INITIAL_ENDPOINT_RESTORATION_INCOMPLETE'}:return None
    a=result.get('algorithm',{}).get('v27_final_state_trust')
    if not isinstance(a,dict):return None
    try:
        if not all(isfinite(float(a[k])) and float(a[k])>0 for k in ('xy_m','z_m')):return None
    except (KeyError,TypeError,ValueError):return None
    xy,z=initial_axes(p,a)
    return {'xy_m':xy,'z_m':z}

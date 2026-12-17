#!/usr/bin/env python3
"""Exact constant-SFR age-cell integration into the existing event-delay bins."""
import numpy as np
from scipy.special import logsumexp,expit

def dtd_integral(lower,upper,power):
    lo,hi=np.broadcast_arrays(np.asarray(lower,float),np.asarray(upper,float));out=np.zeros(lo.shape)
    good=(hi>lo)&(lo>0)
    ratio=np.log1p((hi[good]-lo[good])/lo[good])
    if float(power)==1.:out[good]=ratio
    else:
        exponent=1.-float(power);out[good]=np.exp(exponent*np.log(lo[good]))*np.expm1(exponent*ratio)/exponent
    return out

def history_kernels(mass,lower,upper,width_years,edges,powers,floors):
    mass=np.asarray(mass,float);lo=np.asarray(lower,float);hi=np.asarray(upper,float);width=np.asarray(width_years,float);edges=np.asarray(edges,float)
    if mass.ndim!=2 or lo.shape!=(mass.shape[1],) or hi.shape!=lo.shape or width.shape!=lo.shape:raise ValueError('history/cell shape mismatch')
    if not np.isfinite(mass).all() or np.any(mass<0) or not np.isfinite(lo).all() or not np.isfinite(hi).all() or not np.all(hi>lo) or np.any(lo<0):raise ValueError('invalid native history')
    if not np.allclose((hi-lo)*1e9,width,rtol=1e-10,atol=1e-3):raise ValueError('formed-mass year width does not match exact Gyr edges')
    if np.any(lo[1:]<hi[:-1]-1e-12) or np.any(np.diff(edges)<=0):raise ValueError('overlapping agecells/nonincreasing event edges')
    if len(powers)!=len(floors):raise ValueError('DTD axes mismatch')
    sfr=mass/(width/1e9)[None,:]
    q=np.full((len(mass),len(powers),len(edges)-1),np.nan);event=np.zeros((len(mass),len(powers)));tail=np.zeros_like(event)
    for d,(p,f) in enumerate(zip(powers,floors)):
        a=np.maximum(np.maximum(lo[:,None],edges[:-1][None,:]),f);b=np.minimum(hi[:,None],edges[1:][None,:])
        raw=sfr@dtd_integral(a,b,p);total=raw.sum(axis=1);valid=total>0
        q[valid,d]=raw[valid]/total[valid,None];event[:,d]=total
        outside=sfr@(dtd_integral(np.maximum(lo,f),np.minimum(hi,edges[0]),p)+dtd_integral(np.maximum(np.maximum(lo,f),edges[-1]),hi,p));full=total+outside
        tail[:,d]=np.divide(outside,full,out=np.zeros_like(full),where=full>0)
    return q,event,tail

def posterior_summary(q,log_weight,u,width_theta):
    q=np.asarray(q,float);lw=np.asarray(log_weight,float)
    if lw.shape!=(len(q),) or not np.isfinite(lw).all():raise ValueError('finite raw-weight support required')
    w=np.exp(lw-logsumexp(lw));active=w>0
    if not np.isfinite(q[active]).all():raise ValueError('positive posterior support has zero-event history; never renormalize away')
    # Underflow-zero original weights retain their original rows; avoid0×NaN arithmetic.
    q0=np.where(np.isfinite(q),q,0.);mean=np.einsum('n,ndj->dj',w,q0)
    u=np.asarray(u,float);theta=np.asarray(width_theta,float)
    feature=theta[0]+(theta[1]-theta[0])*expit(np.exp(theta[3])*(theta[2]-np.log(10.)*u))
    f=np.array([u,(u<np.log10(.5)).astype(float),feature]).T
    mu=q0@f;second=np.einsum('ndj,ja,jb->ndab',q0,f,f);internal=second-np.einsum('nda,ndb->ndab',mu,mu)
    meanmu=np.einsum('n,nda->da',w,mu);centred=mu-meanmu[None]
    between=np.einsum('n,nda,ndb->dab',w,centred,centred);within=np.einsum('n,ndab->dab',w,internal)
    total=np.einsum('dj,ja,jb->dab',mean,f,f)-np.einsum('da,db->dab',meanmu,meanmu)
    if not np.allclose(total,within+between,rtol=1e-10,atol=1e-12):raise AssertionError('within/between event covariance closure')
    flat=centred.reshape(len(q),-1);cross=(flat*w[:,None]).T@flat
    dq=q0-mean[None];qcov=np.einsum('n,ndj,ndk->djk',w,dq,dq)
    quantiles=np.empty((q.shape[1],3,3))
    for d in range(q.shape[1]):
        for j in range(3):
            order=np.argsort(mu[:,d,j],kind='stable');cw=np.cumsum(w[order]);ix=np.searchsorted(cw,[.16,.5,.84],side='left');quantiles[d,j]=mu[order[np.minimum(ix,len(order)-1)],d,j]
    return dict(weight=w,mean_Q=mean,functional_per_history=mu,functional_mean=meanmu,functional_q16_q50_q84=quantiles,functional_within_event_covariance=within,functional_between_history_covariance=between,functional_total_covariance=total,between_history_cross_DTD_covariance=cross,mean_Q_history_covariance=qcov,posterior_ESS=1./(w@w),covariance_closure_max=float(np.max(abs(total-within-between))))

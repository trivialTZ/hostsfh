"""Bounded disk-backed derived-history export; scientific rows/weights unchanged."""
from pathlib import Path
import mmap
import zipfile
import numpy as np
from scipy.special import logsumexp, expit


def allocate_array(directory, name, shape, memory_cap_bytes, *, force_disk=False):
    shape=tuple(int(x) for x in shape);size=int(np.prod(shape,dtype=np.int64))*8
    if not force_disk and size<=int(memory_cap_bytes):
        return np.empty(shape,dtype=np.float64),dict(backend='RAM',bytes=size)
    path=Path(directory)/('.work_'+name+'.npy')
    if path.exists():raise FileExistsError(path)
    value=np.lib.format.open_memmap(path,mode='w+',dtype=np.float64,shape=shape)
    return value,dict(backend='disk_memmap',bytes=size,temporary_path=str(path))


def release_pages(value, *, flush=True):
    """Drop mapped pages after each bounded write/read chunk, never its file data."""
    if isinstance(value,np.memmap):
        if flush:value.flush()
        if hasattr(value._mmap,'madvise'):
            value._mmap.madvise(mmap.MADV_DONTNEED)


def savez_streamed(path, *, chunk_bytes=8*1024**2, **arrays):
    """Standard NPZ/NPY, bounded chunks, no pickle or full-memmap RSS retention."""
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,allowZip64=True) as z:
        for name,value in arrays.items():
            if not name or '/' in name or '\\' in name:raise ValueError('plain array key required')
            array=np.asarray(value)
            if array.dtype.hasobject:raise ValueError('object arrays/pickle forbidden')
            header=np.lib.format.header_data_from_array_1_0(array);header['fortran_order']=False
            with z.open(name+'.npy','w',force_zip64=True) as f:
                np.lib.format.write_array_header_2_0(f,header)
                buffer=max(1,int(chunk_bytes)//array.dtype.itemsize)
                it=np.nditer(array,flags=['external_loop','buffered','zerosize_ok'],op_flags=['readonly'],order='C',buffersize=buffer)
                for block in it:
                    f.write(block.tobytes(order='C'))
                    release_pages(value,flush=False)
            release_pages(value,flush=False)


def history_kernels_chunked(mass, lower, upper, width_years, edges, powers, floors,
                            directory, memory_cap_bytes, *, chunk_rows=256):
    from hostsfh.events import history_kernels
    n=len(mass);q,storage=allocate_array(directory,'event_Q',(n,len(powers),len(edges)-1),memory_cap_bytes,force_disk=True)
    event=np.empty((n,len(powers)));tail=np.empty_like(event)
    for start in range(0,n,chunk_rows):
        stop=min(n,start+chunk_rows)
        qc,ec,tc=history_kernels(mass[start:stop],lower,upper,width_years,edges,powers,floors)
        q[start:stop]=qc;event[start:stop]=ec;tail[start:stop]=tc
        release_pages(q);release_pages(mass,flush=False)
    return q,event,tail,storage


def posterior_summary_chunked(q, log_weight, u, width_theta, *, chunk_rows=256):
    """Same weighted law/quantiles/covariance as dense summary, bounded Q reads."""
    original=q;q=np.asarray(q,float);lw=np.asarray(log_weight,float)
    if lw.shape!=(len(q),) or not np.isfinite(lw).all():raise ValueError('finite raw-weight support required')
    w=np.exp(lw-logsumexp(lw));u=np.asarray(u,float);theta=np.asarray(width_theta,float)
    feature=theta[0]+(theta[1]-theta[0])*expit(np.exp(theta[3])*(theta[2]-np.log(10.)*u))
    f=np.array([u,(u<np.log10(.5)).astype(float),feature]).T
    mean=np.zeros(q.shape[1:]);mu=np.empty((len(q),q.shape[1],3));internal=np.empty((len(q),q.shape[1],3,3))
    for start in range(0,len(q),chunk_rows):
        stop=min(len(q),start+chunk_rows);v=q[start:stop];active=w[start:stop]>0
        if not np.isfinite(v[active]).all():raise ValueError('positive posterior support has zero-event history; never renormalize away')
        v=np.where(np.isfinite(v),v,0.)
        mean+=np.einsum('n,ndj->dj',w[start:stop],v)
        m=v@f;mu[start:stop]=m
        internal[start:stop]=np.einsum('ndj,ja,jb->ndab',v,f,f)-np.einsum('nda,ndb->ndab',m,m)
        release_pages(original,flush=False)
    meanmu=np.einsum('n,nda->da',w,mu);centred=mu-meanmu[None]
    between=np.einsum('n,nda,ndb->dab',w,centred,centred);within=np.einsum('n,ndab->dab',w,internal)
    total=np.einsum('dj,ja,jb->dab',mean,f,f)-np.einsum('da,db->dab',meanmu,meanmu)
    if not np.allclose(total,within+between,rtol=1e-10,atol=1e-12):raise AssertionError('within/between event covariance closure')
    flat=centred.reshape(len(q),-1);cross=(flat*w[:,None]).T@flat
    qcov=np.zeros((q.shape[1],q.shape[2],q.shape[2]))
    for start in range(0,len(q),chunk_rows):
        stop=min(len(q),start+chunk_rows);v=np.where(np.isfinite(q[start:stop]),q[start:stop],0.)-mean[None]
        for d in range(q.shape[1]):qcov[d]+=(v[:,d]*w[start:stop,None]).T@v[:,d]
        release_pages(original,flush=False)
    quantiles=np.empty((q.shape[1],3,3))
    for d in range(q.shape[1]):
        for j in range(3):
            order=np.argsort(mu[:,d,j],kind='stable');cw=np.cumsum(w[order]);ix=np.searchsorted(cw,[.16,.5,.84],side='left');quantiles[d,j]=mu[order[np.minimum(ix,len(order)-1)],d,j]
    return dict(weight=w,mean_Q=mean,functional_per_history=mu,functional_mean=meanmu,functional_q16_q50_q84=quantiles,functional_within_event_covariance=within,functional_between_history_covariance=between,functional_total_covariance=total,between_history_cross_DTD_covariance=cross,mean_Q_history_covariance=qcov,posterior_ESS=1./(w@w),covariance_closure_max=float(np.max(abs(total-within-between))))


def remove_work_arrays(*values):
    for value in values:
        if isinstance(value,np.memmap):
            path=Path(value.filename);value.flush();value._mmap.close();path.unlink()

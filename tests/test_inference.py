"""SYNTHETIC offline runner controls, no Nautilus/JAX/science evaluation."""
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from hostsfh.inference.sampling import run_sampling


class FakeSampler:
    force_three = False
    def __init__(self, prior, likelihood, *, filepath=None, resume=False, **settings):
        self.likelihood, self.settings = likelihood, settings
        self.filepath=None; self.n_like=0; self.explored=False; self.discard_exploration=False
        self.points=[];self.log_l=[];self.bounds=[];self.shell_n=np.zeros(0,int)
        self.n_eff=0.;self.f_live=1.;self.log_z=-np.inf
        if resume:
            with h5py.File(filepath) as f:
                self.n_like=int(f['sampler'].attrs['n_like'])
                self.explored=bool(f['sampler'].attrs['explored'])
                self.points=[f['points'][:]];self.log_l=[f['log_l'][:]]
                self.bounds=[0];self.shell_n=np.array([len(self.points[0])])
                self.n_eff=float(len(self.points[0]));self.f_live=None if self.explored else 1.
                self.log_z=-1. if self.n_like else -np.inf
    def add_bound(self):
        self.bounds=[0];self.points=[np.empty((0,12))];self.log_l=[np.empty(0)]
        self.shell_n=np.array([0]);return True
    def sample_shell(self):pass
    def write(self,path,overwrite=False):
        assert self.bounds, 'Empty native checkpoint must not be written'
        with h5py.File(path,'w') as f:
            a=f.create_group('sampler').attrs
            for key,value in self.settings.items():
                if key not in ('seed','pool','neural_network_kwargs'):a[key]=value
            a['n_like']=self.n_like;a['explored']=self.explored
            f['points']=self.points[0];f['log_l']=self.log_l[0]
    def run(self,**kwargs):
        if kwargs.get('n_like_max')==0:
            self.add_bound();self.n_update_iter=-self.settings['n_live'];self.n_like_iter=0
            return False
        for _ in range(3 if self.force_three else 2):
            points=np.full((128,12),.25+self.n_like/100000.)
            ll=self.likelihood(points)
            self.points[0]=np.concatenate((self.points[0],points))
            self.log_l[0]=np.r_[self.log_l[0],ll]
            self.n_like+=128;self.shell_n=np.array([len(self.points[0])])
            self.n_eff=float(len(self.points[0]));self.log_z=-1.
        self.explored=True;self.discard_exploration=True;self.f_live=None
        return True
    def posterior(self,equal_weight=False):
        assert not equal_weight
        n=len(self.points[0]);return self.points[0],np.full(n,-np.log(n)),self.log_l[0]


class InterruptSampler(FakeSampler):force_three=True


def config(root,out):
    model=root/'source_model.json';reference=root/'source_reference.json'
    model.write_text('{}');reference.write_text('{}')
    return dict(out=str(out),model=str(model),reference=str(reference),context=str(root/'context.npz'),
        runtime_code=str(root/'runtime'),family='delayed',seed=11,n_live=256,n_eff=128.,n_networks=2,
        f_live=.01,discard_exploration=True,max_calls=1000,timeout_seconds=30.,resume=False)


class RunnerControls(unittest.TestCase):
    def test_completed_full_weighted_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);c=config(root,root/'fit')
            state=run_sampling(c,FakeSampler,lambda u:-np.sum(u,axis=1),lambda u:u*2.,{})
            self.assertTrue(state['native_numerical_targets_reached'])
            self.assertIsNone(state['f_live'])
            self.assertEqual(state['n_like'],256)
            with np.load(root/'fit/posterior.npz',allow_pickle=False) as p:
                self.assertEqual(p['cube'].shape,(256,12))
                np.testing.assert_array_equal(p['theta'],p['cube']*2.)
                np.testing.assert_allclose(p['log_likelihood'],-p['cube'].sum(1))
                self.assertAlmostEqual(np.exp(p['log_weight']).sum(),1.)

    def test_rollback_does_not_refund_cumulative_work(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);c=config(root,root/'fit');c['max_calls']=128
            state=run_sampling(c,InterruptSampler,lambda u:-u.sum(1),lambda u:u,{})
            self.assertEqual(state['n_like'],0)
            self.assertEqual(state['cumulative_charged_likelihood_rows'],128)
            self.assertFalse(state['posterior_available'])
            c.update(resume=True,max_calls=256)
            state=run_sampling(c,InterruptSampler,lambda u:-u.sum(1),lambda u:u,{})
            self.assertEqual(state['n_like'],0)
            self.assertEqual(state['cumulative_charged_likelihood_rows'],256)
            self.assertEqual(len(state['attempts']),2)
            self.assertFalse(state['native_numerical_targets_reached'])

    def test_nan_fails_and_preserves_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);c=config(root,root/'fit')
            with self.assertRaises(FloatingPointError):
                run_sampling(c,FakeSampler,lambda u:np.full(len(u),np.nan),lambda u:u,{})
            state=json.loads((root/'fit/status.json').read_text())
            self.assertFalse(state['success'])
            self.assertEqual(state['cumulative_charged_likelihood_rows'],128)
            self.assertTrue((root/'fit/checkpoint.hdf5').is_file())





"""SYNTHETIC small streaming algebra/format controls; no real host arrays."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
from scipy.special import logsumexp

from hostsfh.inference.products import (EventOperator, _physical_values, weighted_moments,
    weighted_covariance, held_mixture)
from hostsfh.inference.export import (PosteriorBank, event_arrays, initial_carry,
    make_kernels, exact_weighted_quantiles)
from hostsfh.events import posterior_summary


class SyntheticStream(unittest.TestCase):
    def test_read_only_native_npz_member_maps(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'posterior.npz'
            original=np.arange(84,dtype=np.float64).reshape(7,12)
            np.savez(path,cube=original/100,theta=original,log_weight=np.arange(7,dtype=float),
                log_likelihood=np.arange(7,dtype=float)*2)
            with PosteriorBank(path) as source:
                np.testing.assert_array_equal(source.arrays['theta'],original)
                self.assertFalse(source.arrays['theta'].flags.writeable)
                # Atomic replacement must not mix the old four open members.
                replacement=Path(directory)/'replacement.npz'
                np.savez(replacement,cube=original/200,theta=original+10,
                    log_weight=np.arange(7,dtype=float),log_likelihood=np.arange(7,dtype=float)*4)
                replacement.replace(path)
                np.testing.assert_array_equal(source.arrays['theta'],original)
                np.testing.assert_array_equal(source.arrays['log_likelihood'],np.arange(7)*2)

    def test_exact_scalar_weighted_quantiles_ties_and_zero_weight_nan(self):
        values=np.array([[2.,4.],[1.,1.],[2.,2.],[np.nan,np.nan]])
        lw=np.array([np.log(.2),np.log(.3),np.log(.5),-np.inf])
        expected=weighted_moments(values,lw)['q16_q50_q84']
        np.testing.assert_array_equal(exact_weighted_quantiles(values,np.exp(lw)),expected)

    def test_gpu_block_merge_matches_native_dense_products(self):
        try:
            import jax
            import jax.numpy as jnp
        except ImportError:
            self.skipTest('Existing JAX environment unavailable')
        jax.config.update('jax_enable_x64',True)
        lower=np.array([0.,.04,.2,1.]);upper=np.array([.04,.2,1.,4.]);width=(upper-lower)*1e9
        age=np.array([.02,.08,.4,2.])*1e9
        grid=dict(age_Gyr=age/1e9,age_width_years=width,live_frac_grid=np.array([[.8,.6],[.7,.5]]))
        sed=dict(age_year=age,metallicity_nodes=np.array([.1,2.5]),histogram_edge_index=np.array([0,2,4]))
        context=dict(sed=sed)
        edges=np.array([.04,.1,.3,1.,3.])
        axes=dict(delay_edges_gyr=edges,u_log10_delay_gyr=np.log10(np.sqrt(edges[:-1]*edges[1:])),
            dtd_power=np.array([1.,1.34]),dtd_floor_gyr=np.array([.04,.1]),
            frozen_DWT_A_width_theta=np.array([-1.,1.,0.,0.]))
        operator=EventOperator(lower,upper,width,edges,axes['dtd_power'],axes['dtd_floor_gyr'])
        bank=event_arrays(operator,grid,np.arange(4),np.empty(0,dtype=int),axes)
        theta=np.tile(np.array([1.,9.,.5,1.,0.,2.,9.5,.7,1.,0.,0.,100.]),(7,1))
        theta[:,0]=np.arange(7)+1.;theta[:,5]=np.arange(7)[::-1]+1.
        theta[:,1]+=np.arange(7)/100;theta[:,6]-=np.arange(7)/100
        lw=np.array([np.log(.1),np.log(.15),np.log(.2),-np.inf,np.log(.25),np.log(.3),-np.inf])
        lw-=logsumexp(lw);weights=np.exp(lw)

        def source(rows,context,family):
            profile=jnp.stack((jnp.ones(len(rows)),rows[:,0],rows[:,5],jnp.ones(len(rows))*4.),axis=1)
            profile=profile/jnp.sum(profile,axis=1)[:,None]
            formed=10.**jnp.stack((rows[:,1],rows[:,6]),axis=1)
            mass=formed[:,:,None]*profile[:,None,:]
            mu=jnp.stack((rows[:,0]/10.,rows[:,5]/10.),axis=1)
            cov=jnp.broadcast_to(jnp.array([[1.,.3],[.3,2.]]),(len(rows),2,2))
            return dict(sfh_mass=mass,valid=jnp.ones(len(rows),bool),total=rows[:,-1],
                held_mean=mu,held_covariance=cov,held_log_score=-rows[:,0]/10.)

        step,reconstruct=make_kernels(source,'delayed')
        carry=initial_carry(4,4,2)
        for start in range(0,7,3):
            stop=min(7,start+3);rows=theta[start:stop];logs=np.full(3,-np.inf);logs[:len(rows)]=lw[start:stop]
            if len(rows)<3:rows=np.r_[rows,np.repeat(rows[-1:],3-len(rows),axis=0)]
            carry,small=step(rows,logs,context,bank,carry)
            jax.block_until_ready(small)  # Carry remains resident.
        result=jax.device_get(carry);full=jax.device_get(reconstruct(theta,context,bank))
        wsum=result['weight'];self.assertAlmostEqual(float(wsum),1.)
        mass=full['mass'];mass_mean=np.einsum('n,nza->za',weights,mass)
        mass_sd=np.sqrt(np.einsum('n,nza->za',weights,(mass-mass_mean)**2))
        np.testing.assert_allclose(result['mass_mean'],mass_mean,rtol=3e-15)
        np.testing.assert_allclose(np.sqrt(result['mass_m2']/wsum),mass_sd,rtol=3e-14)
        q,rate,tail=operator.evaluate(mass.reshape(-1,4));q=q.reshape(7,3,2,4)
        np.testing.assert_allclose(full['Q'],q,rtol=3e-15,atol=1e-16)
        event_values=[]
        for z in range(3):
            native=posterior_summary(q[:,z],np.where(np.isfinite(lw),lw,-1e6),axes['u_log10_delay_gyr'],axes['frozen_DWT_A_width_theta'])
            np.testing.assert_allclose(result['q_mean'][z],native['mean_Q'],rtol=3e-15,atol=1e-16)
            np.testing.assert_allclose(result['q_m2'][z]/wsum,native['mean_Q_history_covariance'],rtol=2e-13,atol=2e-16)
            np.testing.assert_allclose(result['within_event'][z]/wsum,native['functional_within_event_covariance'],rtol=2e-13,atol=2e-16)
            np.testing.assert_allclose(exact_weighted_quantiles(full['event'][:,z],weights),native['functional_q16_q50_q84'],rtol=1e-14,atol=2e-16)
            event_values.append(native['functional_per_history'])
        joint=np.stack(event_values,axis=1)
        np.testing.assert_allclose(result['event_m2']/wsum,weighted_covariance(joint,lw),rtol=2e-13,atol=2e-16)
        _,physical=_physical_values(np.asarray(source(theta,context,'delayed')['sfh_mass']),theta,sed,grid,np.arange(4),'delayed')
        np.testing.assert_allclose(full['physical'],physical,rtol=3e-15)
        np.testing.assert_allclose(result['physical_m2']/wsum,weighted_covariance(physical,lw),rtol=2e-12,atol=2e-15)
        held=held_mixture(full['held_mean'],full['held_covariance'],full['held_score'],lw)
        np.testing.assert_allclose(result['held_mean'],held['predictive_mean'],rtol=3e-15)
        np.testing.assert_allclose((result['held_within']+result['held_m2'])/wsum,held['predictive_covariance'],rtol=3e-15)
        self.assertAlmostEqual(float(result['held_log_score']),held['joint_log_score_nat'],places=14)






from copy import deepcopy
from types import SimpleNamespace
from hostsfh.backends.jax import BACKEND_REVISION, backend_directory
from hostsfh.backends.jax.array_bundle import load_tree, save_tree
from hostsfh.inference.sampling import build_parser as sampling_parser
from hostsfh.inference.export import build_parser as export_parser, export_stream
from hostsfh.inference.support import (PACKAGED_SAMPLER, PACKAGED_BACKEND,
    validate_packaged_sampler_status, materialized_support)


class PackagingControls(unittest.TestCase):
    """SYNTHETIC provenance/serialization controls; no physical fits."""

    def status_fixture(self):
        return dict(settings=dict(package_sampler=PACKAGED_SAMPLER,
            runtime_code=str(backend_directory()), runtime_revision=BACKEND_REVISION,
            native_setup_parity=dict(passed=True, rows=32, source='synthetic/native_probes.npz')),
            backend=dict(likelihood_backend=PACKAGED_BACKEND))

    def test_packaged_target_requires_saved_native_parity(self):
        valid=self.status_fixture()
        self.assertIs(validate_packaged_sampler_status(valid), valid['settings'])
        for field, changed in [('package_sampler', 'legacy_report_script'),
                               ('runtime_revision', 'other_scientific_target'),
                               ('runtime_code', '/synthetic/other_runtime'),
                               ('native_setup_parity', dict(passed=False, rows=32))]:
            bad=deepcopy(valid);bad['settings'][field]=changed
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_packaged_sampler_status(bad)
        bad=deepcopy(valid);bad['backend']['likelihood_backend']='synthetic_callback'
        with self.assertRaises(ValueError): validate_packaged_sampler_status(bad)

    def test_legacy_export_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);status=root/'legacy_status.json'
            status.write_text(json.dumps(dict(settings=dict(runtime_code='/legacy'))))
            args=SimpleNamespace(status=str(status),out=str(root/'must_not_exist'))
            with self.assertRaisesRegex(ValueError, 'packaged sampler output'):
                export_stream(args)
            self.assertFalse(Path(args.out).exists())

    def test_cli_has_portable_backend_and_production_budget(self):
        args=sampling_parser().parse_args(['--context','c','--model','m','--reference','r',
            '--out','o','--family','delayed','--seed','11'])
        self.assertEqual(args.maxcalls,2500000)
        self.assertEqual(args.timeout,900.)
        self.assertEqual(args.n_live,256)
        self.assertFalse(hasattr(args,'runtime_code'))
        self.assertNotIn('--runtime-code',export_parser().format_help())

    def test_resume_changed_runtime_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=config(root,root/'fit')
            run_sampling(c,FakeSampler,lambda u:-u.sum(1),lambda u:u,{})
            c.update(resume=True,runtime_code=str(root/'changed_runtime'))
            with self.assertRaisesRegex(ValueError,'runtime_code'):
                run_sampling(c,FakeSampler,lambda u:-u.sum(1),lambda u:u,{})

    def test_numeric_context_roundtrip_and_pickle_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'context.npz'
            tree=dict(sed=dict(age=np.array([.1,1.])),likelihood=(np.array([True,False]),))
            save_tree(path,tree);actual=load_tree(path)
            np.testing.assert_array_equal(actual['sed']['age'],tree['sed']['age'])
            self.assertIsInstance(actual['likelihood'],tuple)
            with self.assertRaises(TypeError):
                save_tree(Path(directory)/'bad.npz',dict(executable=object()))

    def test_storage_compression_bounds_total_lost_mass(self):
        weight=np.array([1e-14,2e-14,.2,.8-3e-14])
        logweight=np.log(weight)
        support,normalized,metadata=materialized_support(logweight,1e-12)
        np.testing.assert_array_equal(support,[2,3])
        self.assertLessEqual(metadata['total_omitted_posterior_probability'],1e-12)
        self.assertAlmostEqual(np.exp(normalized).sum(),1.)
        self.assertTrue(metadata['all_original_parameters_and_weights_preserved'])


from contextlib import contextmanager
from unittest.mock import Mock, patch
import hostsfh.inference.sampling as sampling_module
from hostsfh.inference.support import validate_recorded_posterior


class SyntheticClock:
    """Controllable monotonic clock: these tests never wait or sleep."""
    def __init__(self): self.seconds=0.
    def __call__(self): return self.seconds
    def advance(self, seconds): self.seconds+=seconds


class CumulativeBudgetControls(unittest.TestCase):
    """SYNTHETIC sampling callbacks, no JAX/Nautilus or real timer waits."""

    def deadline_recorder(self, limits):
        @contextmanager
        def deadline(seconds):
            limits.append(seconds)
            yield
        return deadline

    def test_failure_elapsed_reduces_resumed_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=config(root,root/'fit');c['timeout_seconds']=10.
            clock=SyntheticClock();limits=[];native_limits=[]
            class RecordingSampler(FakeSampler):
                def run(self, **kwargs):
                    if kwargs.get('n_like_max') != 0: native_limits.append(kwargs['timeout'])
                    return super().run(**kwargs)
            def failed(rows):
                clock.advance(4.)
                raise FloatingPointError('SYNTHETIC failure after four seconds')
            def completed(rows):
                clock.advance(1.)
                return -rows.sum(1)
            with patch.object(sampling_module.time,'monotonic',clock), \
                 patch.object(sampling_module,'sampling_deadline',self.deadline_recorder(limits)):
                with self.assertRaises(FloatingPointError):
                    run_sampling(c,RecordingSampler,failed,lambda u:u,{})
                failed_state=json.loads((root/'fit/status.json').read_text())
                self.assertEqual(failed_state['attempts'][0]['sampling_wall_seconds'],4.)
                self.assertEqual(failed_state['cumulative_sampling_wall_seconds'],4.)
                self.assertEqual(failed_state['remaining_sampling_seconds'],6.)
                c['resume']=True
                state=run_sampling(c,RecordingSampler,completed,lambda u:u,{})
            self.assertEqual(native_limits,[10.,6.])
            self.assertEqual(limits,[10.,6.])
            self.assertEqual(state['attempts'][1]['sampling_timeout_seconds'],6.)
            self.assertEqual(state['cumulative_sampling_wall_seconds'],6.)
            self.assertEqual(state['remaining_sampling_seconds'],4.)
            self.assertEqual(state['cumulative_charged_likelihood_rows'],384)

    def test_interrupted_elapsed_and_charged_work_survive_rollback(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=config(root,root/'fit');c['timeout_seconds']=10.
            clock=SyntheticClock();limits=[]
            def failed(rows):
                clock.advance(4.)
                raise FloatingPointError('SYNTHETIC first failure')
            def interrupted(rows):
                clock.advance(7.)
                raise sampling_module.SamplingDeadline('SYNTHETIC delayed timer')
            with patch.object(sampling_module.time,'monotonic',clock), \
                 patch.object(sampling_module,'sampling_deadline',self.deadline_recorder(limits)):
                with self.assertRaises(FloatingPointError):
                    run_sampling(c,FakeSampler,failed,lambda u:u,{})
                c['resume']=True
                state=run_sampling(c,FakeSampler,interrupted,lambda u:u,{})
            self.assertEqual(limits,[10.,6.])
            self.assertEqual(state['attempts'][1]['sampling_wall_seconds'],7.)
            self.assertEqual(state['cumulative_sampling_wall_seconds'],11.)
            self.assertEqual(state['remaining_sampling_seconds'],0.)
            self.assertEqual(state['numerical_stop_reason'],'sampling_wall_cap')
            self.assertEqual(state['cumulative_charged_likelihood_rows'],256)
            self.assertEqual(state['n_like'],0)
            self.assertTrue(state['interrupted_state_discarded'])

    def test_spent_budget_never_constructs_sampler_or_overwrites_products(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=config(root,root/'fit');c['timeout_seconds']=10.
            clock=SyntheticClock();limits=[]
            def completed(rows):
                clock.advance(5.)
                return -rows.sum(1)
            with patch.object(sampling_module.time,'monotonic',clock), \
                 patch.object(sampling_module,'sampling_deadline',self.deadline_recorder(limits)):
                first=run_sampling(c,FakeSampler,completed,lambda u:u,{})
                checkpoint=(root/'fit/checkpoint.hdf5').read_bytes()
                posterior=(root/'fit/posterior.npz').read_bytes()
                factory=Mock(side_effect=AssertionError('Spent budget constructed a sampler'))
                c['resume']=True
                state=run_sampling(c,factory,completed,lambda u:u,{})
            factory.assert_not_called()
            self.assertEqual(limits,[10.])
            self.assertEqual(state['stage'],'sampling_budget_exhausted')
            self.assertEqual(state['cumulative_sampling_wall_seconds'],10.)
            self.assertEqual(state['remaining_sampling_seconds'],0.)
            self.assertEqual(state['cumulative_charged_likelihood_rows'],256)
            self.assertTrue(state['posterior_available'])
            self.assertEqual(state['posterior'],first['posterior'])
            self.assertEqual((root/'fit/checkpoint.hdf5').read_bytes(),checkpoint)
            self.assertEqual((root/'fit/posterior.npz').read_bytes(),posterior)


class PosteriorLinkageControls(unittest.TestCase):
    status_fixture = PackagingControls.status_fixture

    def test_wrong_posterior_and_unavailable_status_fail_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for available in (True,False):
                with self.subTest(available=available):
                    status=self.status_fixture()
                    status.update(posterior_available=available,posterior=str(root/'recorded.npz'))
                    status_path=root/'status.json';status_path.write_text(json.dumps(status))
                    args=SimpleNamespace(status=str(status_path),posterior=str(root/'legacy.npz'),
                                         out=str(root/'must_not_exist'))
                    with self.assertRaises(ValueError): export_stream(args)
                    self.assertFalse(Path(args.out).exists())
            valid=self.status_fixture()
            valid.update(posterior_available=True,posterior=str(root/'recorded.npz'))
            self.assertEqual(validate_recorded_posterior(valid,root/'recorded.npz'),
                             (root/'recorded.npz').resolve())


if __name__=='__main__':
    unittest.main(verbosity=2)

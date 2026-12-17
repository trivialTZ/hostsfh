"""Compact old/new posterior and held-prediction diagnostics, no new fits.

Join the same original host/family/seed. Scores remain one full held block per
run; never sum repeated band rows, pool evidence, or call a changed target's
development diagnostics independent validation. Original tables are read-only.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

TABLES=('PHYSICAL','EVENT_FUNCTIONALS','HELD','HELD_COVARIANCE')
BASE_KEYS=('catalog_index','source_id','family','seed')
KEYS=dict(PHYSICAL=('zone','quantity'),EVENT_FUNCTIONALS=('zone','dtd_index','functional'),
    HELD=('band',),HELD_COVARIANCE=('row_band','column_band'))
VALUES=dict(PHYSICAL=('mean','sd','q16','q50','q84'),
    EVENT_FUNCTIONALS=('mean','sd_between_history','q16','q50','q84','outside_grid_fraction','posterior_mixture_log10_delay_sd'),
    HELD=('observed','predictive_mean','predictive_sd','observed_minus_mean_in_predictive_sd'),
    HELD_COVARIANCE=('predictive_covariance','within_conditional_covariance','between_history_covariance'))


def number(value):
    if value is None or value=='': return None
    result=float(value)
    if not math.isfinite(result): raise ValueError('Nonfinite compact numeric value')
    return result


def base(row): return tuple(str(row.get(k,'')) for k in BASE_KEYS)


def flags(row,prefix):
    return {prefix+k:row.get(k) for k in ('products_valid','numerical_targets_met','family_quality','snapshot_id','no_held_observation','held_validation_not_assessed')} | {
        prefix+'measurement_variant':row.get('measurement_variant') or 'original_measurements',
        prefix+'target_revision':row.get('target_revision') or 'original_saved_target'} | {
        prefix+k:row.get(k) or 'not_supplied' for k in (
            'measurement_assessment_status','source_contamination_assessment','PS1_quality_assessment',
            'measurement_assessment_evidence','measurement_assessment_key','measurement_assessment_source',
            'measurement_quality_not_certified_by_numerical_gate')}


def held_block(rows):
    """One block, exactly one row per band; repeated score is checked, not summed."""
    if not rows: return dict(available=False,reason='held_rows_missing')
    kinds={r.get('kind') for r in rows}
    if kinds=={'prediction_unavailable'}: return dict(available=False,reason='prediction_unavailable')
    if kinds=={'no_held_observations'}:
        if len(rows)!=1 or rows[0].get('joint_log_predictive_density_nat') not in (None,''):
            raise ValueError('No-held sentinel cannot be a predictive scored block')
        return dict(available=False,reason='no_held_observations',order=[])
    if kinds!={'held_prediction'}: raise ValueError('Mixed held row kinds')
    orders=[json.loads(r['held_order']) for r in rows]
    order=orders[0]
    if not order or len(set(order))!=len(order) or any(o!=order for o in orders):
        raise ValueError('Held row order missing, duplicate, or inconsistent')
    mapped={r['band']:r for r in rows}
    if len(mapped)!=len(rows) or set(mapped)!=set(order):
        raise ValueError('Duplicate/missing scored band rows in one held block')
    declared_sets=[json.loads(r['held_set_key']) for r in rows]
    if any(x!=sorted(order) for x in declared_sets): raise ValueError('Held set key differs from exact order')
    units={r.get('flux_unit') for r in rows}
    if len(units)!=1 or not next(iter(units)): raise ValueError('Saved observed flux unit missing/inconsistent')
    scores=[number(r.get('joint_log_predictive_density_nat')) for r in rows]
    if any(v is None for v in scores) or any(v!=scores[0] for v in scores):
        raise ValueError('Repeated full-block score differs across held band rows')
    observed={b:number(mapped[b].get('observed')) for b in order}
    if any(v is None for v in observed.values()): raise ValueError('Held observed flux is missing')
    return dict(available=True,order=order,unit=next(iter(units)),observed=observed,score=scores[0],bands=mapped)


def held_compatibility(old,new):
    a,b=held_block(old),held_block(new)
    result=dict(compatible=False,old_block=a,new_block=b)
    if not a['available'] or not b['available']:
        result['reason']='old_or_new_held_prediction_not_available';return result
    if a['order']!=b['order']: result['reason']='held_order_changed';return result
    if a['unit']!=b['unit']: result['reason']='observed_flux_unit_changed';return result
    if a['observed']!=b['observed']: result['reason']='held_observations_changed';return result
    result.update(compatible=True,reason='same_exact_held_order_units_observed',score_difference_nat=b['score']-a['score'])
    return result


def covariance_map(rows,block):
    if not block['available']: return {}
    mapped={(r['row_band'],r['column_band']):r for r in rows}
    expected={(a,b) for a in block['order'] for b in block['order']}
    if len(mapped)!=len(rows) or set(mapped)!=expected:
        raise ValueError('Missing/duplicate held covariance entries')
    for row in rows:
        if json.loads(row['held_order'])!=block['order'] or row.get('flux_unit_squared')!=block['unit']+'^2':
            raise ValueError('Covariance order/squared unit differs from held observations')
    return mapped


def load_tables(directory,selected):
    tables={}; snapshots=set()
    for name in TABLES:
        with (Path(directory)/(name+'.csv')).open(newline='') as f:
            tables[name]=[r for r in csv.DictReader(f) if (r['catalog_index'],r['source_id']) in selected]
        snapshots.update(r.get('snapshot_id') for r in tables[name] if r.get('snapshot_id'))
    if len(snapshots)>1: raise ValueError('Tables combine more than one collector snapshot')
    return tables


def unique_map(rows,extras):
    result={}
    for row in rows:
        key=base(row)+tuple(row.get(k,'') for k in extras)
        if key in result: raise ValueError('Duplicate compact scientific row: '+repr(key))
        result[key]=row
    return result


def contrast(old,new,keys,fields):
    common={k:(new or old)[k] for k in BASE_KEYS+keys}
    if old and new and old.get('record_key')!=new.get('record_key'):
        raise ValueError('Original record identity differs across old/new rows')
    common['record_key']=(new or old).get('record_key')
    common.update(flags(old or {},'old_') | flags(new or {},'new_'),
        old_row_available=old is not None,new_row_available=new is not None,
        diagnostic_scope='Development diagnostic after target repair; not independent validation')
    for field in fields:
        a,b=number((old or {}).get(field)),number((new or {}).get(field))
        common.update({f'old_{field}':a,f'new_{field}':b,f'delta_{field}':b-a if a is not None and b is not None else None})
    return common


def compare(tables_old,tables_new,manifest):
    outputs={name:[] for name in TABLES};run_rows=[]
    lookup={(str(h['catalog_index']),h['source_id']):h for h in manifest['hosts']}
    blocks={}
    for label,tables in (('old',tables_old),('new',tables_new)):
        grouped=defaultdict(list)
        for row in tables['HELD']: grouped[base(row)].append(row)
        blocks[label]=grouped
    all_runs=[(str(h['catalog_index']),h['source_id'],f,str(s)) for h in manifest['hosts'] for f in manifest['families'] for s in manifest['seeds']]
    compatibility={}
    cov_old=defaultdict(list);cov_new=defaultdict(list)
    for row in tables_old['HELD_COVARIANCE']: cov_old[base(row)].append(row)
    for row in tables_new['HELD_COVARIANCE']: cov_new[base(row)].append(row)
    for key in all_runs:
        result=held_compatibility(blocks['old'][key],blocks['new'][key]);compatibility[key]=result
        a,b=result['old_block'],result['new_block']
        if a['available']: covariance_map(cov_old[key],a)
        if b['available']: covariance_map(cov_new[key],b)
        old_row=(blocks['old'][key] or [{}])[0];new_row=(blocks['new'][key] or [{}])[0]
        variants=lookup[key[:2]]['cases'][key[2]]['measurement_variant']
        if new_row and new_row.get('measurement_variant')!=variants:
            raise ValueError('New table measured-input variant differs from selected manifest')
        run_rows.append(dict(zip(BASE_KEYS,key),**flags(old_row,'old_'),**flags(new_row,'new_'),
            held_comparison_compatible=result['compatible'],held_comparison_reason=result['reason'],
            old_held_order=json.dumps(a.get('order')),new_held_order=json.dumps(b.get('order')),
            old_held_flux_unit=a.get('unit'),new_held_flux_unit=b.get('unit'),
            old_held_joint_log_score_nat=a.get('score'),new_held_joint_log_score_nat=b.get('score'),
            delta_held_joint_log_score_nat=result.get('score_difference_nat'),
            score_counting='One full held block per original host/family/seed; never sum repeated band rows',
            diagnostic_scope='Development diagnostic after target repair; not independent validation',
            pooled_evidence_ratio_computed=False))
    for name in TABLES:
        old=unique_map(tables_old[name],KEYS[name]);new=unique_map(tables_new[name],KEYS[name])
        for key in sorted(set(old)|set(new)):
            a,b=old.get(key),new.get(key)
            runkey=key[:4]
            if name in ('HELD','HELD_COVARIANCE') and not compatibility[runkey]['compatible']: continue
            if name=='EVENT_FUNCTIONALS' and a and b:
                for axis in ('dtd_power','dtd_floor_gyr'):
                    first,second=number(a.get(axis)),number(b.get(axis))
                    if first is not None and second is not None and first!=second:
                        raise ValueError('DTD axis changed across old/new event products')
            row=contrast(a,b,KEYS[name],VALUES[name])
            if name=='EVENT_FUNCTIONALS':
                for axis in ('dtd_power','dtd_floor_gyr'):
                    row['old_'+axis]=number((a or {}).get(axis))
                    row['new_'+axis]=number((b or {}).get(axis))
            if name=='HELD': row['flux_unit']=(b or a)['flux_unit']
            if name=='HELD_COVARIANCE': row['flux_unit_squared']=(b or a)['flux_unit_squared']
            outputs[name].append(row)
    return outputs,run_rows


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old',required=True);p.add_argument('--new',required=True);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True)
    a=p.parse_args(argv);manifest=json.loads(Path(a.manifest).read_text())
    selected={(str(h['catalog_index']),h['source_id']) for h in manifest['hosts']}
    outputs,runs=compare(load_tables(a.old,selected),load_tables(a.new,selected),manifest)
    out=Path(a.out).resolve()
    oldroot,newroot=Path(a.old).resolve(),Path(a.new).resolve()
    if out==oldroot or out==newroot or out in oldroot.parents or out in newroot.parents:
        raise ValueError('Comparison output must preserve original/new table directories')
    out.mkdir(parents=True,exist_ok=False)
    for rows in [runs,*outputs.values()]:
        for row in rows:
            for prefix,root in (('old_',oldroot),('new_',newroot)):
                for field in ('measurement_assessment_source','measurement_assessment_evidence'):
                    key=prefix+field;pointer=row.get(key,'')
                    if pointer.startswith('SUMMARY.json#'):
                        row[key]=os.path.relpath(root/'SUMMARY.json',out)+'#'+pointer.split('#',1)[1]
    for name,rows in outputs.items(): write_csv(out/(name+'_DIFFERENCES.csv'),rows)
    write_csv(out/'RUN_COMPARISONS.csv',runs)
    summary=dict(label='SAME_ORIGINAL_HOST_OLD_NEW_TARGET_DEVELOPMENT_DIAGNOSTICS',
        old_tables=str(oldroot),new_tables=str(newroot),manifest=str(Path(a.manifest).resolve()),
        original_host_count=len(manifest['hosts']),original_run_count=len(runs),
        target_revision=manifest['target_revision'],held_comparable_runs=sum(r['held_comparison_compatible'] for r in runs),
        held_not_comparable=[{k:r[k] for k in BASE_KEYS+('held_comparison_reason',)} for r in runs if not r['held_comparison_compatible']],
        table_rows={name:len(rows) for name,rows in outputs.items()},
        comparison_invocation_new_fits=0,comparison_invocation_new_likelihood_rows=0,
        invocation_scope='Read existing old/new compact products only; counters do not describe upstream completed fits',
        collected_new_run_products_count=sum(str(r.get('new_products_valid'))=='True' for r in runs),
        score_counting='Exactly one stored full-block score per run; no score sums',
        pooled_evidence_ratio_computed=False,independent_validation_claimed=False,
        source_quality_flags_preserved=True,
        verified_exact_held_order_units_observed_run_count=sum(r['held_comparison_compatible'] for r in runs),
        held_compatibility_policy='Require exact observed units/values and held order; unavailable/changed blocks explicitly not comparable')
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()

"""SYNTHETIC compact-table controls; no observed hosts or new likelihood calls."""
import copy
import json
import unittest

from hostsfh.comparison import held_block,held_compatibility,compare


def held_rows(score,order=('SYNTHETIC_g','SYNTHETIC_r'),quality='conditional_use'):
    common=dict(catalog_index='162',source_id='SYNTHETIC_host',record_key='SYNTHETIC:SYNTHETIC_host',
        family='delayed',seed='11',held_order=json.dumps(order),held_set_key=json.dumps(sorted(order)),
        kind='held_prediction',flux_unit='microJy',products_valid='True',numerical_targets_met='True',
        family_quality=quality,measurement_variant='original_measurements',snapshot_id='SYNTHETIC',
        joint_log_predictive_density_nat=str(score))
    return [dict(common,band=b,observed=str(i+1),predictive_mean=str(i+.5),predictive_sd='1.',
        observed_minus_mean_in_predictive_sd='.5') for i,b in enumerate(order)]


def covariance(rows):
    return [dict(a,row_band=a['band'],column_band=b['band'],flux_unit_squared='microJy^2',
        predictive_covariance='1.' if a['band']==b['band'] else '0.',
        within_conditional_covariance='1.' if a['band']==b['band'] else '0.',
        between_history_covariance='0.') for a in rows for b in rows]


class SyntheticOldNewTables(unittest.TestCase):
    def test_repeated_band_score_is_counted_once_per_run(self):
        old=held_rows(-7.,quality='seed_inconsistent');new=held_rows(-6.)
        old_tables=dict(PHYSICAL=[],EVENT_FUNCTIONALS=[],HELD=old,HELD_COVARIANCE=covariance(old))
        new_tables=dict(PHYSICAL=[],EVENT_FUNCTIONALS=[],HELD=new,HELD_COVARIANCE=covariance(new))
        manifest=dict(families=['delayed'],seeds=[11],hosts=[dict(catalog_index=162,source_id='SYNTHETIC_host',
            cases=dict(delayed=dict(measurement_variant='original_measurements')))])
        outputs,runs=compare(old_tables,new_tables,manifest)
        self.assertEqual(len(runs),1)
        self.assertEqual(runs[0]['delta_held_joint_log_score_nat'],1.)
        self.assertEqual(len(outputs['HELD']),2)
        self.assertNotIn('delta_held_joint_log_score_nat',outputs['HELD'][0])
        self.assertEqual(runs[0]['old_family_quality'],'seed_inconsistent')
        self.assertEqual(runs[0]['new_family_quality'],'conditional_use')

    def test_changed_held_order_is_explicitly_not_comparable(self):
        old=held_rows(-7.);new=copy.deepcopy(old)
        for row in new: row['held_order']=json.dumps(['SYNTHETIC_r','SYNTHETIC_g'])
        result=held_compatibility(old,new)
        self.assertFalse(result['compatible'])
        self.assertEqual(result['reason'],'held_order_changed')
        self.assertNotIn('score_difference_nat',result)

    def test_duplicate_scored_band_rejected(self):
        rows=held_rows(-7.)
        with self.assertRaisesRegex(ValueError,'Duplicate/missing scored band'):
            held_block(rows+[copy.deepcopy(rows[0])])

    def test_observed_flux_unit_or_value_change_is_not_scored(self):
        old=held_rows(-7.)
        changed_unit=copy.deepcopy(old)
        for row in changed_unit: row['flux_unit']='Jy'
        self.assertEqual(held_compatibility(old,changed_unit)['reason'],'observed_flux_unit_changed')
        changed_value=copy.deepcopy(old);changed_value[0]['observed']='1.000000000000001'
        self.assertEqual(held_compatibility(old,changed_value)['reason'],'held_observations_changed')

    def test_inconsistent_repeated_block_score_rejected(self):
        rows=held_rows(-7.);rows[1]['joint_log_predictive_density_nat']='-6.9'
        with self.assertRaisesRegex(ValueError,'Repeated full-block score differs'):
            held_block(rows)

    def test_pending_new_event_axes_are_missing_values_not_a_changed_DTD(self):
        old=held_rows(-7.);new=held_rows(-6.)
        event_old=dict(old[0],zone='inner',dtd_index='0',functional='mean_log10_delay_gyr',
            dtd_power='1.',dtd_floor_gyr='.04',mean='.2')
        event_new=dict(new[0],zone='inner',dtd_index='0',functional='mean_log10_delay_gyr',
            dtd_power='',dtd_floor_gyr='',mean='',products_valid='False')
        first=dict(PHYSICAL=[],EVENT_FUNCTIONALS=[event_old],HELD=old,HELD_COVARIANCE=covariance(old))
        second=dict(PHYSICAL=[],EVENT_FUNCTIONALS=[event_new],HELD=new,HELD_COVARIANCE=covariance(new))
        manifest=dict(families=['delayed'],seeds=[11],hosts=[dict(catalog_index=162,source_id='SYNTHETIC_host',
            cases=dict(delayed=dict(measurement_variant='original_measurements')))])
        outputs,_=compare(first,second,manifest)
        row=outputs['EVENT_FUNCTIONALS'][0]
        self.assertEqual(row['old_dtd_power'],1.)
        self.assertIsNone(row['new_dtd_power'])
        self.assertIsNone(row['delta_mean'])


if __name__=='__main__': unittest.main(verbosity=2)

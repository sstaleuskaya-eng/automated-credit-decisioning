"""Локальные тесты методологии и защитных проверок. python -m unittest -v test_credit_risk.py"""
import unittest
import numpy as np
import pandas as pd
from scipy.special import expit
import credit_risk_automation_fixed as c


class CreditTests(unittest.TestCase):
    def test_rating_boundaries(self):
        self.assertEqual(c.rating_of([0,.00499,.005,.015,.04,.10,.20,.40,1]).tolist(),['R1','R1','R2','R3','R4','R5','R6','R7','R7'])
        with self.assertRaises(ValueError): c.rating_of([1.01])

    def test_employment_anomaly(self):
        x=c.engineer(pd.DataFrame({'DAYS_EMPLOYED':[365243,-700]}))
        self.assertTrue(np.isnan(x.DAYS_EMPLOYED.iloc[0]))
        self.assertEqual(x.DAYS_EMPLOYED_ANOM.tolist(),[1,0])

    def test_woe_unknowns_and_nan(self):
        x=pd.DataFrame({'v':[1,2,np.nan,4,5,6,7,8],'cat':['a','b','b','a','b','b',None,'a']})
        y=np.array([0,1,0,0,1,0,1,0])
        w=c.WoETransformer(n_bins=3).fit(x,y)
        a=w.transform(pd.DataFrame({'v':[100,np.nan],'cat':['unknown',None]}))
        self.assertEqual(a.shape,(2,2));self.assertTrue(np.isfinite(a).all())
        self.assertEqual(a[0,1],0)

    def test_pd_identities_and_long_horizon(self):
        p,df=c.demo_risk(40)
        f,m,q=c.pd_structure(p,25)
        self.assertEqual(f.shape,(7,25))
        np.testing.assert_allclose(m.cumsum(axis=1),f)
        survival=1-np.column_stack([np.zeros(7),f[:,:-1]])
        np.testing.assert_allclose(q*survival,m,atol=1e-12)
        self.assertTrue((np.diff(f,axis=1)>=-1e-12).all())
        # 15/20 year instruments must not stop accumulating defaults at year 10.
        self.assertTrue((f[:,19]>f[:,9]).all())

    def test_stress_stochasticity(self):
        p,_=c.demo_risk(10)
        for mul in [.2,1,2.3,10000]:
            s=c.stress_matrix(p,mul)
            np.testing.assert_allclose(s.sum(axis=1),1)
            self.assertTrue((s>=0).all());self.assertTrue((s<=1).all())
            np.testing.assert_allclose(s[-1],p[-1])

    def test_ecl_stage3_not_probability_threshold(self):
        p,df=c.demo_risk(3)
        df['rating']=['R7','R1','R1'];df['dpd']=[0,0,0]
        df['sicr']=[0,1,0];df['credit_impaired']=[0,0,1]
        df['stage3_pv_recoveries']=df.ead*.4
        base=c.calc_ecl(df,p)
        self.assertEqual(base.stage.tolist(),[1,2,3])
        self.assertAlmostEqual(base.ecl.iloc[2],df.ead.iloc[2]*.6)
        self.assertTrue((base.ecl>=0).all());self.assertTrue((base.ecl<=base.ead).all())
        stress=c.calc_ecl(df,c.stress_matrix(p,2.3),1.15,.8)
        self.assertTrue((stress.ecl>=base.ecl-1e-8).all())

    def test_stage3_missing_recovery_fails(self):
        p,df=c.demo_risk(3);df['credit_impaired']=1;df['stage3_pv_recoveries']=np.nan
        with self.assertRaises(ValueError):c.calc_ecl(df,p)

    def test_counts_and_absorbing_default(self):
        p,_=c.demo_risk(3)
        counts=pd.DataFrame([dict(from_rating=a,to_rating=b,count=round(p[i,j]*1000000)) for i,a in enumerate(c.STATES) for j,b in enumerate(c.STATES)])
        m=c.transition_matrix(counts)
        np.testing.assert_allclose(m.sum(axis=1),1)
        counts.loc[len(counts)]=['D','R1',1]
        with self.assertRaises(ValueError): c.transition_matrix(counts)

    def test_probability_weighted_ecl(self):
        p,df=c.demo_risk(30)
        scenarios=pd.DataFrame({'scenario':['a','b'],'weight':[.7,.3],'pd_multiplier':[1,2],'lgd_multiplier':[1,1.1],'recovery_multiplier':[1,.8]})
        detail,w=c.scenario_ecl(df,p,scenarios)
        a=c.calc_ecl(df,p).ecl.sum()
        b=c.calc_ecl(df,c.stress_matrix(p,2),1.1,.8).ecl.sum()
        self.assertAlmostEqual(w.ecl.sum(),.7*a+.3*b)
        scenarios['weight']=[.6,.3]
        with self.assertRaises(ValueError):c.scenario_ecl(df,p,scenarios)

    def test_cashflow_npv_not_undiscounted(self):
        cf=pd.DataFrame({'year':[0,1,2],'cost':[100,0,0],'operational_savings':[0,60,60],'credit_loss_savings':[0,0,0],'incremental_net_margin':[0,0,0]})
        a,s=c.economic_effect(cf,.10)
        self.assertAlmostEqual(s['NPV'],-100+60/1.1+60/1.1**2)
        self.assertAlmostEqual(s['ROI_undiscounted'],.2)
        self.assertEqual(s['payback_year_end'],2)
        self.assertNotAlmostEqual(s['NPV'],a.net.sum())

    def test_split_disjoint(self):
        y=pd.Series([0,1]*500)
        parts=c.split_indices(y)
        self.assertEqual(sum(map(len,parts)),1000)
        self.assertEqual(len(set(np.concatenate(parts))),1000)
        self.assertEqual(list(map(len,parts)),[600,200,100,100])

    def test_temporal_split_matured_labels(self):
        dates=pd.Series(pd.date_range('2010-01-01',periods=1000))
        ends=dates+pd.Timedelta(days=10)
        y=pd.Series([0,1]*500)
        tr,ca,po,te=c.split_indices(y,dates,ends)
        self.assertLess(ends.iloc[tr].max(),dates.iloc[ca].min())
        self.assertLess(ends.iloc[ca].max(),dates.iloc[po].min())
        self.assertLess(ends.iloc[po].max(),dates.iloc[te].min())
        with self.assertRaises(ValueError):c.split_indices(y,dates,None)

    def test_linear_explanation_and_missing_decision(self):
        data=c.demo_data(1500)
        x=c.engineer(data.drop(columns=['TARGET','SK_ID_CURR']))
        y=data.TARGET
        tr,ca,po,te=c.split_indices(y)
        model=c.make_model('LR_WoE',x);model.fit(x.iloc[tr],y.iloc[tr])
        cal=c.calibrate(model,x.iloc[ca],y.iloc[ca])
        applicant=x.iloc[te[0]].to_dict()
        decision=c.make_credit_decision(applicant,model,cal,x.columns.tolist())
        z=model.named_steps['woe'].transform(pd.DataFrame([applicant]))[0]
        b=model.named_steps['model']
        log_odds=cal.intercept_[0]+cal.coef_[0,0]*(b.intercept_[0]+np.sum(z*b.coef_[0]))
        self.assertAlmostEqual(expit(log_odds),decision['pd_score'])
        missing=c.make_credit_decision({},model,cal,x.columns.tolist())
        self.assertEqual(missing['verdict'],'MANUAL REVIEW')
        self.assertIsNone(missing['pd_score'])


if __name__=='__main__':
    unittest.main(verbosity=2)

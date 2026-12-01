#!/usr/bin/env python3
"""Учебное приложение к главе. Метрики не подгоняются под рукопись.
Home Credit TARGET != документированная 12m PD. См. README перед запуском.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import ks_2samp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, TimeSeriesSplit
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, log_loss
from sklearn.calibration import calibration_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
RATINGS = ['R1','R2','R3','R4','R5','R6','R7']
STATES = RATINGS + ['D']
PD_EDGES = np.array([.005,.015,.04,.10,.20,.40])


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def boolean_column(s, name):
    require(s.notna().all(), f'{name}: пропуски недопустимы')
    require(s.isin([0,1,True,False]).all(), f'{name}: ожидается 0/1')
    return s.astype(bool)


def rating_of(p):
    p = np.asarray(p, dtype=float)
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'Вероятность вне [0,1]')
    return np.asarray(RATINGS)[np.searchsorted(PD_EDGES, p, side='right')]


def engineer(df):
    df = df.copy()
    if 'DAYS_EMPLOYED' in df:
        bad = df['DAYS_EMPLOYED'].eq(365243)
        df['DAYS_EMPLOYED_ANOM'] = bad.astype(int)
        df.loc[bad, 'DAYS_EMPLOYED'] = np.nan
    if {'AMT_CREDIT','AMT_INCOME_TOTAL'} <= set(df):
        den = df['AMT_INCOME_TOTAL'].where(df['AMT_INCOME_TOTAL'] > 0)
        df['CREDIT_ANNUAL_INCOME_RATIO'] = df['AMT_CREDIT'] / den
    if {'AMT_ANNUITY','AMT_INCOME_TOTAL'} <= set(df):
        den = df['AMT_INCOME_TOTAL'].where(df['AMT_INCOME_TOTAL'] > 0)
        df['ANNUITY_ANNUAL_INCOME_RATIO'] = df['AMT_ANNUITY'] / den
    if {'DAYS_EMPLOYED','DAYS_BIRTH'} <= set(df):
        df['CURRENT_JOB_AGE_RATIO'] = df['DAYS_EMPLOYED'] / df['DAYS_BIRTH'].replace(0, np.nan)
    ext = [c for c in ['EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3'] if c in df]
    if ext:
        df['EXT_SOURCE_MEAN'] = df[ext].mean(axis=1)
    return df.replace([np.inf,-np.inf], np.nan)


class WoETransformer(BaseEstimator, TransformerMixin):
    """Сглаженный WoE. Числовые бины монотонны по train event rate.
    Направление выбирается по train IV, категорические значения не упорядочены.
    Неизвестные категории получают нейтральный WoE=0. Пропуски — отдельный бин.
    """
    def __init__(self, n_bins=10, smoothing=.5):
        self.n_bins = n_bins
        self.smoothing = smoothing

    def _keys(self, s, spec):
        if spec['kind'] == 'numeric':
            v = pd.to_numeric(s, errors='coerce').to_numpy(dtype=float)
            keys = np.searchsorted(spec['cuts'], v, side='right').astype(str)
            keys[np.isnan(v)] = '__MISSING__'
            return pd.Series(keys, index=s.index)
        return s.astype('string').fillna('__MISSING__').astype(str)

    def _mapping(self, keys, y):
        z = pd.DataFrame({'k':np.asarray(keys), 'y':np.asarray(y)})
        g = z.groupby('k')['y'].agg(['sum','count'])
        b = g['sum'] + self.smoothing
        good = g['count'] - g['sum'] + self.smoothing
        bp, gp = b / b.sum(), good / good.sum()
        w = np.log(gp / bp)
        return w.to_dict(), float(((gp-bp)*w).sum())

    def fit(self, X, y):
        X = pd.DataFrame(X).copy()
        self.columns_ = X.columns.tolist()
        self.specs_, rows = {}, []
        for c in self.columns_:
            s = X[c]
            if pd.api.types.is_numeric_dtype(s):
                vals = pd.to_numeric(s, errors='coerce').dropna()
                cuts0 = np.unique(vals.quantile(np.linspace(0,1,self.n_bins+1)[1:-1]).values)
                candidates = []
                for increasing in [True,False]:
                    cuts = cuts0.copy()
                    while len(cuts):
                        keys = np.searchsorted(cuts, s.to_numpy(dtype=float), side='right')
                        z = pd.DataFrame({'k':keys,'y':np.asarray(y),'ok':s.notna().to_numpy()})
                        rates = z[z.ok].groupby('k')['y'].mean()
                        dif = np.diff(rates.values)
                        violations = np.flatnonzero(dif < 0 if increasing else dif > 0)
                        if not len(violations):
                            break
                        k = int(rates.index[violations[0]])
                        cuts = np.delete(cuts, min(k, len(cuts)-1))
                    spec = {'kind':'numeric','cuts':cuts.tolist()}
                    mapping, iv = self._mapping(self._keys(s,spec), y)
                    candidates.append((iv,spec,mapping))
                iv, spec, mapping = max(candidates,key=lambda z:z[0])
            else:
                spec = {'kind':'category'}
                mapping,iv = self._mapping(self._keys(s,spec),y)
            spec['mapping'] = mapping
            self.specs_[c] = spec
            rows.append({'feature':str(c),'train_IV':iv,'n_bins':len(mapping)})
        self.iv_ = pd.DataFrame(rows)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([self._keys(X[c],self.specs_[c]).map(self.specs_[c]['mapping']).fillna(0).values for c in self.columns_]).astype(float)


def tree_preprocessor(X):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in X if c not in num]
    blocks = []
    if num:
        blocks.append(('numeric', SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),num))
    if cat:
        blocks.append(('categorical', Pipeline([('imputer',SimpleImputer(strategy='constant',fill_value='__MISSING__')),('ohe',OneHotEncoder(handle_unknown='ignore',min_frequency=10,sparse_output=True))]),cat))
    return ColumnTransformer(blocks)


def make_model(name, X, params=None, fast=False):
    if name == 'LR_WoE':
        return Pipeline([('woe',WoETransformer()),('model',LogisticRegression(C=1,max_iter=2000,random_state=SEED))])
    if name == 'RandomForest':
        est = RandomForestClassifier(n_estimators=50 if fast else 300,min_samples_leaf=10,max_features='sqrt',n_jobs=-1,random_state=SEED)
    else:
        from xgboost import XGBClassifier
        config = dict(n_estimators=100 if fast else 400,max_depth=3,learning_rate=.04,subsample=.8,colsample_bytree=.8,reg_lambda=5,tree_method='hist',n_jobs=2,random_state=SEED,eval_metric='logloss')
        config.update(params or {})
        est = XGBClassifier(**config)
    return Pipeline([('preprocess',tree_preprocessor(X)),('model',est)])


def raw_score(model, X):
    if hasattr(model,'decision_function'):
        return np.asarray(model.decision_function(X))
    return logit(np.clip(model.predict_proba(X)[:,1],1e-8,1-1e-8))


def calibrate(model, X, y):
    cal = LogisticRegression(C=1e6,max_iter=2000)
    cal.fit(raw_score(model,X).reshape(-1,1), y)
    require(cal.coef_[0,0] > 0,'Калибровка переворачивает ранжирование: остановка для диагностики')
    return cal


def predict(model, cal, X):
    return cal.predict_proba(raw_score(model,X).reshape(-1,1))[:,1]


def metric_row(name, y, p):
    auc = roc_auc_score(y,p)
    return dict(model=name,n_test=len(y),event_rate=float(np.mean(y)),ROC_AUC=auc,Gini=2*auc-1,KS=ks_2samp(p[np.asarray(y)==1],p[np.asarray(y)==0]).statistic,Brier=brier_score_loss(y,p),LogLoss=log_loss(y,p,labels=[0,1]))


def split_indices(y, dates=None, label_end=None):
    idx = np.arange(len(y))
    if dates is None:
        tr, rest = train_test_split(idx,test_size=.4,stratify=y,random_state=SEED)
        ca, rest = train_test_split(rest,test_size=.5,stratify=y.iloc[rest],random_state=43)
        po, te = train_test_split(rest,test_size=.5,stratify=y.iloc[rest],random_state=44)
    else:
        require(dates.notna().all(),'Не распознаны даты')
        unique = np.sort(dates.unique())
        require(len(unique)>=20,'Слишком мало уникальных дат для четырёх временных частей')
        bounds = [pd.Timestamp(unique[int(len(unique)*v)]) for v in [.6,.8,.9]]
        tr=idx[(dates < bounds[0]).values]
        ca=idx[((dates>=bounds[0]) & (dates<bounds[1])).values]
        po=idx[((dates>=bounds[1]) & (dates<bounds[2])).values]
        te=idx[(dates>=bounds[2]).values]
        require(label_end is not None and label_end.notna().all(),'Для временного режима нужен --label-end-column: дата, к которой известен исход')
        require((label_end>=dates).all(),'Дата известности исхода раньше заявки')
        tr=tr[(label_end.iloc[tr] < bounds[0]).values]
        ca=ca[(label_end.iloc[ca] < bounds[1]).values]
        po=po[(label_end.iloc[po] < bounds[2]).values]
    for label,part in [('train',tr),('calibration',ca),('policy',po),('test',te)]:
        require(len(part)>0 and y.iloc[part].nunique()==2,f'{label}: пустая выборка или один класс')
    return tr,ca,po,te


def tune_xgb(X,y,trials,chronological=False,label_end=None,dates=None,fast=False):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if chronological:
        # Только уникальные календарные даты, без разрыва групп одной даты.
        u=np.sort(dates.unique())
        folds=[]
        for a,b in TimeSeriesSplit(n_splits=3).split(u):
            aidx=np.flatnonzero(dates.isin(u[a]).values)
            bidx=np.flatnonzero(dates.isin(u[b]).values)
            aidx=aidx[(label_end.iloc[aidx] < dates.iloc[bidx].min()).values]
            require(len(aidx)>0 and y.iloc[aidx].nunique()==2 and y.iloc[bidx].nunique()==2,'Недостаточно зрелых исходов в temporal CV')
            folds.append((aidx,bidx))
    else:
        folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED).split(X,y))
    def objective(trial):
        params=dict(max_depth=trial.suggest_int('max_depth',2,6),min_child_weight=trial.suggest_float('min_child_weight',2,30,log=True),learning_rate=trial.suggest_float('learning_rate',.015,.12,log=True),reg_lambda=trial.suggest_float('reg_lambda',1,30,log=True),subsample=trial.suggest_float('subsample',.65,1),colsample_bytree=trial.suggest_float('colsample_bytree',.65,1))
        auc=[]
        for a,b in folds:
            model=make_model('XGBoost',X,params,fast)
            model.fit(X.iloc[a],y.iloc[a])
            auc.append(roc_auc_score(y.iloc[b],model.predict_proba(X.iloc[b])[:,1]))
        return float(np.mean(auc))
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=SEED,n_startup_trials=min(5,max(1,trials//3))))
    study.optimize(objective,n_trials=trials)
    return study.best_params,study.trials_dataframe()


def psi(reference,current):
    edges=np.unique(np.r_[-np.inf,np.quantile(reference,np.linspace(0,1,11)[1:-1]),np.inf])
    e=np.histogram(reference,bins=edges)[0].astype(float)+.5
    a=np.histogram(current,bins=edges)[0].astype(float)+.5
    e/=e.sum();a/=a.sum()
    return float(np.sum((a-e)*np.log(a/e)))


def transition_matrix(counts):
    needed={'from_rating','to_rating','count'}
    require(needed <= set(counts),'transition counts: нужны from_rating,to_rating,count')
    require(counts.from_rating.isin(STATES).all() and counts.to_rating.isin(STATES).all(),'Неизвестный рейтинг')
    n=pd.to_numeric(counts['count'],errors='coerce')
    require(n.notna().all() and np.isfinite(n).all() and (n>=0).all() and (n==np.floor(n)).all(),'count должен быть целым неотрицательным')
    counts=counts.assign(count=n)
    require(not ((counts.from_rating=='D') & (counts.to_rating!='D') & (n>0)).any(),'Модель первого дефолта не допускает выход из D')
    a=counts.pivot_table(index='from_rating',columns='to_rating',values='count',aggfunc='sum',fill_value=0).reindex(index=STATES,columns=STATES,fill_value=0).to_numpy(dtype=float)
    require((a[:7].sum(axis=1)>0).all(),'Нет наблюдений для некоторых начальных классов; нельзя молча подставлять вероятности')
    a[-1]=0;a[-1,-1]=1
    a/=a.sum(axis=1,keepdims=True)
    return a


def stress_matrix(p,multiplier):
    require(multiplier>0,'Множитель должен быть положительным')
    q=p.copy()
    for i in range(7):
        old=p[i,-1]; new=min(old*multiplier,1)
        q[i,:7]=p[i,:7]*((1-new)/(1-old)) if old<1 else 0
        q[i,-1]=1 if old==1 else new
    return q


def pd_structure(p,years):
    powers=[];cur=np.eye(8)
    for t in range(years):
        cur=cur@p;powers.append(cur[:7,-1].copy())
    f=np.column_stack(powers)
    marginal=np.diff(np.column_stack([np.zeros(7),f]),axis=1)
    survival=1-np.column_stack([np.zeros(7),f[:,:-1]])
    conditional=np.divide(marginal,survival,out=np.zeros_like(marginal),where=survival>1e-14)
    require((marginal>=-1e-12).all(),'Кумулятивная PD убывает')
    return f,np.maximum(marginal,0),conditional


def validate_portfolio(df):
    cols={'loan_id','rating','ead','remaining_years','eir','lgd','sicr','dpd','credit_impaired','stage3_pv_recoveries'}
    require(cols<=set(df),f'Портфель: отсутствуют {sorted(cols-set(df))}')
    require(df.loan_id.notna().all() and df.loan_id.is_unique,'loan_id должен быть уникальным')
    df=df.copy()
    for c in ['ead','remaining_years','eir','lgd','dpd']:
        df[c]=pd.to_numeric(df[c],errors='coerce')
        require(np.isfinite(df[c]).all(),f'{c}: нечисловые/пустые значения')
    require(df.rating.isin(STATES).all(),'Неизвестный рейтинг портфеля')
    require((df.ead>0).all() and (df.eir>=0).all(),'ead>0, eir>=0')
    require(((df.lgd>=0)&(df.lgd<=1)).all(),'lgd вне [0,1]')
    require((df.dpd>=0).all() and (df.remaining_years>=1).all() and (df.remaining_years==np.floor(df.remaining_years)).all(),'Поддерживаются целые оставшиеся годы >=1 и dpd>=0')
    df['sicr']=boolean_column(df.sicr,'sicr')
    df['credit_impaired']=boolean_column(df.credit_impaired,'credit_impaired')
    df['stage']=np.where(df.credit_impaired|df.rating.eq('D')|df.dpd.ge(90),3,np.where(df.sicr|df.dpd.ge(30),2,1))
    recovery=pd.to_numeric(df.stage3_pv_recoveries,errors='coerce')
    impaired=df.stage.eq(3)
    require(np.isfinite(recovery[impaired]).all() and (recovery[impaired]>=0).all() and (recovery[impaired]<=df.loc[impaired,'ead']).all(),'Stage 3: требуется PV чистых взысканий в [0,EAD] на отчётную дату')
    df['stage3_pv_recoveries']=recovery
    return df


def calc_ecl(portfolio,p,lgd_multiplier=1,recovery_multiplier=1):
    """Годовая учебная сетка; SICR определяется вне функции.
    LGD для Stage 1/2: стоимость потерь на дату дефолта.
    Stage 3: EAD минус PV чистых взысканий на отчётную дату.
    30/90 dpd здесь консервативные не опровергаемые в примере backstop.
    POCI, floating EIR, revolving, fractions of year не поддерживаются.
    """
    require(lgd_multiplier>0 and 0<=recovery_multiplier<=1,'Некорректный стресс LGD/взысканий')
    df=validate_portfolio(portfolio)
    horizon=int(df.remaining_years.max())
    _,m,_=pd_structure(p,horizon)
    losses=[]
    for row in df.itertuples(index=False):
        if row.stage==3:
            ecl=max(row.ead-row.stage3_pv_recoveries*recovery_multiplier,0)
        else:
            i=RATINGS.index(row.rating)
            h=1 if row.stage==1 else int(row.remaining_years)
            t=np.arange(1,h+1)
            # EAD на начало годового интервала, линейная амортизация — допущение.
            ead_t=row.ead*(1-(t-1)/row.remaining_years)
            lgd=min(row.lgd*lgd_multiplier,1)
            ecl=np.sum(m[i,:h]*lgd*ead_t/(1+row.eir)**t)
        losses.append(float(ecl))
    df['ecl']=losses
    return df



def scenario_ecl(portfolio, p, scenarios):
    cols={'scenario','weight','pd_multiplier','lgd_multiplier','recovery_multiplier'}
    require(cols<=set(scenarios),'scenarios: неверные столбцы')
    require(scenarios.scenario.notna().all() and scenarios.scenario.is_unique,'Названия сценариев должны быть уникальными')
    scenarios=scenarios.copy()
    for col in cols-{'scenario'}:
        scenarios[col]=pd.to_numeric(scenarios[col],errors='coerce')
        require(np.isfinite(scenarios[col]).all(),f'Сценарий {col}: некорректное значение')
    require((scenarios.weight>=0).all() and np.isclose(scenarios.weight.sum(),1),'Веса должны быть >=0 и в сумме 1')
    frames=[]
    for s in scenarios.itertuples(index=False):
        e=calc_ecl(portfolio,stress_matrix(p,s.pd_multiplier),s.lgd_multiplier,s.recovery_multiplier)
        e=e[['loan_id','stage','ead','ecl']].copy()
        e['scenario']=s.scenario;e['weight']=s.weight;e['weighted_ecl']=e.ecl*s.weight
        frames.append(e)
    detail=pd.concat(frames,ignore_index=True)
    weighted=detail.groupby('loan_id',sort=False).agg(stage=('stage','first'),ead=('ead','first'),ecl=('weighted_ecl','sum')).reset_index()
    return detail,weighted


def economic_effect(cf,discount_rate):
    require(discount_rate>=0,'Ставка дисконтирования должна быть >=0')
    required={'year','cost','operational_savings','credit_loss_savings','incremental_net_margin'}
    require(required<=set(cf),'Некорректные столбцы cashflows')
    cf=cf.copy().sort_values('year')
    for c in required:
        cf[c]=pd.to_numeric(cf[c],errors='coerce')
        require(np.isfinite(cf[c]).all() and (cf[c]>=0).all(),f'cashflows {c}: ожидаются конечные неотрицательные значения')
    require(cf.year.is_unique and (cf.year==np.floor(cf.year)).all(),'Годы должны быть уникальными целыми >=0')
    cf['benefits']=cf.operational_savings+cf.credit_loss_savings+cf.incremental_net_margin
    cf['net']=cf.benefits-cf.cost
    cf['discounted_net']=cf.net/(1+discount_rate)**cf.year
    cf['cumulative_net']=cf.net.cumsum()
    cf['cumulative_discounted_net']=cf.discounted_net.cumsum()
    require(cf.cost.sum()>0,'Суммарные затраты должны быть >0')
    def payback(column):
        # Только конец наблюдаемого года, не интерполяция внутри года.
        values=cf[column].values
        if not (values<0).any():
            return 'нет наблюдаемого отрицательного накопленного потока'
        first=np.flatnonzero(values<0)[0]
        candidates=np.flatnonzero((values>=0)&(np.arange(len(values))>first))
        return int(cf.year.iloc[candidates[0]]) if len(candidates) else None
    stats=dict(NPV=float(cf.discounted_net.sum()),ROI_undiscounted=float(cf.net.sum()/cf.cost.sum()),payback_year_end=payback('cumulative_net'),discounted_payback_year_end=payback('cumulative_discounted_net'),discount_rate=discount_rate)
    return cf,stats


def make_credit_decision(applicant,model,calibrator,feature_columns,approve=.06,decline=.14):
    require(0<=approve<decline<=1,'Некорректные пороги')
    t=time.perf_counter()
    missing=[c for c in feature_columns if c not in applicant]
    trace=[{'step':'schema_validation','utc':datetime.now(timezone.utc).isoformat(),'missing_fields':missing}]
    if missing:
        return dict(verdict='MANUAL REVIEW',reason_codes=['MISSING_FIELDS'],pd_score=None,rating=None,ecl=None,credit_terms=None,explanation=None,audit=trace,latency_ms=(time.perf_counter()-t)*1000)
    X=pd.DataFrame([applicant])[feature_columns]
    p=float(predict(model,calibrator,X)[0])
    reasons=[]
    birth=applicant.get('DAYS_BIRTH')
    if birth is not None and pd.notna(birth) and -birth/365.25<18:
        reasons.append('AGE_UNDER_18')
    verdict='DECLINE' if reasons or p>decline else ('APPROVE' if p<approve else 'MANUAL REVIEW')
    reasons=reasons or ['PD_BELOW_APPROVE' if verdict=='APPROVE' else ('PD_ABOVE_DECLINE' if verdict=='DECLINE' else 'PD_GRAY_ZONE')]
    explanation=None
    if 'woe' in model.named_steps:
        z=model.named_steps['woe'].transform(X)[0]
        contributions=z*model.named_steps['model'].coef_[0]*calibrator.coef_[0,0]
        order=np.argsort(np.abs(contributions))[::-1][:5]
        explanation={'method':'exact_linear_contributions','scale':'calibrated_log_odds','top_factors':[{'feature':feature_columns[i],'value':float(contributions[i])} for i in order]}
    trace.append({'step':'score_and_route','utc':datetime.now(timezone.utc).isoformat(),'reason_codes':reasons})
    return dict(verdict=verdict,reason_codes=reasons,pd_score=p,rating=str(rating_of([p])[0]),ecl=None,ecl_status='not_computed_without_contract_and_validated_risk_inputs',credit_terms=None,explanation=explanation,audit=trace,latency_ms=(time.perf_counter()-t)*1000)


def demo_data(n):
    rng=np.random.default_rng(SEED)
    age=rng.integers(21,70,n)
    income=rng.lognormal(10.5,.5,n)
    ext=rng.beta(3,3,n)
    X=pd.DataFrame({'SK_ID_CURR':np.arange(n),'DAYS_BIRTH':-age*365,'DAYS_EMPLOYED':-rng.integers(0,5000,n),'AMT_INCOME_TOTAL':income,'AMT_CREDIT':rng.lognormal(11,.5,n),'AMT_ANNUITY':rng.lognormal(8,.4,n),'EXT_SOURCE_2':ext,'NAME_INCOME_TYPE':rng.choice(['Working','Pensioner','Commercial'],n)})
    p=expit(-2+.018*(40-age)+2.0*(.5-ext))
    X['TARGET']=rng.binomial(1,p)
    X.loc[rng.choice(n,n//20,replace=False),'DAYS_EMPLOYED']=365243
    X.loc[rng.choice(n,n//10,replace=False),'EXT_SOURCE_2']=np.nan
    return X


def demo_risk(n=500):
    rng=np.random.default_rng(77)
    pd1=np.array([.0025,.01,.0275,.07,.15,.30,.60])
    a=np.zeros((8,8))
    for i in range(7):
        a[i,-1]=pd1[i]
        a[i,i]=.85*(1-pd1[i])
        others=np.exp(-np.abs(np.arange(7)-i)).astype(float);others[i]=0
        a[i,:7]+=.15*(1-pd1[i])*others/others.sum()
    a[-1,-1]=1
    df=pd.DataFrame({'loan_id':np.arange(n),'rating':rng.choice(RATINGS,n),'ead':rng.lognormal(10,.5,n),'remaining_years':rng.integers(1,21,n),'eir':.12,'lgd':.45,'sicr':rng.binomial(1,.1,n),'dpd':rng.choice([0,35,95],n,p=[.85,.1,.05]),'credit_impaired':rng.binomial(1,.02,n)})
    df['stage3_pv_recoveries']=df.ead*.4
    return a,df


def run_risk(args,out,summary):
    if args.demo:
        p,portfolio=demo_risk()
        source='EXPLICIT_SYNTHETIC_DEMO'
    elif args.transition_counts:
        require(args.transition_period_months==12,'Годовая модель требует подтверждения --transition-period-months 12')
        p=transition_matrix(pd.read_csv(args.transition_counts))
        portfolio=pd.read_csv(args.portfolio) if args.portfolio else None
        source='USER_SUPPLIED_ANNUAL_COUNTS_NOT_INDEPENDENTLY_VALIDATED'
    else:
        return None,{'status':'not_run','reason':'Нет исторических переходов; Home Credit не заменяет их'}
    pd.DataFrame(p,index=STATES,columns=STATES).to_csv(out/'transition_base.csv')
    ps=stress_matrix(p,args.stress_pd_multiplier)
    pd.DataFrame(ps,index=STATES,columns=STATES).to_csv(out/'transition_stress.csv')
    years=max(10,int(portfolio.remaining_years.max())) if portfolio is not None else 10
    f,m,q=pd_structure(p,years)
    for name,v in [('cumulative_pd',f),('marginal_pd',m),('conditional_pd',q)]:
        pd.DataFrame(v,index=RATINGS,columns=[f'year_{i+1}' for i in range(years)]).to_csv(out/f'{name}.csv')
    a=np.eye(7)-p[:7,:7]
    if np.linalg.matrix_rank(a)==7:
        fundamental=np.linalg.solve(a,np.eye(7))
        pd.DataFrame(fundamental,index=RATINGS,columns=RATINGS).to_csv(out/'fundamental_matrix.csv')
    pd.DataFrame([{'rating':r,'year1_PD':p[i,-1],'lower_score_bound':([0]+PD_EDGES.tolist())[i],'upper_score_bound':(PD_EDGES.tolist()+[1])[i]} for i,r in enumerate(RATINGS)]).to_csv(out/'transition_score_scale_check.csv',index=False)
    result={'p':p,'f':f,'base':None,'stress':None}
    if portfolio is not None:
        base=calc_ecl(portfolio,p)
        stress=calc_ecl(portfolio,ps,args.stress_lgd_multiplier,args.stress_recovery_multiplier)
        base.to_csv(out/'ecl_base_contracts.csv',index=False)
        stress.to_csv(out/'ecl_stress_contracts.csv',index=False)
        stage=base.groupby('stage').agg(contracts=('loan_id','count'),EAD=('ead','sum'),ECL=('ecl','sum')).reindex([1,2,3],fill_value=0)
        stage['stress_ECL']=stress.groupby('stage').ecl.sum().reindex([1,2,3],fill_value=0)
        stage.to_csv(out/'ecl_by_stage.csv')
        ead=base.ead.sum();b=base.ecl.sum();s=stress.ecl.sum()
        summary.extend([dict(section='5-6',metric=k,value=float(v),basis=source) for k,v in {'EAD':ead,'ECL_base':b,'ECL_stress':s,'ECL_base_over_EAD':b/ead,'ECL_stress_over_EAD':s/ead,'delta_ECL':s-b,'delta_ECL_over_EAD':(s-b)/ead,'relative_ECL_change':s/b-1 if b>0 else np.nan}.items()])
        result.update(base=base,stress=stress)
        if args.scenarios or args.demo:
            scenarios=pd.read_csv(args.scenarios) if args.scenarios else pd.DataFrame({'scenario':['base','upside','downside'],'weight':[.6,.2,.2],'pd_multiplier':[1,.75,1.4],'lgd_multiplier':[1,.9,1.15],'recovery_multiplier':[1,1,.8]})
            detail,weighted=scenario_ecl(portfolio,p,scenarios)
            scenarios.to_csv(out/'scenario_assumptions.csv',index=False)
            detail.to_csv(out/'ecl_scenarios_detail.csv',index=False)
            weighted.to_csv(out/'ecl_probability_weighted.csv',index=False)
            summary.append(dict(section='5.7',metric='scenario_weighted_ECL',value=float(weighted.ecl.sum()),basis=source+'_supplied_scenario_weights_not_macro_estimated'))
    return result,dict(status='run',source=source,annual_stationary_matrix=True,stress_type='sensitivity_not_calibrated_macro_scenario',stage_transfers_under_stress=False,portfolio_link_to_scoring='separate_risk_inputs_not_inferred_from_HOME_CREDIT',staging='external_SICR_with_30_90_dpd_backstops',amortisation='linear_beginning_of_year',POCI=False)


def plot_outputs(out,y,preds,ratings,coef,risk,cf,tag):
    def save(name,title):
        plt.title(title+'\n'+tag,fontsize=10);plt.tight_layout();plt.savefig(out/name,dpi=140);plt.close()
    plt.figure(figsize=(8,5))
    for name,p in preds.items():
        fpr,tpr,_=roc_curve(y,p);plt.plot(fpr,tpr,label=f'{name}: {roc_auc_score(y,p):.3f}')
    plt.plot([0,1],[0,1],'--',color='grey');plt.xlabel('FPR');plt.ylabel('TPR');plt.legend()
    save('chart1_roc.png',f'ROC: held-out test n={len(y)}')
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].bar(ratings.index,ratings['count']);ax[0].set_title('Test rating counts')
    ax[1].plot(ratings.index,ratings.avg_pd,'o-',label='mean calibrated score')
    ax[1].plot(ratings.index,ratings.actual_event_rate,'o-',label='observed TARGET');ax[1].legend(fontsize=7)
    save('chart2_ratings.png','LR_WoE: held-out ratings, not validated IFRS PD')
    if risk:
        plt.figure(figsize=(9,5));plt.imshow(risk['p'][:7],vmin=0,vmax=1,cmap='Blues');plt.colorbar();plt.xticks(range(8),STATES);plt.yticks(range(7),RATINGS)
        save('chart3_transitions.png','Annual transitions: separate risk assumptions')
        plt.figure(figsize=(8,5))
        for i,r in enumerate(RATINGS):plt.plot(np.arange(1,risk['f'].shape[1]+1),risk['f'][i],label=r)
        plt.legend();plt.xlabel('years');plt.ylabel('cumulative first-default probability')
        save('chart4_lifetime_pd.png','Finite-horizon cumulative PD')
        if risk['base'] is not None:
            b=risk['base'].groupby('stage').ecl.sum().reindex([1,2,3],fill_value=0)/1000
            s=risk['stress'].groupby('stage').ecl.sum().reindex([1,2,3],fill_value=0)/1000
            plt.figure(figsize=(8,5));x=np.arange(3);plt.bar(x-.18,b,width=.36,label='base');plt.bar(x+.18,s,width=.36,label='sensitivity');plt.xticks(x,['Stage 1','Stage 2','Stage 3']);plt.legend();plt.ylabel('thousand currency units')
            save('chart5_ecl_stages.png','ECL: stages held fixed under stress')
            vals=[b.sum(),*(s-b).values,s.sum()];bottom=[0,b.sum(),b.sum()+s.iloc[0]-b.iloc[0],b.sum()+(s-b).iloc[:2].sum(),0]
            plt.figure(figsize=(8,5));plt.bar(['base','delta S1','delta S2','delta S3','stress'],vals,bottom=bottom);plt.ylabel('thousand currency units')
            save('chart6_ecl_waterfall.png','ECL reconciliation')
    plt.figure(figsize=(9,6));v=coef.reindex(coef.coef.abs().sort_values().index).tail(20);plt.barh(v.feature,v.coef);plt.xlabel('coefficient: train WoE feature')
    save('chart7_lr_coefficients.png','Signed coefficients, not SHAP and not causal effects')
    if cf is not None:
        plt.figure(figsize=(8,5));plt.plot(cf.year,cf.cumulative_net,'o-',label='undiscounted');plt.plot(cf.year,cf.cumulative_discounted_net,'o-',label='discounted');plt.axhline(0,color='grey');plt.legend();plt.ylabel('currency units')
        save('chart8_economics.png','Project cash flows: supplied assumptions')
    plt.figure(figsize=(7,5))
    for name,p in preds.items():
        obs,mean=calibration_curve(y,p,n_bins=8,strategy='quantile');plt.plot(mean,obs,'o-',label=name)
    plt.plot([0,1],[0,1],'--',color='grey');plt.legend();plt.xlabel('mean predicted TARGET score');plt.ylabel('observed TARGET')
    save('chart_calibration.png','Held-out calibration')


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,help='application_train.csv; никакой загрузки из сети')
    p.add_argument('--out',type=Path,default=Path('credit_results'))
    p.add_argument('--demo',action='store_true',help='ЯВНО включить синтетический тест, не эмпирический результат')
    p.add_argument('--demo-n',type=int,default=5000)
    p.add_argument('--date-column')
    p.add_argument('--label-end-column')
    p.add_argument('--trials',type=int,default=20,help='Optuna TPE, 0=без оптимизации')
    p.add_argument('--skip-xgb',action='store_true',help='Явно неполный запуск без XGBoost/Optuna')
    p.add_argument('--fast',action='store_true',help='Меньше деревьев: только smoke test')
    p.add_argument('--transition-counts',type=Path)
    p.add_argument('--transition-period-months',type=int)
    p.add_argument('--portfolio',type=Path)
    p.add_argument('--cashflows',type=Path)
    p.add_argument('--scenarios',type=Path,help='Сценарные веса/множители, отдельные допущения, не макрокалибровка')
    p.add_argument('--discount-rate',type=float,default=.12)
    p.add_argument('--stress-pd-multiplier',type=float,default=2.3)
    p.add_argument('--stress-lgd-multiplier',type=float,default=1.15)
    p.add_argument('--stress-recovery-multiplier',type=float,default=.8)
    p.add_argument('--shap',action='store_true',help='SHAP raw-logit базовой XGBoost; не объяснение откалиброванной PD')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    require(args.demo != bool(args.data),'Укажите либо --data, либо --demo')
    require(args.trials>=0,'trials>=0')
    require(not args.portfolio or args.transition_counts,'--portfolio требует --transition-counts')
    require(not args.scenarios or args.portfolio,'--scenarios требует --portfolio')
    require(not(args.demo and any([args.date_column,args.label_end_column,args.transition_counts,args.portfolio,args.cashflows,args.scenarios])),'Не смешивайте demo и эмпирические входы')
    require(bool(args.date_column)==bool(args.label_end_column),'Обе временные колонки должны быть указаны вместе')
    if not args.skip_xgb:
        import xgboost
        if args.trials:
            import optuna
    if args.shap:
        require(not args.skip_xgb,'SHAP требует XGBoost')
        import shap
    out=args.out
    require(not out.exists() or not any(out.iterdir()),'Выходной каталог должен быть пустым: исключите смешение запусков')
    out.mkdir(parents=True,exist_ok=True)
    started=datetime.now(timezone.utc).isoformat()
    source='EXPLICIT_SYNTHETIC_DEMO' if args.demo else 'HOME_CREDIT_APPLICATION_FILE_SUPPLIED_BY_USER'
    data=demo_data(args.demo_n) if args.demo else pd.read_csv(args.data)
    require({'TARGET','SK_ID_CURR'}<=set(data),'Нужны TARGET и SK_ID_CURR')
    require(data.SK_ID_CURR.is_unique and data.SK_ID_CURR.notna().all(),'Дубли/пропуски SK_ID_CURR: нужна группировка, запуск остановлен')
    require(data.TARGET.notna().all() and data.TARGET.isin([0,1]).all(),'TARGET должен быть 0/1 без пропусков')
    y=data.TARGET.astype(int)
    dates=pd.to_datetime(data[args.date_column],errors='coerce') if args.date_column else None
    ends=pd.to_datetime(data[args.label_end_column],errors='coerce') if args.label_end_column else None
    if dates is not None:
        order=np.argsort(dates.values,kind='stable')
        data=data.iloc[order].reset_index(drop=True);y=data.TARGET.astype(int)
        dates=dates.iloc[order].reset_index(drop=True);ends=ends.iloc[order].reset_index(drop=True)
    dropped=['TARGET','SK_ID_CURR']+[c for c in [args.date_column,args.label_end_column] if c]
    X=engineer(data.drop(columns=dropped))
    # scikit-learn categorical imputer expects np.nan, not pd.NA or None.
    for c in X.select_dtypes(exclude=np.number):
        X[c]=X[c].astype(object).where(X[c].notna(),np.nan)
    tr,ca,po,te=split_indices(y,dates,ends)
    missing=pd.DataFrame({'feature':X.columns,'train_missing_fraction':X.iloc[tr].isna().mean().values})
    missing.to_csv(out/'train_missingness.csv',index=False)
    groups=[]
    for name,ix in [('train',tr),('calibration',ca),('policy',po),('test',te)]:
        frame=pd.DataFrame({'SK_ID_CURR':data.SK_ID_CURR.iloc[ix].values,'split':name})
        groups.append(frame)
    pd.concat(groups).to_csv(out/'split_membership.csv',index=False)
    models={'LR_WoE':make_model('LR_WoE',X,fast=args.fast),'RandomForest':make_model('RandomForest',X,fast=args.fast)}
    tuning=None
    if not args.skip_xgb:
        models['XGBoost_base']=make_model('XGBoost',X,fast=args.fast)
        if args.trials:
            best,trials=tune_xgb(X.iloc[tr].reset_index(drop=True),y.iloc[tr].reset_index(drop=True),args.trials,dates is not None,ends.iloc[tr].reset_index(drop=True) if ends is not None else None,dates.iloc[tr].reset_index(drop=True) if dates is not None else None,args.fast)
            trials.to_csv(out/'optuna_trials.csv',index=False);save_json(out/'xgb_best_params.json',best)
            models['XGBoost_tuned']=make_model('XGBoost',X,best,args.fast)
            tuning='TPE_sequential_model_based_search_train_CV_only'
    preds,cals,metrics,summary={},{},[],[]
    for name,model in models.items():
        model.fit(X.iloc[tr],y.iloc[tr])
        cal=calibrate(model,X.iloc[ca],y.iloc[ca]);cals[name]=cal
        p=predict(model,cal,X.iloc[te]);preds[name]=p
        metrics.append(metric_row(name,y.iloc[te],p))
        raw=model.predict_proba(X.iloc[te])[:,1]
        metrics.append(metric_row(name+'_uncalibrated',y.iloc[te],raw))
    pd.DataFrame(metrics).to_csv(out/'model_metrics.csv',index=False)
    lr=models['LR_WoE'];cal=cals['LR_WoE']
    lr.named_steps['woe'].iv_.to_csv(out/'woe_iv_train.csv',index=False)
    save_json(out/'woe_bins_train.json',lr.named_steps['woe'].specs_)
    coef=pd.DataFrame({'feature':X.columns,'coef':lr.named_steps['model'].coef_[0]})
    coef.to_csv(out/'lr_woe_coefficients.csv',index=False)
    # Champion заранее зафиксирован, не выбран по test AUC.
    test=pd.DataFrame({'SK_ID_CURR':data.SK_ID_CURR.iloc[te].values,'TARGET':y.iloc[te].values})
    for name,p in preds.items():test[name]=p
    test['rating']=rating_of(preds['LR_WoE'])
    score=test['LR_WoE'].values
    test['verdict']=np.where(score<.06,'APPROVE',np.where(score>.14,'DECLINE','MANUAL REVIEW'))
    if 'DAYS_BIRTH' in X:
        underage=(-X.iloc[te]['DAYS_BIRTH'].to_numpy()/365.25)<18
        test.loc[underage,'verdict']='DECLINE'
    routing=test.groupby('verdict').agg(count=('TARGET','size'),event_rate=('TARGET','mean'))
    routing['fraction']=routing['count']/len(test)
    routing.to_csv(out/'routing_test_summary.csv')
    summary.append(dict(section='7',metric='STP_test_fraction',value=float(test.verdict.ne('MANUAL REVIEW').mean()),basis='observed_on_test_for_illustrative_policy_not_target_80_percent'))
    test.to_csv(out/'test_predictions.csv',index=False)
    dist=test.groupby('rating').agg(count=('TARGET','size'),avg_pd=('LR_WoE','mean'),actual_event_rate=('TARGET','mean')).reindex(RATINGS)
    dist['count']=dist['count'].fillna(0).astype(int)
    dist.to_csv(out/'rating_test_distribution.csv')
    # Пороги 6/14% — явно условная политика; оптимальный двузонный cut-off отдельно.
    pp=predict(lr,cal,X.iloc[po]);yp=y.iloc[po].values
    cuts=np.linspace(.005,.5,200)
    cost=pd.DataFrame([{'threshold':v,'FN':int(((pp<v)&(yp==1)).sum()),'FP':int(((pp>=v)&(yp==0)).sum())} for v in cuts])
    cost['cost_units']=10*cost.FN+cost.FP
    cost.to_csv(out/'cutoff_cost_policy_sample.csv',index=False)
    save_json(out/'policy.json',{'routing_approve':.06,'routing_decline':.14,'routing_basis':'illustrative_not_empirically_optimised','two_zone_min_cost_threshold':float(cost.loc[cost.cost_units.idxmin(),'threshold']),'FN_cost_assumption':10,'FP_cost_assumption':1,'score_horizon':'organiser_TARGET_not_validated_12m_PD'})
    trainp=predict(lr,cal,X.iloc[tr])
    drift=psi(trainp,preds['LR_WoE'])
    summary.append(dict(section='4',metric='PSI_train_vs_test_LR_score',value=drift,basis='diagnostic_distribution_comparison_not_temporal_monitoring' if dates is None else 'out_of_time_distribution_comparison'))
    decisions=[make_credit_decision(X.iloc[i].to_dict(),lr,cal,X.columns.tolist()) for i in te[:3]]
    save_json(out/'decision_examples.json',decisions)
    risk,risk_meta=run_risk(args,out,summary)
    cf=None;economics={'status':'not_run','reason':'Нет cashflows; экономический эффект не выводится из AUC'}
    if args.cashflows or args.demo:
        flows=pd.read_csv(args.cashflows) if args.cashflows else pd.DataFrame({'year':[0,1,2,3],'cost':[650000,0,220000,190000],'operational_savings':[0,180000,320000,380000],'credit_loss_savings':[0,250000,420000,520000],'incremental_net_margin':[0,90000,200000,280000]})
        cf,stats=economic_effect(flows,args.discount_rate)
        cf.to_csv(out/'project_cashflows_calculated.csv',index=False)
        save_json(out/'economic_metrics.json',stats)
        economics={'status':'run','basis':'EXPLICIT_SYNTHETIC_DEMO' if args.demo else 'user_supplied_cashflow_assumptions_not_causally_estimated',**stats}
        for k,v in stats.items():summary.append(dict(section='9',metric=k,value=v,basis=economics['basis']))
    for row in metrics:
        for k in ['ROC_AUC','Gini','KS','Brier','LogLoss']:
            summary.append(dict(section='3',metric=row['model']+'_'+k,value=row[k],basis=source))
    pd.DataFrame(summary).to_csv(out/'results_summary.csv',index=False)
    shap_meta='not_requested'
    if args.shap:
        pipe=models['XGBoost_base'];xp=pipe.named_steps['preprocess'].transform(X.iloc[te[:200]])
        if hasattr(xp,'toarray'):xp=xp.toarray()
        explainer=shap.TreeExplainer(pipe.named_steps['model'],model_output='raw')
        values=explainer(xp)
        np.savez_compressed(out/'shap_xgb_raw_logit.npz',values=values.values,base_values=values.base_values)
        pd.DataFrame({'feature':pipe.named_steps['preprocess'].get_feature_names_out(),'mean_abs_SHAP_raw_logit':np.abs(values.values).mean(axis=0)}).to_csv(out/'shap_global_raw_logit.csv',index=False)
        shap_meta='base_XGBoost_uncalibrated_raw_log_odds_not_final_calibrated_PD'
    plot_outputs(out,y.iloc[te].values,preds,dist,coef,risk,cf,source)
    rows=[('2.3','Home Credit либо явно demo','data_source','Home Credit TARGET не объявлен 12m default'),('2.7','Реальное временное разбиение только с date/label_end','split_membership.csv','Без дат — stratified, не OOT'),('3.7','LR+WoE/RF/XGB+TPE','model_metrics.csv','Числа в рукописи заменить фактическими'),('4.2','Пороги 0.5/1.5/4/10/20/40 процентов','rating_test_distribution.csv','Калибровка TARGET не тождественна калибровке IFRS PD'),('4.4-4.5','Исторические годовые counts либо demo','cumulative_pd.csv','Матрица не строится из одного application_train'),('5','Годовая учебная ECL-модель','ecl_base_contracts.csv','Не полноценный IFRS 9 engine; POCI не поддержан'),('6','Чувствительность PD/LGD/взысканий','ecl_by_stage.csv','Нет спутниковых макромоделей/прогноза капитала'),('7.8','Локальный Decision Engine','decision_examples.json','Не LOS/API; нет гарантии 3-15 секунд'),('8','Архитектура не реализована этим скриптом','manifest.json','Нет Airflow/MLflow/онлайн feature store'),('9','NPV по входным потокам','economic_metrics.json','Не оценка причинного эффекта внедрения')]
    pd.DataFrame(rows,columns=['chapter','implementation','artifact','limitation']).to_csv(out/'chapter_alignment.csv',index=False)
    versions={}
    for package in ['numpy','pandas','scipy','scikit-learn','matplotlib','xgboost','optuna','shap']:
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]=None
    hashes={}
    for path in [args.data,args.transition_counts,args.portfolio,args.cashflows,args.scenarios]:
        if path:hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest=dict(started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),data_source=source,python=platform.python_version(),versions=versions,input_sha256=hashes,args=vars(args),split='chronological_with_label_maturity' if dates is not None else 'stratified_random_NOT_out_of_time',split_sizes={k:len(v) for k,v in [('train',tr),('calibration',ca),('policy',po),('test',te)]},n_excluded_from_splits=len(X)-sum(map(len,[tr,ca,po,te])),target='organiser_TARGET_unknown_X_days_Y_instalments_not_regulatory_PD',champion='LR_WoE_predeclared',risk=risk_meta,economics=economics,tuning=tuning,shap=shap_meta,fast_smoke_test=args.fast,full_model_comparison=not args.skip_xgb and args.trials>0,files=sorted(p.name for p in out.iterdir()))
    save_json(out/'manifest.json',manifest)
    print(pd.DataFrame(metrics).to_string(index=False))
    print(f'Completed: {out.resolve()}. Source: {source}')
    return manifest


if __name__=='__main__':
    main()

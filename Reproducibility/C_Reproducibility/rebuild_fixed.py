"""Replay original notebook code for reported C experiments only. Generated from the bundled notebook. No OLS or prediction simulations."""
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
os.environ['MPLBACKEND']='Agg'


# Original notebook cell 2
import os
for _var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'
import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm, t
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import combinations
from IPython.display import display
from tqdm.auto import tqdm
from threadpoolctl import threadpool_limits, threadpool_info
import importlib, subprocess, sys, time, json, hashlib, sqlite3, shutil, platform, inspect, traceback, warnings

from dataclasses import dataclass
from types import SimpleNamespace
from scipy import stats
from scipy.linalg import solve
from scipy.special import fdtrc
Study_backend='local' # 'repository' to use the original library online
Study_root=Path('/content') if Path('/content').is_dir() else Path.cwd().resolve()
Study_output_root=Study_root/('ICP_6x3_local_results' if Study_backend=='local' else 'ICP_6x3_repository_results')
Study_repo_url='https://github.com/charliemzliu/STA2112-Project.git'
@dataclass
class LocalData:
    X: np.ndarray
    Y: np.ndarray
    environments: np.ndarray
    Causals: tuple
    @property
    def p(self): return self.X.shape[1]
    @property
    def E(self): return tuple(np.unique(self.environments))
    def extract(self,mask,S=None,add_intercept=False):
        x=self.X[mask][:,list(range(self.p)) if S is None else list(S)]
        return (np.column_stack((np.ones(len(x)),x)) if add_intercept else x),self.Y[mask]
    def get_environment(self,e,S=None,add_intercept=False): return self.extract(self.environments==e,S,add_intercept)
    def get_complement(self,e,S=None,add_intercept=False): return self.extract(self.environments!=e,S,add_intercept)
    def get_all(self,S=None,add_intercept=False): return self.extract(slice(None),S,add_intercept)
def local_sem(size,p,Coeff,mean,Variance,target,intervention,hidden):
    B=np.asarray(Coeff); order=[]; pending=set(range(p)); sd=np.sqrt(np.broadcast_to(Variance,(p,)))
    while pending:
        ready=[j for j in sorted(pending) if not (set(np.flatnonzero(B[j]))&pending)]
        if not ready: raise ValueError('Cyclic SEM')
        order.extend(ready); pending.difference_update(ready)
    blocks=[]
    for n,spec in zip(size,[([],[])]+list(intervention)):
        z=np.zeros((n,p)); do=dict(zip(*spec))
        for j in order:
            z[:,j]=do[j] if j in do else mean[j]+np.random.normal(0,sd[j],n)+z@B[j]
        blocks.append(z)
    z=np.vstack(blocks); obs=[j for j in range(p) if j not in set(hidden)|{target}]
    return LocalData(z[:,obs],z[:,target],np.repeat(np.arange(1,len(size)+1),size),tuple(k for k,j in enumerate(obs) if B[target,j]!=0))
def reference_icp(data,alpha=.05):
    # Direct OLS and Woodbury form of Method I, for numerical comparison.
    ps={}
    for k in range(data.p+1):
        for s in combinations(range(data.p),k):
            pe=[]
            for e in data.E:
                a,y=data.get_complement(e,s,True); x,v=data.get_environment(e,s,True)
                beta,_,rank,_=np.linalg.lstsq(a,y,rcond=None)
                if rank!=a.shape[1]: raise ValueError('Rank-deficient complement')
                res=y-a@beta; df=len(y)-a.shape[1]; variance=res@res/df
                d=v-x@beta; w=x.T@d; q=d@d-w@solve(a.T@a+x.T@x,w,assume_a='pos')
                pe.append(stats.f.sf(max(0.,q)/(len(v)*variance),len(v),df))
            ps[s]=min(1.,len(data.E)*min(pe))
    accepted=[s for s,p in ps.items() if p>=alpha]
    return SimpleNamespace(pvalues=ps,accepted_sets=accepted,selected=set.intersection(*(set(s) for s in accepted)) if accepted else set())
_local_columns={}
def fast_icp(data,method='I',alpha=.05,max_size=None,compute_ci=False):
    # Equivalent prediction quadratic: RSS_pooled - RSS_complement.
    # Compute all regressions using environment Gram matrices.
    if method!='I' or max_size is not None or compute_ci: raise ValueError('Local mode: exhaustive Method I only, no coefficient CIs.')
    p=data.p; envs=data.E; counts=np.array([np.count_nonzero(data.environments==e) for e in envs]); N=counts.sum()
    A=np.column_stack((np.ones(N),data.X,data.Y)); blocks=[A[data.environments==e] for e in envs]
    G=np.stack([a.T@a for a in blocks]); total=G.sum(axis=0); mats=np.concatenate((total[None],total[None]-G),axis=0)
    if p not in _local_columns:
        _local_columns[p]=[(list(combinations(range(p),k)),np.array([[0]+[j+1 for j in s] for s in combinations(range(p),k)])) for k in range(p+1)]
    ps={}
    for subsets,ix in _local_columns[p]:
        k=ix.shape[1]; gram=mats[:,ix[:,:,None],ix[:,None,:]]; rhs=mats[:,ix,-1]
        beta=np.linalg.solve(gram,rhs[...,None])[...,0]
        rss=mats[:,-1,-1,None]-np.sum(beta*rhs,axis=-1); df=N-counts-k; train=rss[1:]; q=rss[0]-train
        if (train<=0).any() or (q < -1e-7*np.maximum(1.,rss[0])).any(): raise ArithmeticError('Invalid quadratic')
        F=np.maximum(q,0.)/(counts[:,None]*train/df[:,None]); pv=np.minimum(1.,len(envs)*np.min(fdtrc(counts[:,None],df[:,None],F),axis=0))
        ps.update(zip(subsets,map(float,pv)))
    accepted=[s for s,pv in ps.items() if pv>=alpha]
    return SimpleNamespace(pvalues=ps,accepted_sets=accepted,selected=set.intersection(*(set(s) for s in accepted)) if accepted else set())
if Study_backend=='repository':
    Study_repo=Path.cwd().resolve() if (Path.cwd()/'src'/'hypothesis_tests.py').is_file() else Study_root/'STA2112-Project'
    if not Study_repo.exists(): subprocess.run(['git','clone',Study_repo_url,str(Study_repo)],check=True)
    sys.path.insert(0,str(Study_repo))
    import src.InterventionData as intervention
    import src.SEM_Simulation as sem
    import src.hypothesis_tests as hypo
    InterventionData=intervention.InterventionData; Linear_Gaussian_SEM=sem.Linear_Gaussian_SEM; Linear_Gaussian_DO=sem.Linear_Gaussian_DO; ICP=hypo.invariant_prediction
    Study_git=subprocess.run(['git','-C',str(Study_repo),'rev-parse','HEAD'],capture_output=True,text=True)
    Study_commit=Study_git.stdout.strip() if Study_git.returncode==0 else 'unknown'
    Study_sources={f:hashlib.sha256((Study_repo/'src'/f).read_bytes()).hexdigest() for f in ('InterventionData.py','SEM_Simulation.py','hypothesis_tests.py')}
else:
    InterventionData=LocalData; Linear_Gaussian_DO=local_sem; ICP=fast_icp
    Study_commit='not cloned; independent Method I implementation'
    Study_sources={'reference_url':'https://raw.githubusercontent.com/charliemzliu/STA2112-Project/main/src/hypothesis_tests.py','local_backend':'sufficient statistics; direct OLS/Woodbury cross-check'}
Study_output_root.mkdir(parents=True,exist_ok=True)
print('Backend:',Study_backend,'\nSource status:',Study_commit,'\nOutput:',Study_output_root)


display = lambda x: None


# Original notebook cell 4
def Summary(Sim,S_true):
  if len(S_true) >= 1:

    print("Coverage:", sum(s.issubset(S_true) for s in Sim) / len(Sim))
    print("Exact recovery:", sum(s == S_true for s in Sim) / len(Sim))

    # Jaccard similarity
    jaccard_scores = [
        len(s & S_true) / len(s | S_true)
        for s in Sim
    ]

    print("Mean Jaccard similarity:", np.mean(jaccard_scores))
    print("Std Jaccard similarity:", np.std(jaccard_scores))
  else:
    print("Coverage:", sum(int(not s) for s in Sim) / len(Sim))
    print("Exact recovery:", sum(int(not s) for s in Sim) / len(Sim))
    print("Mean Jaccard similarity: NA")


def Summary2(Sim,S_true):
  if len(S_true) >= 1:
    jaccard_scores = [
        len(s & S_true) / len(s | S_true)
        for s in Sim
    ]
    return (sum(s.issubset(S_true) for s in Sim) / len(Sim),sum(s == S_true for s in Sim) / len(Sim), np.mean(jaccard_scores))
  else:
    return (sum(int(not s) for s in Sim) / len(Sim),sum(int(not s) for s in Sim) / len(Sim),"NA")


# Original notebook cell 6
Study_phase = 'formal'            # 'pilot' or 'formal'
Study_R_pilot = 30
Study_R_formal = 300             # Commit to 300 or 500 before formal runs.
Study_run = True                 # False: load checkpoints and plot only.
Study_scope = 'all'              # 'all', 'benchmark', or 'main'; overlap is reused.
Study_seed = 2026
Study_alpha = 0.05
Study_threads = 1
Study_checkpoint_every = 1000
Study_models = {'M0':(0.,0.), 'M1':(0.,1.), 'M2':(1.,1.)}
Study_names = {'A':'Indirect','B':'Direct','C':'Stronger Direct','D':'Irrelevant Control',
               'E':'Proxy-targeted','F':'Fully Targeted'}
Study_interventions = {
    'A': [{},{0:2},{2:2}],
    'B': [{},{1:2},{2:2}],
    'C': [{},{1:4},{2:2}],
    'D': [{},{1:2,4:-2},{2:2}],
    'E': [{},{1:2,5:-2},{2:2}],
    'F': [{},{1:2,3:-2,5:-2},{2:2}]
}
Study_T = {1,2}
Study_V = set(range(6))
Study_subsets = [s for k in range(7) for s in combinations(range(6),k)]
Study_benchmark_n = [50,100,200,500,1000,2000,5000]
Study_main_n = [200,500]
Study_benchmark = {(m,g,n) for m in ['M0'] for g in 'AB' for n in Study_benchmark_n}
Study_main = {(m,g,n) for m in Study_models for g in Study_names for n in Study_main_n}
Study_grid = sorted(Study_benchmark | Study_main, key=lambda v:(v[2],v[0],v[1]))
assert len(Study_grid)==46 and len(Study_benchmark & Study_main)==4
assert Study_phase in ('pilot','formal') and Study_scope in ('all','benchmark','main')
Study_R = Study_R_pilot if Study_phase=='pilot' else Study_R_formal
assert Study_R>0 and Study_threads>0 and Study_checkpoint_every>0
Study_out = Study_output_root/Study_phase
Study_out.mkdir(parents=True,exist_ok=True)
Study_grid_run = set(Study_grid) if Study_scope=='all' else (Study_benchmark if Study_scope=='benchmark' else Study_main)
print(f'{Study_phase}: {len(Study_grid_run)} configurations, {Study_R} repetitions, {len(Study_grid_run)*Study_R:,} planned ICP calls')
display(pd.DataFrame([{'Strategy':g,'Name':Study_names[g],'E1':str(spec[1]),'Targets':sum(map(len,spec))} for g,spec in Study_interventions.items()]))
Study_archive_path = None # Set to existing formal-results ZIP path to replay, rather than recompute.
if Study_archive_path is not None:
    Study_out=Study_output_root/(Study_phase+'_archive_replay'); Study_out.mkdir(parents=True,exist_ok=True)



# Original notebook cell 8
def study_matrix(model):
    gamma,theta=Study_models[model]
    b=np.zeros((8,8))
    b[1,0]=1; b[1,6]=gamma; b[7,1]=1; b[7,2]=1; b[7,6]=theta; b[3,7]=1; b[5,1]=1
    return b

def study_environment(model, targets):
    b=study_matrix(model); a=np.zeros(8); d=np.ones(8)
    for j,value in targets.items():
        assert j in Study_V
        b[j,:]=0; a[j]=value; d[j]=0
    L=np.linalg.solve(np.eye(8)-b,np.eye(8))
    return L,a,d

def study_seed_parts(n,r,phase=None):
    phase=Study_phase if phase is None else phase
    return [Study_seed,{'pilot':0,'formal':1,'smoke':2}[phase],int(n),int(r)]

def study_errors(n,r,phase=None):
    return np.random.default_rng(np.random.SeedSequence(study_seed_parts(n,r,phase))).standard_normal((3,n,8))

def study_generate(model,g,errors):
    n=errors.shape[1]; assert errors.shape==(3,n,8)
    z=np.empty_like(errors)
    for e,targets in enumerate(Study_interventions[g]):
        L,a,d=study_environment(model,targets)
        z[e]=(a+errors[e]*d)@L.T
    flat=z.reshape(-1,8)
    # Only observed predictors and response are passed to ICP.
    data=InterventionData(X=flat[:,:6].copy(),Y=flat[:,7].copy(),
        environments=np.repeat([1,2,3],n),Causals=(1,2))
    return data

def study_validate(data,n,g):
    assert data.X.shape==(3*n,6) and data.Y.shape==(3*n,) and tuple(data.E)==(1,2,3)
    assert set(data.Causals)==Study_T
    assert np.isfinite(data.X).all() and np.isfinite(data.Y).all()
    for e,targets in enumerate(Study_interventions[g],start=1):
        mask=data.environments==e; assert mask.sum()==n
        for j,v in targets.items(): assert np.allclose(data.X[mask,j],v,atol=1e-12,rtol=0)
        Xc,yc=data.get_complement(e,add_intercept=True)
        assert len(yc)>Xc.shape[1] and np.linalg.matrix_rank(Xc)==Xc.shape[1],(g,e,'rank')


# Original notebook cell 10
def study_oracle(model,g,tol=1e-8):
    moments=[]
    for targets in Study_interventions[g]:
        L,a,d=study_environment(model,targets)
        moments.append((L@a,(L*d)@(L*d).T))
    inv=[]; ranks=[]
    for ss in Study_subsets:
        s=list(ss); grams=[]; rhs=[]
        for mu,cov in moments:
            w=np.r_[1.,mu[s]]; G=np.outer(w,w); G[1:,1:]+=cov[np.ix_(s,s)]
            z=w*mu[7]; z[1:]+=cov[s,7]; grams.append(G); rhs.append(z)
        G=np.mean(grams,axis=0); rank=np.linalg.matrix_rank(G); ranks.append(rank)
        assert rank==len(s)+1, (model,g,s,'population rank')
        coef=np.linalg.solve(G,np.mean(rhs,axis=0)); w=np.zeros(8); w[7]=1; w[s]=-coef[1:]
        mean=[w@mu-coef[0] for mu,cov in moments]
        covs=[(cov@w)[s] for mu,cov in moments]; var=[w@cov@w for mu,cov in moments]
        if np.allclose(mean,0,atol=tol,rtol=0) and all(np.allclose(c,0,atol=tol,rtol=0) for c in covs) and np.allclose(var,var[0],atol=tol,rtol=0):
            inv.append(set(ss))
    intersection=set.intersection(*inv) if inv else None
    return {'model':model,'strategy':g,'InvariantSets':len(inv),'NoInvariant':int(not inv),
            'TrueSetInvariant':int(Study_T in inv),'OracleSelected':json.dumps(sorted(intersection)) if inv else None,
            'OracleTPR':len(intersection&Study_T)/2 if inv else np.nan,
            'InvariantFamily':json.dumps([sorted(s) for s in inv]),'AllPooledRanksFull':1}
Study_oracle_df=pd.DataFrame([study_oracle(m,g) for m in Study_models for g in Study_names])
assert Study_oracle_df.query("model in ['M0','M1']").TrueSetInvariant.eq(1).all()
assert Study_oracle_df.query("model=='M0' and strategy=='A'").OracleSelected.iloc[0]=='[2]'
display(Study_oracle_df.drop(columns='InvariantFamily'))


# Original notebook cell 12
def study_scores(selected):
    s=set(selected); assert s<=Study_V
    tp,fp=len(s&Study_T),len(s-Study_T)
    return {'Power_X2':int(1 in s),'Power_X3':int(2 in s),'TPR':tp/2,
            'Coverage':int(fp==0),'FWER':int(fp>0),'ExactRecovery':int(s==Study_T),
            'FPR':fp/4,'Jaccard':tp/(2+fp),'Empty':int(not s)}

def study_result(result):
    pv={tuple(sorted(s)):float(p) for s,p in result.pvalues.items()}
    assert set(pv)==set(Study_subsets) and all(np.isfinite(p) and 0<=p<=1 for p in pv.values())
    accepted=[set(s) for s in result.accepted_sets]; selected=set(result.selected)
    assert {tuple(sorted(s)) for s in accepted}=={s for s,p in pv.items() if p>=Study_alpha}
    assert selected==(set.intersection(*accepted) if accepted else set())
    block=[s for s in accepted if 1 not in s]
    return {**study_scores(selected),'NoAccept':int(not accepted),'RejectTrue':int(pv[(1,2)]<Study_alpha),
            'TruePvalue':pv[(1,2)],'AcceptedCount':len(accepted),'BlockingX2':len(block),
            'BlockingX6Fraction':sum(5 in s for s in block)/len(block) if block else None,
            'BlockingX4Fraction':sum(3 in s for s in block)/len(block) if block else None,
            'SubsetTests':len(pv),'EnvironmentTests':3*len(pv),
            'selected':json.dumps(sorted(selected)), 'accepted':json.dumps([sorted(s) for s in accepted]),
            'pvalues':json.dumps({','.join(map(str,s)):p for s,p in pv.items()})}
Study_binary=['Power_X2','Power_X3','Coverage','FWER','ExactRecovery','Empty','NoAccept','RejectTrue']
Study_bounded=['TPR','FPR','Jaccard','BlockingX6Fraction','BlockingX4Fraction']
Study_counts=['AcceptedCount','BlockingX2','SubsetTests','EnvironmentTests','TruePvalue']
Study_metrics=Study_binary+Study_bounded+Study_counts

def study_interval(values,binary=False,bounds=None,small_pair=False):
    x=np.asarray(values,dtype=float); x=x[np.isfinite(x)]; r=len(x)
    if not r: return (np.nan,)*4
    m=float(x.mean()); se=float(x.std(ddof=1)/np.sqrt(r)) if r>1 else np.nan
    if binary:
        z=norm.ppf(.975); den=1+z*z/r; center=(m+z*z/(2*r))/den
        half=z*np.sqrt(m*(1-m)/r+z*z/(4*r*r))/den; lo,hi=center-half,center+half
    elif bounds is not None and (r<2 or se==0 or (small_pair and r<30)):
        half=(bounds[1]-bounds[0])*np.sqrt(np.log(40)/(2*r)); lo,hi=m-half,m+half
    elif r>1:
        half=t.ppf(.975,r-1)*se; lo,hi=m-half,m+half
    else: lo=hi=np.nan
    if bounds is not None: lo=max(bounds[0],lo); hi=min(bounds[1],hi)
    return m,se,lo,hi

Study_check=[{1,2},{1},{2},set(),{0,1,2}]
Study_check_df=pd.DataFrame([study_scores(s) for s in Study_check])
assert np.allclose(Study_check_df[['Coverage','ExactRecovery','Jaccard']].mean(),Summary2(Study_check,Study_T))
assert np.isclose(Study_check_df.TPR.mean(),.6) and np.isclose(Study_check_df.FPR.mean(),.05)
assert np.allclose(Study_check_df.Coverage+Study_check_df.FWER,1)
assert np.allclose(Study_check_df.TPR,(Study_check_df.Power_X2+Study_check_df.Power_X3)/2)
print('Metric cross-checks passed.')


# Original notebook cell 14
def study_fit(data):
    return ICP(data=data,method='I',alpha=Study_alpha,max_size=None,compute_ci=False)

def study_old_m0(errors,g):
    # Original six-variable equations, independent implementation for row-wise checks.
    blocks=[]
    for e,targets in enumerate(Study_interventions[g]):
        z=np.zeros((errors.shape[1],7)); u=errors[e]
        z[:,0]=targets.get(0,u[:,0]); z[:,2]=targets.get(2,u[:,2]); z[:,4]=targets.get(4,u[:,4]);
        z[:,1]=targets.get(1,z[:,0]+u[:,1]); z[:,6]=z[:,1]+z[:,2]+u[:,7]
        z[:,3]=targets.get(3,z[:,6]+u[:,3]); z[:,5]=targets.get(5,z[:,1]+u[:,5]); blocks.append(z)
    return np.vstack(blocks)

Study_smoke=[]
with threadpool_limits(limits=Study_threads):
    for m,g,n in tqdm(Study_grid,desc='Smoke checks'):
        err=study_errors(n,0,'smoke'); data=study_generate(m,g,err); study_validate(data,n,g)
        if m=='M0':
            expected=study_old_m0(err,g)
            assert np.allclose(data.X,expected[:,:6]) and np.allclose(data.Y,expected[:,6])
        fitted=study_fit(data); ref=reference_icp(data,Study_alpha)
        max_p_error=max(abs(fitted.pvalues[S]-ref.pvalues[S]) for S in Study_subsets)
        assert max_p_error<1e-8 and fitted.selected==ref.selected and set(fitted.accepted_sets)==set(ref.accepted_sets), (m,g,n,max_p_error)
        result=study_result(fitted)
        Study_smoke.append({'model':m,'strategy':g,'n':n,'max_pvalue_difference':max_p_error,**{k:result[k] for k in ['selected','AcceptedCount','BlockingX2','RejectTrue','NoAccept']}})
Study_smoke_df=pd.DataFrame(Study_smoke)
display(Study_smoke_df)

# Distribution audit with independent topological generator in local mode.
Study_audit=[]
_audit_n=6000
_old_state=np.random.get_state()
try:
    np.random.seed(8147)
    for m in Study_models:
        for g in Study_names:
            spec=[(list(d),list(d.values())) for d in Study_interventions[g][1:]]
            legacy=Linear_Gaussian_DO(size=[_audit_n]*3,p=8,Coeff=study_matrix(m),mean=[0]*8,
                Variance=[1]*8,target=7,intervention=spec,hidden=[6])
            fresh=study_generate(m,g,study_errors(_audit_n,1,'smoke'))
            study_validate(legacy,_audit_n,g); study_validate(fresh,_audit_n,g)
            for e,targets in enumerate(Study_interventions[g],start=1):
                L,a,d=study_environment(m,targets); ix=[0,1,2,3,4,5,7]
                mu=(L@a)[ix]; cv=((L*d)@(L*d).T)[np.ix_(ix,ix)]
                for label,obj in [(('original' if Study_backend=='repository' else 'independent_topological'),legacy),('shared_errors',fresh)]:
                    mask=obj.environments==e; zz=np.column_stack([obj.X[mask],obj.Y[mask]])
                    mean_error=float(np.max(np.abs(zz.mean(0)-mu)))
                    cov_error=float(np.max(np.abs(np.cov(zz,rowvar=False)-cv)))
                    # Scale errors by normal-theory Monte Carlo standard errors.
                    mse=np.sqrt(np.diag(cv)/_audit_n); cse=np.sqrt((np.outer(np.diag(cv),np.diag(cv))+cv**2)/(_audit_n-1))
                    mdiff=np.abs(zz.mean(0)-mu); cdiff=np.abs(np.cov(zz,rowvar=False)-cv)
                    mz=float(np.max(mdiff/np.maximum(mse,1e-10))); cz=float(np.max(cdiff/np.maximum(cse,1e-10)))
                    Study_audit.append({'model':m,'strategy':g,'environment':e,'generator':label,'max_mean_error':mean_error,'max_cov_error':cov_error,'max_mean_z':mz,'max_cov_z':cz})
finally:
    np.random.set_state(_old_state)
Study_audit_df=pd.DataFrame(Study_audit)
display(Study_audit_df.groupby('generator')[['max_mean_error','max_cov_error','max_mean_z','max_cov_z']].max())
assert Study_audit_df[['max_mean_z','max_cov_z']].to_numpy().max()<8, 'Distribution check: inspect generator/indexing before formal runs.'
print('All smoke checks passed.')


# Original notebook cell 16
# Fingerprint the statistical configuration and executable research functions.
Study_protocol_functions=[fast_icp,reference_icp,local_sem,study_matrix,study_environment,study_seed_parts,study_errors,study_generate,study_validate,study_scores,study_result,study_fit,study_oracle,study_interval]
Study_code_hash=hashlib.sha256('\n'.join(inspect.getsource(f) for f in Study_protocol_functions).encode()).hexdigest()
Study_config={'protocol':'ICP-6x3-v1-executed','backend':Study_backend,'phase':Study_phase,'R':Study_R,'seed':Study_seed,
    'alpha':Study_alpha,'models':Study_models,'interventions':Study_interventions,'grid':Study_grid,
    'truth':sorted(Study_T),'threads':Study_threads,'commit':Study_commit,'source_hashes':Study_sources,
    'code_hash':Study_code_hash,'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__},
    'hardware':{'machine':platform.machine(),'processor':platform.processor(),'platform':platform.platform(),
                'cpu':next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')), 'unknown') if Path('/proc/cpuinfo').exists() else 'unknown'},
    'timing_scope':'Selected backend ICP only; local timings are not repository timings'}
def study_save_csv(df,path):
    tmp=path.with_suffix('.tmp'); df.to_csv(tmp,index=False); tmp.replace(path)

def study_load(con):
    return pd.DataFrame([json.loads(x[0]) for x in con.execute('SELECT payload FROM runs ORDER BY n,model,strategy,r')])

# Optional archive replay, preserving the original ZIP and its measurements.
import zipfile, tempfile
if Study_archive_path is not None:
    Study_archive_path=Path(Study_archive_path).expanduser().resolve()
    with zipfile.ZipFile(Study_archive_path) as archive:
        old_config=json.loads(archive.read('configuration.json'))
        for field in ['protocol','backend','phase','R','seed','alpha','models','interventions','grid','truth','threads','commit','source_hashes','code_hash','versions']:
            expected=json.loads(json.dumps(Study_config[field]))
            if old_config[field]!=expected:
                raise ValueError(f'Archive mismatch: {field}. Use a compatible environment or rerun fresh.')
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/'replicates.sqlite'
            with archive.open('replicates.sqlite') as src, db.open('wb') as dst: shutil.copyfileobj(src,dst)
            with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as con:
                Study_raw=study_load(con)
        assert len(Study_raw)==len(Study_grid)*Study_R
        assert not Study_raw.duplicated(['model','strategy','n','r']).any()
        expected_keys={(m,g,n,r) for m,g,n in Study_grid for r in range(Study_R)}
        assert set(Study_raw[['model','strategy','n','r']].itertuples(index=False,name=None))==expected_keys
        (Study_out/'configuration.json').write_text(json.dumps(old_config,indent=2,sort_keys=True))
        (Study_out/'archive_provenance.json').write_text(json.dumps({'archive':str(Study_archive_path),'archive_sha256':hashlib.sha256(Study_archive_path.read_bytes()).hexdigest(),'timing':'historical original run; not remeasured'},indent=2))
        study_save_csv(Study_raw,Study_out/'replicates.csv')
        for name in ['population_oracle.csv','smoke_checks.csv','generator_audit.csv']:
            (Study_out/name).write_bytes(archive.read(name))
    print(f'Reused {len(Study_raw):,} archived attempts; original archive unchanged.')
    display(Study_raw.groupby('status').size().rename('attempts'))

else:
    Study_config_text=json.dumps(Study_config,sort_keys=True,indent=2)
    Study_config_path=Study_out/'configuration.json'; Study_db=Study_out/'replicates.sqlite'
    if Study_config_path.exists():
        if json.loads(Study_config_path.read_text())!=json.loads(Study_config_text):
            raise RuntimeError(f'Configuration mismatch: archive {Study_out} or select a new Study_output_root.')
    else:
        if Study_db.exists(): raise RuntimeError('Checkpoint database without configuration.')
        Study_config_path.write_text(Study_config_text)

    Study_oracle_df.to_csv(Study_out/'population_oracle.csv',index=False)
    Study_smoke_df.to_csv(Study_out/'smoke_checks.csv',index=False)
    Study_audit_df.to_csv(Study_out/'generator_audit.csv',index=False)
    Study_attempt_start=time.perf_counter()
    with sqlite3.connect(Study_db) as con:
        con.execute('CREATE TABLE IF NOT EXISTS runs (model TEXT,strategy TEXT,n INTEGER,r INTEGER,payload TEXT,PRIMARY KEY(model,strategy,n,r))')
        done=set(con.execute('SELECT model,strategy,n,r FROM runs'))
        assert all((m,g,n) in set(Study_grid) and 0<=r<Study_R for m,g,n,r in done), 'Invalid checkpoint keys'
        pending=sum((m,g,n,r) not in done for m,g,n in Study_grid_run for r in range(Study_R))
        progress=tqdm(total=pending if Study_run else 0,desc=f'{Study_phase} new attempts')
        added=0
        try:
            if Study_run:
                with threadpool_limits(limits=Study_threads):
                    for n in sorted({v[2] for v in Study_grid_run}):
                        options=sorted((m,g) for m,g,nn in Study_grid_run if nn==n)
                        for r in range(Study_R):
                            rng=np.random.default_rng(np.random.SeedSequence(study_seed_parts(n,r)+[999]))
                            order=rng.permutation(len(options)); errors=study_errors(n,r)
                            for pos in order:
                                m,g=options[pos]; key=(m,g,n,r)
                                if key in done: continue
                                row={'model':m,'strategy':g,'n':n,'r':r,'phase':Study_phase,'seed':json.dumps(study_seed_parts(n,r)),
                                     'observations':3*n,'environments':3,'targets':sum(map(len,Study_interventions[g])),'status':'failed',
                                     'generation_sec':None,'validation_sec':None,'icp_sec':None,'attempt_sec':None,'error':None,'warnings':None}
                                start=time.perf_counter(); tick=start; step='generation'
                                try:
                                    with warnings.catch_warnings(record=True) as caught:
                                        warnings.simplefilter('always')
                                        data=study_generate(m,g,errors); row['generation_sec']=time.perf_counter()-tick
                                        step='validation'; tick=time.perf_counter(); study_validate(data,n,g); row['validation_sec']=time.perf_counter()-tick
                                        step='icp'; tick=time.perf_counter(); result=study_fit(data); row['icp_sec']=time.perf_counter()-tick
                                        step='result'; row.update(study_result(result)); row['status']='ok'
                                    row['warnings']=' | '.join(str(w.message) for w in caught)
                                except Exception as exc:
                                    row['error']=f'{step}: {type(exc).__name__}: {exc}'; row['traceback']=traceback.format_exc()
                                    if step in ('generation','validation','icp'): row[step+'_sec']=time.perf_counter()-tick
                                row['attempt_sec']=time.perf_counter()-start
                                con.execute('INSERT INTO runs VALUES (?,?,?,?,?)',(*key,json.dumps(row,allow_nan=False)))
                                done.add(key); added+=1; progress.update(1)
                                if added%Study_checkpoint_every==0: con.commit()
                        con.commit()
        finally:
            progress.close(); con.commit(); Study_raw=study_load(con)
            study_save_csv(Study_raw,Study_out/'replicates.csv')
    print(f'Saved {len(Study_raw):,} / {len(Study_grid)*Study_R:,} total attempts; session elapsed {time.perf_counter()-Study_attempt_start:.2f}s')
    if len(Study_raw): display(Study_raw.groupby('status').size().rename('attempts'))


# Original notebook cell 18
def study_summarize(raw):
    rows=[]
    for m,g,n in Study_grid:
        b=raw[(raw.model==m)&(raw.strategy==g)&(raw.n==n)] if len(raw) else pd.DataFrame()
        ok=b[b.status=='ok'] if len(b) else b
        r,rs=len(b),len(ok)
        row={'model':m,'strategy':g,'n':n,'phase':Study_phase,'R_planned':Study_R,'R_attempted':r,'R_success':rs,'R_failed':r-rs,
             'Complete':r==Study_R,'FailureRate':(r-rs)/r if r else np.nan,'Missing':Study_R-r,
             'Observations':3*n,'Environments':3,'Targets':sum(map(len,Study_interventions[g]))}
        for metric in Study_metrics:
            vals=ok[metric] if metric in ok else []
            bounds=(0,1) if metric in Study_binary+Study_bounded+['TruePvalue'] else (0,64) if metric in ['AcceptedCount','BlockingX2','SubsetTests'] else (0,192)
            a,se,lo,hi=study_interval(vals,metric in Study_binary,bounds)
            row.update({metric:a,metric+'_MCSE':se,metric+'_Low':lo,metric+'_High':hi})
        for metric in ['icp_sec','generation_sec','validation_sec','attempt_sec']:
            x=pd.to_numeric(ok[metric],errors='coerce').dropna() if metric in ok else pd.Series(dtype=float)
            a,se,lo,hi=study_interval(x)
            row.update({metric:a,metric+'_MCSE':se,metric+'_Total':x.sum() if len(x) else np.nan,
                        metric+'_Median':x.median(),metric+'_Q1':x.quantile(.25),metric+'_Q3':x.quantile(.75)})
        row['AllAttemptSeconds']=b.attempt_sec.sum() if r else np.nan
        row['AllICPSeconds']=b.icp_sec.sum(min_count=1) if r else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

Study_summary=study_summarize(Study_raw)
assert np.allclose(Study_summary.TPR,(Study_summary.Power_X2+Study_summary.Power_X3)/2,equal_nan=True)
assert np.allclose(Study_summary.Coverage+Study_summary.FWER,1, equal_nan=False) if Study_summary.Coverage.notna().all() else np.allclose((Study_summary.Coverage+Study_summary.FWER).dropna(),1)
study_save_csv(Study_summary,Study_out/'summary.csv')
display(Study_summary[['model','strategy','n','R_attempted','R_success','Complete','Power_X2','Power_X3','TPR','Coverage','ExactRecovery','RejectTrue','NoAccept','icp_sec','FailureRate']].round(4))

# Explicitly align by replicate ID, not row order.
def study_series(raw,m,g,n,metric):
    if not len(raw) or metric not in raw: return pd.Series(dtype=float)
    x=raw[(raw.model==m)&(raw.strategy==g)&(raw.n==n)&(raw.status=='ok')]
    return x.set_index('r')[metric].astype(float).rename(f'{m}_{g}')

def study_contrast(raw,n,terms,metric,label,model,primary=False):
    series=[study_series(raw,m,g,n,metric).rename(str(i)) for i,(m,g,c) in enumerate(terms)]
    paired=pd.concat(series,axis=1,join='inner').dropna()
    v=paired.to_numpy()@np.array([c for m,g,c in terms])
    radius=sum(abs(c) for m,g,c in terms)/2
    mean,se,lo,hi=study_interval(v,bounds=(-radius,radius),small_pair=True)
    complete=all(bool(Study_summary.query('model==@m and strategy==@g and n==@n').Complete.iloc[0]) for m,g,c in terms)
    return {'phase':Study_phase,'model':model,'n':n,'contrast':label,'metric':metric,'Primary':primary,'Complete':complete,
            'R_paired':len(v),'R_planned':Study_R,'difference':mean,'MCSE':se,'Low':lo,'High':hi}
Study_contrast_rows=[]
for n in Study_main_n:
    for m in Study_models:
        for before,after in [('A','B'),('B','C'),('B','D'),('D','E'),('E','F')]:
            for metric in ['Power_X2','Power_X3','TPR','Coverage','ExactRecovery']:
                Study_contrast_rows.append(study_contrast(Study_raw,n,[(m,after,1),(m,before,-1)],metric,after+'-'+before,m,
                    m=='M0' and n==500 and before=='D' and after=='E' and metric=='Power_X2'))
    for a,b,label in [('M0','M1','Noise interaction'),('M1','M2','Confounding interaction')]:
        for metric in ['Power_X2','TPR','Coverage']:
            Study_contrast_rows.append(study_contrast(Study_raw,n,[(b,'E',1),(b,'D',-1),(a,'E',-1),(a,'D',1)],metric,label,b+'-'+a))
for n in Study_benchmark_n:
    if n not in Study_main_n:
        for metric in ['Power_X2','Power_X3','TPR','Coverage','ExactRecovery']:
            Study_contrast_rows.append(study_contrast(Study_raw,n,[('M0','B',1),('M0','A',-1)],metric,'B-A','M0'))
Study_contrasts=pd.DataFrame(Study_contrast_rows)
study_save_csv(Study_contrasts,Study_out/'paired_contrasts.csv')
display(Study_contrasts.query("(contrast=='E-D' or contrast.str.contains('interaction')) and metric=='Power_X2'",engine='python').round(4))
Study_primary=Study_contrasts[Study_contrasts.Primary].iloc[0]
print('Primary planned contrast (formal only):',Study_primary.to_dict())
if Study_phase!='formal' or not Study_primary.Complete: print('Not a completed formal primary comparison.')
elif Study_primary.R_paired<Study_R: print('Paired successes incomplete; consider failure-related selection bias.')
elif Study_primary.Low>0: print('Primary pointwise interval supports H3.')
else: print('Primary pointwise interval does not establish H3.')
# Smallest tested sample size attaining the prespecified descriptive power target.
Study_efficiency=[]
for m in Study_models:
    for g in Study_names:
        z=Study_summary[(Study_summary.model==m)&(Study_summary.strategy==g)&Study_summary.Complete&(Study_summary.R_success==Study_R)&(Study_summary.Power_X2>=.8)].sort_values('n')
        Study_efficiency.append({'model':m,'strategy':g,'threshold':.8,'smallest_tested_n':int(z.n.iloc[0]) if len(z) else None,
                                 'observations':int(z.Observations.iloc[0]) if len(z) else None,'mean_icp_sec':float(z.icp_sec.iloc[0]) if len(z) else None})
Study_efficiency_df=pd.DataFrame(Study_efficiency); study_save_csv(Study_efficiency_df,Study_out/'sample_efficiency.csv')


# Original notebook cell 23
# Supplemental protocol: use completed M0 training replicates, without changing the main archive.
Study_supp_run = True
Study_test_n = 1000
Study_supp_out = Study_out.parent / (Study_out.name + '_supplement_v2')
Study_supp_out.mkdir(parents=True, exist_ok=True)
Study_supp_fig = Study_supp_out / 'figures'
Study_supp_fig.mkdir(exist_ok=True)
Study_supp_train = Study_raw[(Study_raw.model=='M0') & Study_raw.n.isin(Study_main_n)].copy()
assert not Study_supp_train.duplicated(['strategy','n','r']).any()
assert len(Study_supp_train)==12*Study_R, 'Complete all M0 A–F, n=200/500 training attempts first (scope=main or all).'
assert set(Study_supp_train.strategy)==set('ABCDEF')
Study_supp_train = Study_supp_train.set_index(['n','r','strategy']).sort_index()
Study_sel_metrics = ['Power_X2','Power_X3','TPR','Coverage','FWER','FPR','ExactRecovery','Jaccard','Empty','Select_X4','Select_X6']
Study_sel_binary = set(Study_sel_metrics)-{'TPR','FPR','Jaccard'}
Study_pred_metrics = ['RMSE_T0','RMSE_T1','RMSE_T2','MeanNewRMSE','WorstNewRMSE','ShiftGap']

def supp_scores(s):
    s=set(s); return {**study_scores(s),'Select_X4':int(3 in s),'Select_X6':int(5 in s)}

def supp_data(specs, errors):
    # Each environment receives its own independent error block; never expose X7.
    blocks=[]
    for targets,u in zip(specs,errors,strict=True):
        L,a,d=study_environment('M0',targets)
        blocks.append((a+u*d)@L.T)
    flat=np.vstack(blocks)
    return InterventionData(X=flat[:,:6].copy(),Y=flat[:,7].copy(),
        environments=np.repeat(np.arange(1,len(blocks)+1),[len(b) for b in blocks]),Causals=(1,2))

def supp_full_design(data, selected):
    return np.column_stack([np.ones(len(data.Y)), data.X[:,sorted(selected)]])

def supp_pooled(data):
    W=supp_full_design(data,Study_V); y=data.Y
    b,_,rank,_=np.linalg.lstsq(W,y,rcond=None)
    if rank!=7: raise ValueError('Pooled design rank < 7')
    A=np.linalg.solve(W.T@W,np.eye(7)); u=y-W@b
    h=np.einsum('ij,jk,ik->i',W,A,W)
    if np.any(1-h<=1e-12): raise ValueError('HC3 leverage denominator too small')
    meat=(W*(u/(1-h))[:,None]).T@(W*(u/(1-h))[:,None])
    V=A@meat@A; se=np.sqrt(np.diag(V)[1:])
    if not np.isfinite(se).all() or (se<=0).any(): raise ValueError('Invalid HC3 SE')
    pvals=2*norm.sf(np.abs(b[1:]/se)); selected=set(np.flatnonzero(pvals<Study_alpha/6).tolist())
    return selected,b,pvals,se

def supp_predict(train,selected,tests):
    W=supp_full_design(train,selected)
    b,_,rank,_=np.linalg.lstsq(W,train.Y,rcond=None)
    if rank!=W.shape[1]: raise ValueError('Prediction refit rank deficient')
    rmse=[float(np.sqrt(np.mean((test.Y-supp_full_design(test,selected)@b)**2))) for test in tests]
    return dict(zip(Study_pred_metrics,rmse+[(rmse[1]+rmse[2])/2,max(rmse[1:]),(rmse[1]+rmse[2])/2-rmse[0]])),b

def supp_test_data(n,r):
    # Phase 3 disjoint from training and smoke. Pilot/formal are kept in separate directories.
    return [supp_data([targets],[np.random.default_rng(np.random.SeedSequence([Study_seed,3,n,r,t])).standard_normal((Study_test_n,8))])
        for t,targets in enumerate([{}, {1:-2,2:-2}, {3:2,5:2}])]

def supp_four(n,r,g):
    assert n==500 and g in 'DE'
    err=study_errors(n,r); extra=np.random.default_rng(np.random.SeedSequence(study_seed_parts(n,r)+[4])).standard_normal((375,8))
    specs=Study_interventions[g]+[{1:-2, (4 if g=='D' else 5):2}]
    data=supp_data(specs,[*err[:,:375,:],extra])
    assert len(data.Y)==1500 and tuple(data.E)==(1,2,3,4)
    assert np.isfinite(data.X).all() and np.isfinite(data.Y).all()
    assert np.linalg.matrix_rank(supp_full_design(data,Study_V))==7
    for e,targets in enumerate(specs,1):
        mask=data.environments==e; assert mask.sum()==375
        for j,v in targets.items(): assert np.allclose(data.X[mask,j],v,atol=1e-12,rtol=0)
        Xc,yc=data.get_complement(e,add_intercept=True)
        assert len(yc)==1125 and np.linalg.matrix_rank(Xc)==7
    return data

def supp_check_saved(old,data):
    assert json.loads(old.seed)==study_seed_parts(int(old.name[0]),int(old.name[1]))
    fit=study_fit(data); result=study_result(fit)
    saved=json.loads(old.pvalues); new=json.loads(result['pvalues'])
    assert saved.keys()==new.keys()
    err=max(abs(saved[k]-new[k]) for k in saved)
    assert err<1e-8 and json.loads(old.selected)==json.loads(result['selected'])
    assert {tuple(s) for s in json.loads(old.accepted)}=={tuple(s) for s in json.loads(result['accepted'])}
    return err

# Check three fixed replicate IDs per training cell, or all when R<3.
Study_replay_checks=[]
with threadpool_limits(limits=Study_threads):
    for n in Study_main_n:
        for g in Study_names:
            for r in sorted(set([0,Study_R//2,Study_R-1])):
                old=Study_supp_train.loc[(n,r,g)]
                if old.status!='ok': continue
                data=study_generate('M0',g,study_errors(n,r)); study_validate(data,n,g)
                Study_replay_checks.append({'n':n,'strategy':g,'r':r,'max_pvalue_error':supp_check_saved(old,data)})
    for g in 'DE':
        data=supp_four(500,0,g); fitted=study_fit(data); ref=reference_icp(data,Study_alpha)
        err=max(abs(fitted.pvalues[s]-ref.pvalues[s]) for s in Study_subsets)
        assert err<1e-8 and set(fitted.selected)==set(ref.selected) and set(fitted.accepted_sets)==set(ref.accepted_sets)
        Study_replay_checks.append({'n':375,'strategy':g+'-K4','r':0,'max_pvalue_error':err})
Study_replay_df=pd.DataFrame(Study_replay_checks)
study_save_csv(Study_replay_df,Study_supp_out/'replay_checks.csv')
display(Study_replay_df.groupby(['n','strategy']).max(numeric_only=True).reset_index())
print('Replay/4-environment validation:',len(Study_replay_df),'checks; maximum p-value error:',Study_replay_df.max_pvalue_error.max())



# Four-environment loop from original cell 25, without unrelated prediction study.
rows=[]
with threadpool_limits(limits=Study_threads):
    for r in tqdm(range(Study_R),desc='Four-environment D/E'):
        for g in 'DE':
            row={'model':'M0','strategy':g,'r':r,'n':375,'K':4,'observations':1500,'seed':study_seed_parts(500,r),'extra_seed':study_seed_parts(500,r)+[4],'status':'failed'}
            data=supp_four(500,r,g); start=time.perf_counter(); fit=study_fit(data); row['icp_sec']=time.perf_counter()-start
            row.update(study_result(fit)); row['EnvironmentTests']=4*row['SubsetTests']; row['status']='ok'; rows.append(row)
Study_four=pd.DataFrame(rows)
assert len(Study_four)==600 and Study_four.status.eq('ok').all()
study_save_csv(Study_four,Study_supp_out/'four_environment_replicates.csv')
# Environment-only summary and contrast code from original cell 27.

def supp_summary(raw,keys,metrics,binary=(),bounded=()):
    result=[]
    for key,b in raw.groupby(keys,sort=True):
        if not isinstance(key,tuple): key=(key,)
        ok=b[b.status=='ok']; row={**dict(zip(keys,key)),'R_attempted':len(b),'R_success':len(ok),'FailureRate':1-len(ok)/len(b)}
        for metric in metrics:
            vals=ok[metric] if metric in ok else []
            a,se,lo,hi=study_interval(vals,binary=metric in binary,bounds=(0,1) if metric in bounded else None)
            row.update({metric:a,metric+'_MCSE':se,metric+'_Low':lo,metric+'_High':hi})
        result.append(row)
    return pd.DataFrame(result)

def supp_diff(a,b,metric,label,metadata,bounds=None):
    a=a[a.status=='ok'].set_index('r')[metric].rename('a'); b=b[b.status=='ok'].set_index('r')[metric].rename('b')
    v=pd.concat([a,b],axis=1,join='inner').dropna(); d=v.a-v.b
    mean,se,lo,hi=study_interval(d,bounds=bounds,small_pair=True)
    return {**metadata,'contrast':label,'metric':metric,'R_paired':len(d),'difference':mean,'MCSE':se,'Low':lo,'High':hi}


Study_three=Study_raw[(Study_raw.model=='M0')&(Study_raw.n==500)&Study_raw.strategy.isin(['D','E'])].copy(); Study_three['K']=3
Study_env=pd.concat([Study_three,Study_four],ignore_index=True)
Study_env_metrics=['Power_X2','Power_X3','TPR','Coverage','FWER','FPR','ExactRecovery','Jaccard','Empty','RejectTrue','NoAccept']
Study_env_summary=supp_summary(Study_env,['strategy','K','n'],Study_env_metrics+['icp_sec'],Study_binary,Study_env_metrics)
# ICP and pooled timing fields are retained, but historical and newly measured timings are not contrasted.
Study_supp_contrasts=[]

for g in 'DE':
    for metric in Study_env_metrics:
        z=Study_env[Study_env.strategy==g]
        Study_supp_contrasts.append(supp_diff(z[z.K==4],z[z.K==3],metric,'K4 - K3',{'n':500,'strategy':g,'module':'environment'},(-1,1)))
for metric in ['Power_X2','TPR','Coverage']:
    wide=Study_env[Study_env.status=='ok'].pivot(index='r',columns=['strategy','K'],values=metric).dropna()
    d=wide['E',4]-wide['E',3]-wide['D',4]+wide['D',3]
    a,se,lo,hi=study_interval(d,bounds=(-2,2),small_pair=True)
    Study_supp_contrasts.append({'n':500,'strategy':'E-D','module':'environment','contrast':'J_E - J_D','metric':metric,'R_paired':len(d),'difference':a,'MCSE':se,'Low':lo,'High':hi})
Study_supp_contrast_df=pd.DataFrame(Study_supp_contrasts)


study_save_csv(Study_env_summary,Study_supp_out/'environment_summary.csv')
study_save_csv(Study_supp_contrast_df,Study_supp_out/'paired_contrasts.csv')
print('REPLAY COMPLETE')

"""Scoped L-BFGS-B budget adapter and fit telemetry; no scoring changes."""
import time
import numpy as np
from sklearn.linear_model import _logistic
EXPECTED={'maxiter':50000,'maxls':50,'iprint':-1,'gtol':1e-8,'ftol':1.4210854715202004e-14}

def fit(e,X,y,context,emit):
    context=dict(context); started=time.process_time(); wall=time.monotonic()
    emit(dict(event='fit_start',context=context,rows=len(y),columns=X.shape[1]))
    original=_logistic.optimize.minimize; calls=[]
    def bounded(fun,x0,*pos,**kw):
        if pos or kw.get('method')!='L-BFGS-B' or kw.get('jac') is not True or kw.get('options')!=EXPECTED or calls:
            raise ValueError('Unexpected optimizer signature or repeated optimizer call')
        options=dict(kw['options'],maxfun=100000);calls.append(options)
        emit(dict(event='optimizer_options',context=context,options=options))
        result=original(fun,x0,**dict(kw,options=options))
        finite=np.isfinite(result.x).all() and np.isfinite(result.fun) and np.isfinite(result.jac).all()
        emit(dict(event='optimizer_return',context=context,success=bool(result.success),status=int(result.status),message=str(result.message),nit=int(result.nit),nfev=int(result.nfev),njev=int(result.njev),objective=float(result.fun) if np.isfinite(result.fun) else None,gradient_inf=float(np.max(np.abs(result.jac))) if np.isfinite(result.jac).all() else None,finite=bool(finite)))
        if not result.success or not finite:raise RuntimeError('Optimizer unsuccessful or nonfinite; review required')
        return result
    try:
        if context['kind']=='logistic':_logistic.optimize.minimize=bounded
        elif context['kind']!='forest':raise ValueError('Unknown estimator kind')
        e.fit(X,y)
        if context['kind']=='logistic':
            if len(calls)!=1:raise ValueError('Optimizer adapter not exercised')
            lr=e.steps[-1][1]
            if not np.isfinite(lr.coef_).all() or not np.isfinite(lr.intercept_).all():raise ValueError('Nonfinite fitted coefficients')
            extra=dict(coefficient_norm=float(np.linalg.norm(lr.coef_)),intercept_norm=float(np.linalg.norm(lr.intercept_)),n_iter=lr.n_iter_.tolist())
        else:extra={}
        emit(dict(event='fit_complete',context=context,cpu_seconds=time.process_time()-started,wall_seconds=time.monotonic()-wall,**extra))
        return e
    except BaseException as exc:
        emit(dict(event='fit_failed',context=context,error_type=type(exc).__name__,message=str(exc),cpu_seconds=time.process_time()-started,wall_seconds=time.monotonic()-wall))
        raise
    finally:_logistic.optimize.minimize=original

"""Regression checks on an original-route run. Pass its timestamp directory."""
import os
from pathlib import Path
import sys

os.environ['CT_RUN_DIR'] = str(Path(sys.argv[1]).resolve())
from solver import Whole, grid, paths, replay, np, pd, sp, valid, cfg, vertical_weights


def check_adaptation():
    p=cfg['p2']['vertical_step_adaptive']
    assert p==dict(eta_low=.0001,eta_high=.02,smoothing=.5,lambda_v_max=400.,lambda_a_max=1600.)
    assert vertical_weights(cfg,[])==vertical_weights(cfg,[dict(J=1.)])
    assert vertical_weights(cfg,[])['weight_scale']==0
    for eta, previous, expected in [(.03,0,0),(.02,.8,.4),(.0001,0,.5),
                                    (0,.4,.7),(0,1.,1.),(np.sqrt(.02*.0001),0,.25)]:
        weights=vertical_weights(cfg,[dict(J=1.),dict(J=1.-eta,weight_scale=previous)])
        np.testing.assert_allclose([weights['lambda_v'],weights['lambda_a']],
                                   np.array([400,1600])*expected,atol=1e-9)
    print('Adaptive startup, boundaries, log midpoint, plateau and recovery OK')


def check_penalty():
    # A feasible trajectory alone would leave all link derivatives zero.
    sol = Whole(paths.p1(0)/'checked')
    U = np.load(paths.p2(0)/'U.npy')
    z, mu = .1, 10.
    _, g0, d0 = sol.merit(U, z, mu)
    assert d0['G'].min() >= 1-1e-6
    sol.links = (*sol.links[:-1], sol.links[-1]*3.)
    _, g1, d1 = sol.merit(U, z, mu)
    dt = sol.integ.dt
    T = sol.cfg['scenario']['T']
    p = np.maximum(1-d1['G']-.1*z, 0)
    def mean(x):
        return np.trapezoid(x, dx=dt, axis=1).sum()/T
    assert mean(p) > 0
    np.testing.assert_allclose(d1['V'] - d0['V'], mean(p**2), rtol=1e-11)
    np.testing.assert_allclose(g1[-1]-g0[-1], -mean(p**2)/z**2 - .2*mean(p)/z, rtol=1e-10)
    # Perturb one near-tail segment in virtual control space, cancelling all
    # other objective terms analytically. Allow for trapezoid vs RK4 quadrature.
    idx = np.where(p.max((1,2))>0)[0][-1]-4
    dg = (g1[:-1]-g0[:-1]).reshape(sol.M, 4) @ sol.mix
    a = np.abs(dg[idx]).argmax()
    du = np.zeros_like(U)
    du[idx,a] = sol.us[a]
    def link_cost(u):
        G = grid(replay(u).fine, sol.integ.sub, sol.links)[0]
        return mean(np.maximum(1-G-.1*z, 0)**2)/z
    eps = 1e-5
    fd = (link_cost(U+eps*du)-link_cost(U-eps*du))/(2*eps)
    print('Link derivative, continuous / finite difference:', dg[idx,a], fd)
    assert abs(fd) > 1e-6
    np.testing.assert_allclose(dg[idx,a], fd, rtol=.005)
    n = 16*sol.M+1
    # Evaluate the added metric on physical node increments and verify
    # that linear costs, timing auxiliaries and constraints are unchanged.
    H0,g0,M0=sol._timing_metric(np.ones(n),np.zeros(n),sp.eye(n),d0)
    for scale in [0.,.031,.47,1.]:
        lv,la=400*scale,1600*scale
        sol=Whole(paths.p1(0)/'checked',step_weights=dict(lambda_v=lv,lambda_a=la))
        H,g,mat=sol._metric(np.ones(n),np.zeros(n),sp.eye(n),d0)
        assert H.shape == (n+sol.M-1,)*2 and mat.shape == (n,len(g))
        assert (M0-mat).nnz==0 and np.array_equal(g0,g)
        delta=H-H0
        if not lv and not la:
            assert delta.nnz == 0
        for y in np.random.default_rng(2026).normal(size=(3,len(g))):
            v=sol.xs[5]*y[5:12*sol.M:12]
            actual=y@(delta+delta.T-sp.diags(delta.diagonal()))@y
            expected=lv*(v@v)+la*np.sum(np.diff(v)**2)
            np.testing.assert_allclose(actual,expected,rtol=1.e-12)
    # The top-left block now contains first-difference cross terms.
    ht = H[:n,n:].toarray()
    R = H[n:,n:].toarray()
    step = H[:n,:n] + sp.triu(H[:n,:n],1).T
    R = R + np.triu(R,1).T - ht.T @ sp.linalg.splu(step.tocsc()).solve(ht)
    np.linalg.cholesky(R)
    print('Time average, auxiliary derivative, timing and vertical step metrics OK')


def check_rounds():
    history = pd.read_csv(paths.history,float_precision='round_trip')
    assert history['round'].tolist() == list(range(len(history)))
    assert (np.diff(history.J) <= 1e-12).all()
    scale=0.
    records=history.to_dict('records')
    fields=['eta_prev','weight_target','weight_scale','lambda_v','lambda_a']
    for i, row in history.iterrows():
        folder = paths.p2(i)
        eta,target=np.nan,0.
        if i>=2:
            eta=(history.J[i-2]-history.J[i-1])/history.J[i-2]
            target=np.clip(np.log10(.02/max(eta,1.e-12))/np.log10(200),0.,1.)
            scale=(target+scale)/2
        expected=[eta,target,scale,400*scale,1600*scale]
        np.testing.assert_allclose(row[fields].to_numpy(float),expected,atol=1.e-10,rtol=1.e-12)
        # Round-trip CSV state must reproduce the next step without a filter reset.
        resumed=vertical_weights(cfg,records[:i])
        assert resumed['lambda_v']==row.lambda_v and resumed['lambda_a']==row.lambda_a
        grids = pd.read_csv(folder/'grids.csv')
        np.testing.assert_allclose(grids.dt, 1/np.array([20,40,80,160,320]))
        assert grids.err.max() <= .05 and grids.speed.max() <= .1
        assert grids.height.min() >= 60-1e-6
        assert grids[['c_db','s_db']].min().min() >= 10*np.log10(1-1e-6)
        if i:
            sqp=pd.read_csv(folder/'sqp.csv',float_precision='round_trip')
            assert len(sqp)
            np.testing.assert_allclose(sqp[fields].to_numpy(),np.tile(expected,(len(sqp),1)),
                                       atol=1.e-10,rtol=1.e-12)
            final = pd.read_csv(folder/'corrections.csv').tail(5)
            assert len(final) == 5 and final.passed.all()
            np.testing.assert_allclose(final.dt, grids.dt)
            assert final.E.iloc[0] <= history.E[i-1]+1e-7
            assert min(final.comm.min(), final.sense.min()) >= -1e-6
            trial = np.load(folder/'trial.npy')
            pair = Whole(paths.root/history.plan[i-1])
            rr = replay(trial)
            assert valid(rr) and grid(rr.fine,20,pair.links)[0].min() >= 1-1e-6
            np.testing.assert_allclose(rr.Eprop, final.E.iloc[0], atol=1e-6, rtol=0)
        for directory, count in [(paths.p1(i),3),(folder,5),(paths.joint/f'iter_{i:02d}',4)]:
            assert len(list(directory.glob('*.png'))) >= count, directory
    print('Verified rounds 0 through', len(history)-1)


if __name__ == '__main__':
    check_adaptation()
    check_penalty()
    check_rounds()

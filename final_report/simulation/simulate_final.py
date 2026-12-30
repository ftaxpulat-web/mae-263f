"""Quasistatic planar DER grasp comparison for MAE 263F.

Run: python simulate_final.py [--geometry-only | --skip-refinement].
Dependencies: numpy, scipy, matplotlib. Mechanics use SI units.
"""
from pathlib import Path
import argparse
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Patch
import numpy as np
from scipy.optimize import minimize


L = 0.060
R_F = 0.002
A = np.pi * R_F**2
I = np.pi * R_F**4 / 4
KAPPA_0 = 8.0
BASE_X = 0.032
BASE_Y = 0.038
HALF_WIDTH = 0.015
CORNER_R = 0.005
MASS = 0.001
GRAVITY = 9.81
WEIGHT = MASS * GRAVITY
K_D = 2e5
MESH = 32
APPROACH_MM = np.round(np.linspace(0, 15, 151), 3)
E_MPA = (5, 10, 20)
MU = np.asarray((0.0, 0.2, 0.4, 0.6, 0.8))
SHAPES = ('circle', 'rounded square')
OUT = Path(__file__).resolve().parent


def sdf_grad(q, shape):
    """Distance and outward unit normal for either uninflated object."""
    if shape == 'circle':
        r = np.linalg.norm(q, axis=1)
        n = q / np.maximum(r[:, None], 1e-15)
        n[r == 0] = (1., 0.)  # only at the non-differentiable center
        return r - HALF_WIDTH, n
    if shape != 'rounded square':
        raise ValueError(shape)
    a = np.abs(q) - (HALF_WIDTH - CORNER_R)
    p = np.maximum(a, 0.)
    radius = np.linalg.norm(p, axis=1)
    distance = radius + np.minimum(np.max(a, axis=1), 0.) - CORNER_R
    signs = np.where(q < 0, -1., 1.)
    n = np.zeros_like(q)
    off_core = radius > 0
    n[off_core] = p[off_core] / radius[off_core, None]
    id_core = np.flatnonzero(~off_core)
    n[id_core, np.argmax(a[id_core], axis=1)] = 1.
    return distance, n * signs


class Rod:
    """Discrete rod parameterized by edge extensions and relative turns."""
    def __init__(self, E, n=MESH, curvature=KAPPA_0, penalty=K_D):
        self.E = E
        self.n = n
        self.h = L / n
        self.penalty = penalty
        self.unit = E * I / self.h  # rescale total energy before minimization
        self.stretch_scale = np.sqrt(I/A)/self.h
        # Ghost tangent is vertical. Its physical-end half cell has one half turn.
        self.dual_over_h = np.ones(n)
        self.dual_over_h[0] = 0.5
        self.k0 = 2*np.tan(-0.5 * curvature * self.h * self.dual_over_h)
        self.sqrt_dual = np.sqrt(self.dual_over_h)
        # Nodal rest-length weights; the clamped root is far from the object.
        self.contact_weights = np.full(n, self.h)
        self.contact_weights[-1] *= 0.5

    def reconstruct(self, x, u):
        e, b = np.split(x, 2)
        length = self.h * (1 + self.stretch_scale * e)
        k = self.k0 + self.sqrt_dual * b
        theta = np.cumsum(2 * np.arctan(k/2))
        tangent = np.column_stack((np.sin(theta), -np.cos(theta)))
        tangent_derivative = np.column_stack((np.cos(theta), np.sin(theta)))
        base = np.asarray((BASE_X-u, BASE_Y))
        q_free = base + np.cumsum(length[:, None] * tangent, axis=0)
        return base, q_free, length, k, tangent, tangent_derivative

    def evaluate(self, x, u, shape=None, tip_force=0.):
        base, q, length, k, t, t_prime = self.reconstruct(x, u)
        energy = 0.5 * self.unit * np.dot(x, x)
        grad_q = np.zeros_like(q)
        overlap = np.zeros(self.n)
        n_vec = np.zeros_like(q)
        force = np.zeros(self.n)
        if shape is not None:
            d, n_vec = sdf_grad(q, shape)
            overlap = np.maximum(R_F-d, 0.)
            force = self.penalty * self.contact_weights * overlap
            energy += 0.5 * np.dot(force, overlap)
            grad_q -= force[:, None] * n_vec
        if tip_force:
            energy -= tip_force * (q[-1,0]-base[0])
            grad_q[-1,0] -= tip_force
        grad_edge = np.cumsum(grad_q[::-1], axis=0)[::-1]
        grad_e = self.h * self.stretch_scale * np.einsum('ij,ij->i', grad_edge, t)
        grad_theta = length * np.einsum('ij,ij->i', grad_edge, t_prime)
        grad_b = np.cumsum(grad_theta[::-1])[::-1] * self.sqrt_dual / (1+(k/2)**2)
        gradient = x + np.r_[grad_e, grad_b]/self.unit
        return energy/self.unit, gradient, np.vstack((base, q)), overlap, n_vec, force

    def solve(self, u, shape=None, initial=None, tip_force=0.):
        if initial is None:
            initial = np.zeros(2*self.n)
        def objective(x):
            return self.evaluate(x, u, shape, tip_force)[:2]
        bound_e = 0.10 / self.stretch_scale
        sol = minimize(objective, initial, jac=True, method='L-BFGS-B',
                       bounds=[(-bound_e, bound_e)]*self.n + [(None, None)]*self.n,
                       options={'ftol': 1e-15, 'gtol': 1e-10, 'maxiter': 1500,
                                'maxcor': 35, 'maxls': 50})
        energy, grad, q, overlap, normal, load = self.evaluate(sol.x, u, shape, tip_force)
        err = np.linalg.norm(grad, np.inf)
        if not np.isfinite(err) or err > 4e-6:
            raise RuntimeError(f'{shape} u={u:.6f}: grad={err:.3e}, {sol.message}')
        if np.max(np.abs(sol.x[:self.n])) >= 0.99*bound_e:
            raise RuntimeError('Strain bound reached unexpectedly')
        return sol.x, {'coordinates':q, 'overlap':overlap, 'normals':normal,
                       'loads':load, 'err':err, 'iterations':sol.nit,
                       'energy':energy*self.unit}


def release_metrics(eq):
    N, normal = eq['loads'], eq['normals']
    up_normal = -2*np.dot(N, normal[:,1])
    up_friction_per_mu = 2*np.dot(N, np.abs(normal[:,0]))
    return up_normal, up_friction_per_mu


def release_status(up_normal, friction_per_mu, mu):
    demand = WEIGHT-up_normal
    cap = mu*friction_per_mu
    # A tiny tolerance keeps numerical force-balance roundoff out of the label.
    return np.where(demand > cap+1e-10, -1,
           np.where(demand < -cap-1e-10, 1, 0))


def sweep(E_mpa, shape, n=MESH, penalty=K_D, approaches=APPROACH_MM):
    rod = Rod(E_mpa*1e6, n, penalty=penalty)
    state = None
    states, values = [], []
    for u_mm in approaches:
        state, eq = rod.solve(u_mm/1000, shape, state)
        states.append(eq)
        up_n, up_f = release_metrics(eq)
        values.append((u_mm, up_n, up_f, sum(eq['loads']), np.max(eq['overlap']),
                       np.count_nonzero(eq['loads'] > 1e-9), eq['err']))
    return states, np.asarray(values)


def first_hold(values, mu):
    u, normal, friction = values[:,0], values[:,1], values[:,2]
    ok = release_status(normal, friction, mu) == 0
    return None if not np.any(ok) else float(u[ok][0])


def state_grid(values, mu):
    return release_status(values[:,1][None,:], values[:,2][None,:], mu[:,None])


def draw_object(ax, shape):
    if shape == 'circle':
        patch = Circle((0,0), 15, fc='#DDE6EE', ec='#274B64', lw=1.2)
    else:
        patch = FancyBboxPatch((-15,-15), 30,30, boxstyle='round,pad=0,rounding_size=5',
                               fc='#DDE6EE', ec='#274B64', lw=1.2)
    ax.add_patch(patch)


def draw_geometry(data):
    fig, axs = plt.subplots(1,2,figsize=(6.8,3.35),sharex=True,sharey=True,
                            layout='constrained')
    idx = np.flatnonzero(APPROACH_MM == 15.0)[0]
    for ax, shape in zip(axs,SHAPES):
        eq = data[shape,20][0][idx]
        q0 = data[shape,20][0][0]['coordinates'] * 1e3
        q = eq['coordinates'] * 1e3
        hit = np.flatnonzero(eq['loads'] > 1e-9) + 1
        draw_object(ax,shape)
        for sign in (1,-1):
            ax.plot(sign*q0[:,0],q0[:,1], '--', color='#888A92', lw=1.1,
                    label='Open' if sign==1 else None)
            ax.plot(sign*q[:,0],q[:,1], color='#146C73',lw=2.4,
                    label='Closed' if sign==1 else None)
            ax.scatter(sign*q[0,0],q[0,1], marker='s',color='#146C73',s=21,zorder=4)
            ax.scatter(sign*q[hit,0],q[hit,1], color='#D76728', edgecolor='white',
                       linewidth=.35, s=25,zorder=5,label='Contact node' if sign==1 else None)
        ax.set(title=shape.capitalize(),xlabel=r'Horizontal position, $x$ [mm]',
               xlim=(-35,35), ylim=(-25,43), aspect='equal')
        ax.axhline(0, color='#93A0A8',lw=.55,ls=':',zorder=0)
        ax.axvline(0, color='#93A0A8',lw=.55,ls=':',zorder=0)
    axs[0].set_ylabel(r'Vertical position, $y$ [mm]')
    axs[0].legend(loc='lower center', ncol=3, frameon=False, fontsize=7)
    fig.savefig(OUT/'final_geometry.pdf')
    plt.close(fig)


def draw_stability(data):
    fig, axs = plt.subplots(2,3,figsize=(6.8,3.9),sharex=True,sharey=True,
                            layout='constrained')
    palette = ('#C1D3DF','#26856F','#D98A53')
    for row,shape in enumerate(SHAPES):
        for col,E in enumerate(E_MPA):
            ax = axs[row,col]
            vals = data[shape,E][1]
            u, normal, friction = vals[:,0], vals[:,1], vals[:,2]
            demand = WEIGHT-normal
            # At each simulated u, the model's Coulomb limit is affine in mu.
            # Show regions of the continuous mu test between grid columns.
            required = np.divide(np.abs(demand), friction,
                                 out=np.full_like(demand, np.inf), where=friction>0)
            boundary = np.minimum(required, 0.8)
            ax.set_facecolor(palette[0])
            ax.fill_between(u, 0, np.where(demand < 0, boundary, 0),
                            step='mid', color=palette[2], linewidth=0)
            ax.fill_between(u, boundary, .8, step='mid', color=palette[1], linewidth=0)
            ax.set(title=f'{shape.capitalize()}, {E} MPa',xlim=(0,15),ylim=(0,.8),
                   xticks=(0,5,10,15),yticks=(0,.2,.4,.6,.8))
            if row == 1:
                ax.set_xlabel(r'Approach per finger, $u$ [mm]')
    fig.supylabel(r'Friction coefficient, $\mu$ [–]', fontsize=8)
    labels = ('Downward slip','Hold admissible','Upward ejection')
    handles = [Patch(facecolor=color, label=label) for color,label in zip(palette,labels)]
    fig.legend(handles=handles, loc='outside lower center', ncols=3, frameon=False)
    fig.savefig(OUT/'final_stability.pdf')
    plt.close(fig)


def draw_support(data):
    fig,axs=plt.subplots(1,2,figsize=(6.8,2.75), sharey=True,layout='constrained')
    for ax,shape in zip(axs,SHAPES):
        vals=data[shape,20][1]
        u,un,f = vals[:,0], vals[:,1]*1e3, vals[:,2]*1e3
        ax.fill_between(u,un-.4*f,un+.4*f,color='#B4DCD0',label=r'Available, $\mu=0.4$')
        ax.plot(u,un,color='#087F79',lw=1.6,label='Normal only')
        ax.axhline(WEIGHT*1e3, color='#8D4739',lw=1.25,ls='--',label='Weight')
        ax.set(title=shape.capitalize(),xlabel=r'Approach per finger, $u$ [mm]',
               xlim=(0,15), xticks=(0,5,10,15))
        ax.grid(axis='y',alpha=.2)
    axs[0].set_ylabel(r'Upward force on object, $U$ [mN]')
    axs[0].legend(loc='best',fontsize=7,frameon=False)
    fig.savefig(OUT/'final_support.pdf')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--skip-refinement',action='store_true')
    parser.add_argument('--geometry-only',action='store_true')
    args=parser.parse_args()
    plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.labelsize':8,
                         'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    data={}
    result={'mesh_segments':MESH,'penalty_n_m2':K_D,'weight_mN':WEIGHT*1e3,
            'mu_columns':MU.tolist(),'cases':{},'verification':{}}
    rod=Rod(10e6, curvature=0)
    target=.0015
    applied=3*10e6*I/L**3*target
    _,eq=rod.solve(0,tip_force=applied)
    delta=eq['coordinates'][-1,0]-BASE_X
    result['verification']['straight_beam']={'load_mN':applied*1e3,'tip_mm':delta*1e3,
                                            'theory_mm':target*1e3,'err_pct':abs(delta-target)/target*100}
    assert abs(delta-target)/target < 0.001
    direction = np.random.default_rng(86).normal(size=2*MESH)
    direction /= np.linalg.norm(direction)
    rod = Rod(10e6)
    checks = {}
    for shape in SHAPES:
        control, _ = rod.solve(.012, shape)
        _, open_eq = rod.solve(0,shape)
        assert open_eq['energy'] < 1e-20 and not np.any(open_eq['loads'])
        point = control + 1e-4*direction
        eps = 1e-7
        plus = rod.evaluate(point+eps*direction,.012,shape)[0]
        minus = rod.evaluate(point-eps*direction,.012,shape)[0]
        gradient = np.dot(rod.evaluate(point,.012,shape)[1],direction)
        error = abs((plus-minus)/(2*eps)-gradient)
        assert error < 1e-8
        checks[shape] = {'gradient_error_normalized':error,
                         'open_energy_J':open_eq['energy']}
    result['verification']['gradient_and_open_shape'] = checks
    for shape in SHAPES:
        for E in ((20,) if args.geometry_only else E_MPA):
            st, val = sweep(E,shape)
            data[shape,E]=(st,val)
            nonzero=np.flatnonzero(val[:,3]>1e-8)
            last=val[-1]
            limits = state_grid(val,MU)
            stats={'first_contact_mm':float(val[nonzero[0],0]) if nonzero.size else None,
                   'first_hold_mm':[first_hold(val,mu) for mu in MU],
                   'last_hold_mm':[float(val[limits[i]==0,0][-1]) if np.any(limits[i]==0) else None
                                   for i in range(MU.size)],
                   'status_at_15':limits[:,-1].astype(int).tolist(),
                   'normal_up_at_15_mN':last[1]*1e3,'friction_per_mu_at_15_mN':last[2]*1e3,
                   'right_force_sum_at_15_mN':last[3]*1e3,
                   'max_penetration_um':np.max(val[:,4])*1e6,
                   'max_gradient_inf':np.max(val[:,6]), 'contact_nodes_at_15':int(last[5])}
            result['cases'][f'{shape}, {E} MPa']=stats
            print(f'{shape}, {E} MPa: {stats}',flush=True)
    draw_geometry(data)
    if not args.geometry_only:
        draw_stability(data)
        draw_support(data)
        with (OUT/'final_sweep.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(('shape','E_MPa','u_mm','up_normal_mN','friction_per_mu_mN',
                        'right_N_sum_mN','max_overlap_um','contact_nodes','scaled_grad_inf',
                        *[f'status_mu_{m:.1f}' for m in MU]))
            for (shape,E),(st,val) in data.items():
                limits=state_grid(val,MU)
                for i,(u,un,uf,N,pen,hits,err) in enumerate(val):
                    w.writerow((shape,E,u,un*1e3,uf*1e3,N*1e3,pen*1e6,int(hits),err,
                                *limits[:,i].tolist()))
    (OUT/'final_results.json').write_text(json.dumps(result,indent=2)+'\n')
    if not args.skip_refinement and not args.geometry_only:
        refine={}
        soft={}
        for shape in SHAPES:
            refine[shape]={}
            soft[shape]={}
            for n,kp in ((16,K_D),(32,K_D),(64,K_D),(32,K_D/2),(32,K_D*2)):
                s,v=data[shape,20] if (n,kp)==(MESH,K_D) else sweep(20,shape,n,kp)
                r={'first_contact_mm': next((float(r[0]) for r in v if r[3]>1e-8),None),
                   'first_hold_mm_mu_04':first_hold(v,.4), 'first_hold_mm_mu_06':first_hold(v,.6),
                   'up_normal_at_15_mN':v[-1,1]*1e3, 'friction_per_mu_at_15_mN':v[-1,2]*1e3,
                   'max_overlap_um':np.max(v[:,4])*1e6}
                refine[shape][f'N={n}, kp={kp:g}']=r
                print(f'Refinement {shape}, N={n}, kp={kp:g}: {r}',flush=True)
                _,v5 = data[shape,5] if (n,kp)==(MESH,K_D) else sweep(5,shape,n,kp)
                r5 = {'first_hold_mm_mu_02':first_hold(v5,.2),
                      'max_up_at_15_mN_mu_02':(v5[-1,1]+.2*v5[-1,2])*1e3}
                soft[shape][f'N={n}, kp={kp:g}']=r5
                print(f'Soft-case sensitivity {shape}, N={n}, kp={kp:g}: {r5}',flush=True)
        result['verification']['refinement']=refine
        result['verification']['soft_case_sensitivity']=soft
        (OUT/'final_results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

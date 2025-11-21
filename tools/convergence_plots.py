import numpy as np
import matplotlib.pyplot as plt
import os


def get_idx(i, j):
    return (i - 1) * 10 + (j - 1)


def build_collapsed_chain():
    P = np.zeros((100, 100))
    r = np.zeros(100)
    for i in range(1, 11):
        for j in range(1, 11):
            current_row = get_idx(i, j)
            if i == 10 or j == 10:
                next_i = 1 if i == 10 else i
                next_j = 1 if j == 10 else j
                target_col = get_idx(next_i, next_j)
                P[current_row, target_col] = 1.0
                r[current_row] = -25 * (i == 10) + -25 * (j == 10)
            else:
                P[current_row, current_row] = 0.81
                P[current_row, get_idx(i + 1, j)] = 0.09
                P[current_row, get_idx(i, j + 1)] = 0.09
                P[current_row, get_idx(i + 1, j + 1)] = 0.01
                r[current_row] = 1.0
    return P, r


def build_action_matrices():
    P = np.zeros((4, 100, 100))
    r = np.zeros((4, 100))
    def cost(level):
        return -25 if level == 10 else -5
    for i in range(1, 11):
        for j in range(1, 11):
            s_idx = get_idx(i, j)
            if i < 10 and j < 10:
                P[0, s_idx, s_idx] = 0.81
                P[0, s_idx, get_idx(i + 1, j)] = 0.09
                P[0, s_idx, get_idx(i, j + 1)] = 0.09
                P[0, s_idx, get_idx(i + 1, j + 1)] = 0.01
                r[0, s_idx] = 1.0
            P[1, s_idx, get_idx(1, j)] = 1.0
            r[1, s_idx] = cost(i)
            P[2, s_idx, get_idx(i, 1)] = 1.0
            r[2, s_idx] = cost(j)
            P[3, s_idx, get_idx(1, 1)] = 1.0
            r[3, s_idx] = cost(i) + cost(j)
    return P, r


def stationary_convergence(P, tol=1e-12, max_iter=1000000):
    pi = np.zeros(100)
    pi[0] = 1.0
    deltas = []
    for t in range(1, max_iter + 1):
        pi_next = pi @ P
        delta = np.linalg.norm(pi_next - pi, 1)
        deltas.append(delta)
        if delta < tol:
            return deltas, t
        pi = pi_next
    return deltas, max_iter


def poisson_convergence(r_collapsed, P_collapsed, tol=1e-10, max_iter=1000000):
    V = np.zeros(100)
    deltas = []
    for t in range(1, max_iter + 1):
        V_next = r_collapsed + P_collapsed @ V
        delta = np.max(np.abs(V_next - V))
        deltas.append(delta)
        if delta < tol:
            return deltas, t
        V = V_next
    return deltas, max_iter


def value_iteration_convergence(P_action, r_action, setting='c', tol=1e-6, max_iter=20000):
    # setting 'c' = preventative only when other failed; 'd' = preventative any state
    V = np.zeros(100)
    deltas = []
    def allowed_actions_c(i, j):
        i_failed = (i == 10)
        j_failed = (j == 10)
        if not i_failed and not j_failed:
            return [0]
        if i_failed and j_failed:
            return [3]
        if i_failed:
            return [1, 3]
        if j_failed:
            return [2, 3]

    def allowed_actions_d(i, j):
        i_failed = (i == 10)
        j_failed = (j == 10)
        if not i_failed and not j_failed:
            return [0, 1, 2, 3]
        if i_failed and j_failed:
            return [3]
        if i_failed:
            return [1, 3]
        if j_failed:
            return [2, 3]

    if setting == 'c':
        allowed_fn = allowed_actions_c
    else:
        allowed_fn = allowed_actions_d

    for t in range(1, max_iter + 1):
        V_new = V.copy()
        for i in range(1, 11):
            for j in range(1, 11):
                s = get_idx(i, j)
                acts = allowed_fn(i, j)
                qvals = [r_action[a, s] + P_action[a, s].dot(V) for a in acts]
                V_new[s] = max(qvals)
        delta = np.max(np.abs(V_new - V))
        deltas.append(delta)
        V = V_new
        if delta < tol:
            return deltas, t, V
    return deltas, max_iter, V


def simulation_running_average(T=200000, seed=42):
    rng = np.random.default_rng(seed)
    s = (1, 1)
    reward = 0.0
    running = []
    deteriorations = rng.binomial(1, 0.1, size=(T, 2))
    for t in range(T):
        i, j = s
        i_failed = (i == 10)
        j_failed = (j == 10)
        if i_failed or j_failed:
            reward += -25 if i_failed else 0
            reward += -25 if j_failed else 0
            s = (1 if i_failed else i, 1 if j_failed else j)
        else:
            reward += 1
            d1 = deteriorations[t, 0]
            d2 = deteriorations[t, 1]
            s = (i + d1, j + d2)
        if (t+1) % 100 == 0:
            running.append((t+1, reward / (t+1)))
    return running


def save_plot_deltas(deltas, filename, ylabel='Delta', xlabel='Iteration', logy=True):
    plt.figure(figsize=(6, 4))
    iters = np.arange(1, len(deltas) + 1)
    plt.plot(iters, deltas, marker='.', markersize=2)
    if logy:
        plt.yscale('log')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def main():
    outdir = 'convergence_plots'
    os.makedirs(outdir, exist_ok=True)

    P_collapsed, r_collapsed = build_collapsed_chain()
    P_action, r_action = build_action_matrices()

    print('Running stationary convergence...')
    deltas_pi, it_pi = stationary_convergence(P_collapsed, tol=1e-12, max_iter=1000000)
    print('Stationary converged in', it_pi, 'iterations')
    save_plot_deltas(deltas_pi, os.path.join(outdir, 'stationary_convergence.png'), ylabel='L1 norm of change')

    print('Running Poisson convergence...')
    deltas_p, it_p = poisson_convergence(r_collapsed, P_collapsed, tol=1e-10, max_iter=1000000)
    print('Poisson converged in', it_p, 'iterations')
    save_plot_deltas(deltas_p, os.path.join(outdir, 'poisson_convergence.png'), ylabel='Inf norm of change')

    print('Running value iteration (setting c)...')
    deltas_c, it_c, Vc = value_iteration_convergence(P_action, r_action, setting='c', tol=1e-6, max_iter=20000)
    print('Value iteration (c) converged in', it_c, 'iterations')
    save_plot_deltas(deltas_c, os.path.join(outdir, 'valueiter_c_convergence.png'), ylabel='Inf norm of change')

    print('Running value iteration (setting d)...')
    deltas_d, it_d, Vd = value_iteration_convergence(P_action, r_action, setting='d', tol=1e-6, max_iter=20000)
    print('Value iteration (d) converged in', it_d, 'iterations')
    save_plot_deltas(deltas_d, os.path.join(outdir, 'valueiter_d_convergence.png'), ylabel='Inf norm of change')

    print('Running Monte Carlo simulation (running average)...')
    running = simulation_running_average(T=200000, seed=42)
    xs = [x for x, y in running]
    ys = [y for x, y in running]
    plt.figure(figsize=(6, 4))
    plt.plot(xs, ys)
    plt.xlabel('Steps')
    plt.ylabel('Running average reward')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'simulation_running_average.png'), dpi=150)
    plt.close()

    # Summarize results
    print('\nSummary:')
    print('Stationary iterations:', it_pi)
    print('Poisson iterations:', it_p)
    print('Value iteration (c) iterations:', it_c)
    print('Value iteration (d) iterations:', it_d)
    print('Plots saved to', outdir)


if __name__ == '__main__':
    main()

import numpy as np
import plotly.graph_objects as go

rng = np.random.default_rng(42)
T = 1000000

# Task b.1) Producing long-run-average reward through simulation
s = (1, 1)
reward = 0

deteriorations = rng.binomial(1, 0.1, size=(T, 2))

for t in range(T):
    i, j = s

    i_failed = i == 10
    j_failed = j == 10

    if i_failed or j_failed:
        # apply repair costs
        reward += -25 if i_failed else 0
        reward += -25 if j_failed else 0

        s = (1 if i_failed else i, 1 if j_failed else j)
        continue

    reward += 1

    # simulate deterioration
    d1 = deteriorations[t, 0]
    d2 = deteriorations[t, 1]

    s = (i + d1, j + d2)

print("(B.1) Long-run Average Reward (simulation): ", reward / T)

# Task b.2) Producing long-run-average reward through stationary state distribution

# First we produce the collapsed Markov Decision Chain (now Markov Reward Chain)
# transition matrix P and reward vector r
P = np.zeros((100, 100))
r = np.zeros(100)


def get_idx(i, j):
    return (i - 1) * 10 + (j - 1)


for i in range(1, 11):
    for j in range(1, 11):
        current_row = get_idx(i, j)

        # CASE A: FAILURE (Deterministic Repair)
        if i == 10 or j == 10:
            next_i = 1 if i == 10 else i
            next_j = 1 if j == 10 else j

            target_col = get_idx(next_i, next_j)
            P[current_row, target_col] = 1.0

            r[current_row] = -25 * (i == 10) + -25 * (j == 10)

        # CASE B: WORKING (Probabilistic Drift)
        else:
            P[current_row, current_row] = 0.81
            P[current_row, get_idx(i + 1, j)] = 0.09
            P[current_row, get_idx(i, j + 1)] = 0.09
            P[current_row, get_idx(i + 1, j + 1)] = 0.01

            r[current_row] = 1

# Finding the stationary distribution through forward recursion
pi = np.zeros(100)
pi[0] = 1

for t in range(T):
    pi = pi @ P

print("(B.2) Long Run Average Reward (through stationarity):", np.dot(pi, r))

# Task b.3) Producing long-run-average reward through Poisson Equation value iteration
# we reuse the already computed transition matrix V and reward vector r from the previous step
V = np.zeros(100)
for t in range(T):
    V = r + P @ V

V_star = V - V.min()
phi = r + P @ V_star - V_star

print("(B.3) Long Run Average Reward (through Poissoin Equation):", phi[0])

###############################

# Task c)
# When it comes to task C and D, we'll need to calculate the transition matrix and reward vectors for each action

P = np.zeros((4, 100, 100))
r = np.zeros((4, 100))


def cost(level):
    return -25 if level == 10 else -5


# Note: We calculate transitions for ALL states and actions, but we will only select
# the legal transitions during value iteration later
for i in range(1, 11):
    for j in range(1, 11):
        s_idx = get_idx(i, j)

        # --- ACTION 0: WAIT ---
        # For failure states, Action 0 is impossible.
        if i < 10 and j < 10:
            P[0, s_idx, s_idx] = 0.81
            P[0, s_idx, get_idx(i + 1, j)] = 0.09
            P[0, s_idx, get_idx(i, j + 1)] = 0.09
            P[0, s_idx, get_idx(i + 1, j + 1)] = 0.01
            r[0, s_idx] = 1.0

        # --- ACTION 1: REPAIR A ---
        P[1, s_idx, get_idx(1, j)] = 1.0
        r[1, s_idx] = cost(i)

        # --- ACTION 2: REPAIR B ---
        P[2, s_idx, get_idx(i, 1)] = 1.0
        r[2, s_idx] = cost(j)

        # --- ACTION 3: REPAIR BOTH ---
        P[3, s_idx, get_idx(1, 1)] = 1.0
        r[3, s_idx] = cost(i) + cost(j)


# Now we need to perform value iteration
# by filtering for legal actions
def value_iteration(normal_allowed_actions: list):
    V = np.zeros(100)
    policy = np.zeros(100, dtype=int)

    for t in range(10000):
        V_prev = V.copy()

        for i in range(1, 11):
            for j in range(1, 11):
                s = get_idx(i, j)

                allowed_actions = []

                i_failed = i == 10
                j_failed = j == 10

                # This is specific to the task
                if not i_failed and not j_failed:
                    allowed_actions = normal_allowed_actions
                if i_failed and j_failed:
                    allowed_actions = [3]  # Fix both
                if i_failed:
                    allowed_actions = [1, 3]  # Fix only A or Fix Both
                if j_failed:
                    allowed_actions = [2, 3]  # Fix only B or Fix Both

                best_val = -np.inf
                best_action = -1
                for a in allowed_actions:
                    val = r[a, s] + np.dot(P[a, s], V_prev)

                    if val > best_val:
                        best_val = val
                        best_action = a

                V[s] = best_val
                policy[s] = best_action
    return V, policy


# Function to dislplay optimal policy as a grid
def plot_optimal_policy(policy) -> go.Figure:
    fig = go.Figure()

    colorscale = ["grey", "blue", "red", "green"]
    levels = list(range(1, 11))

    fig.add_trace(
        go.Heatmap(
            z=policy.reshape(10, 10),
            x=levels,
            y=levels,
            colorscale=colorscale,
            showscale=True,
            xgap=1,
            ygap=1,
            colorbar=dict(
                orientation="h",
                y=1.2,
                x=0.5,
                yanchor="top",
                tickmode="array",
                tickvals=[0, 1, 2, 3],
                ticktext=[
                    "Do Nothing",
                    "Repair 'A'",
                    "Repair 'B'",
                    "Repair Both",
                ],
                ticks="outside",
                thickness=20,
                len=0.7,
            ),
        )
    )

    fig.update_yaxes(title="Component 'A' Deterioration Level")
    fig.update_xaxes(title="Component 'B' Deterioration Level")
    fig.update_layout(width=550, height=550)

    return fig


# When nothing is broken, we can only "wait"
V, policy = value_iteration(normal_allowed_actions=[0])

# reconstruct optimal policy P and r
P_star = np.zeros((100, 100))
r_star = np.zeros(100)
for i in range(1, 11):
    for j in range(1, 11):
        s = get_idx(i, j)

        a = policy[s]
        P_star[s] = P[a, s]
        r_star[s] = r[a, s]

V_star = V - V.min()
phi = r_star + P_star @ V_star - V_star

fig = plot_optimal_policy(policy)
fig.write_image("optimal_policy_c.png")

print("(C) Long Run Average Reward (Allowing 1 preventative action):", phi[0])

# Task d)
# Allow any action when nothing is broken
V, policy = value_iteration(normal_allowed_actions=[0, 1, 2, 3])

# reconstruct optimal policy P and r
P_star = np.zeros((100, 100))
r_star = np.zeros(100)
for i in range(1, 11):
    for j in range(1, 11):
        s = get_idx(i, j)

        a = policy[s]
        P_star[s] = P[a, s]
        r_star[s] = r[a, s]

V_star = V - V.min()
phi = r_star + P_star @ V_star - V_star

fig = plot_optimal_policy(policy)
fig.write_image("optimal_policy_d.png")

print("(D) Long Run Average Reward (Allowing any preventative action):", phi[0])

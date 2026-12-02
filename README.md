# Lagrangian Neural Networks — from scratch in PyTorch

Part of my **Paper → Code** series: read a research paper closely, work through the mathematics, and implement it independently.

> **Paper:** M. Cranmer, S. Greydanus, S. Hoyer, P. Battaglia, D. Spergel, S. Ho. *Lagrangian Neural Networks.* ICLR 2020 Workshop on Integration of Deep Neural Models and Differential Equations. [arXiv:2003.04630](https://arxiv.org/abs/2003.04630)
>
> **Original implementation (JAX):** https://github.com/MilesCranmer/lagrangian_nns

This is an **independent PyTorch implementation** written from the paper. It is not a port or copy of the authors' JAX code. **The paper has not been reproduced here.** So far this repository only covers generating the physical data for the first experiment. No neural network has been built or trained yet.

---

## Status

| Stage | State |
|---|---|
| Simple pendulum simulator (RK4) | ✅ Completed |
| Multi-trajectory dataset + trajectory-wise train/test split | ✅ Completed |
| Conversion to PyTorch tensors | ✅ Completed |
| Visualisation of a single simulated trajectory | ✅ Completed |
| Visualisation of the full training dataset (e.g. phase-space plot of all trajectories) | ⏳ Not yet done |
| Lagrangian network and Euler–Lagrange layer (autograd, Hessians) | 🔜 Upcoming |
| Training, evaluation, comparison with a baseline | 🔜 Upcoming |
| Double pendulum and the other systems from the paper | 🔜 Upcoming |

**Current stage:** generating reliable physical data for the simple pendulum before building the neural architecture.

---

## Why Lagrangian Neural Networks?

A plain neural network can learn the dynamics directly as $f_\theta(q, \dot q) \approx \ddot q$. Nothing in that model makes it respect conservation of energy. An LNN learns a scalar **Lagrangian** $\mathcal{L}_\theta(q, \dot q)$ instead, and gets the accelerations from the Euler–Lagrange equations. Because the network has to go through Lagrangian mechanics, energy conservation is built into the model's structure. And unlike Hamiltonian NNs, it does not need canonical coordinates.

## The mathematics

### Simple pendulum

A point mass $m$ on a rigid rod of length $l$, with angle $\theta$ measured from the vertical:

$$
T = \tfrac12 m l^2 \dot\theta^2, \qquad V = -m g l \cos\theta, \qquad \mathcal{L} = T - V = \tfrac12 m l^2 \dot\theta^2 + m g l \cos\theta
$$

Euler–Lagrange equation:

$$
\frac{d}{dt}\frac{\partial \mathcal{L}}{\partial \dot\theta} - \frac{\partial \mathcal{L}}{\partial \theta} = 0
\;\;\Longrightarrow\;\;
\ddot\theta = -\frac{g}{l}\sin\theta
$$

The notebook uses $g = 9.81\ \text{m/s}^2$ and $l = 1\ \text{m}$. The state is $s = (\theta, \omega)$ with $\omega = \dot\theta$, so

$$
\dot s = f(s) = \begin{pmatrix} \omega \\ -\frac{g}{l}\sin\theta \end{pmatrix}.
$$

### RK4 integration

The ODE is stepped with classical fourth-order Runge–Kutta ($\Delta t = 0.01$ s):

$$
\begin{aligned}
k_1 &= f(s_n), & k_2 &= f\!\left(s_n + \tfrac{\Delta t}{2} k_1\right),\\
k_3 &= f\!\left(s_n + \tfrac{\Delta t}{2} k_2\right), & k_4 &= f(s_n + \Delta t\, k_3),\\
s_{n+1} &= s_n + \tfrac{\Delta t}{6}\left(k_1 + 2k_2 + 2k_3 + k_4\right).
\end{aligned}
$$

RK4 has $O(\Delta t^4)$ global error. That keeps the training targets accurate without a very small step size. The explicit Euler method, by contrast, visibly gains energy on a pendulum. Re-running the notebook's code, the largest absolute energy drift per unit mass over the 100 trajectories was about $2.5\times10^{-7}$.

### What the LNN will do (upcoming)

For a learned $\mathcal{L}_\theta(q,\dot q)$, expanding the Euler–Lagrange equation with the chain rule gives the accelerations:

$$
\ddot q = \left(\nabla_{\dot q}\nabla_{\dot q}^{\top}\mathcal{L}\right)^{-1}\left[\nabla_q \mathcal{L} - \left(\nabla_{q}\nabla_{\dot q}^{\top}\mathcal{L}\right)\dot q\right]
$$

This needs gradients and **second-order derivatives** (Hessian blocks) of the network output with respect to its inputs. That will be done with PyTorch's `torch.autograd` / `torch.func`.

---

## Dataset (as generated in the notebook)

| Setting | Value |
|---|---|
| Trajectories | 100 |
| Initial angle $\theta_0$ | $\mathcal U(-\pi, \pi)$ |
| Initial angular velocity $\omega_0$ | $\mathcal U(-2, 2)$ rad/s |
| Step size / duration | 0.01 s / 10 s → 1000 steps per trajectory |
| Inputs | $(\theta, \omega)$ |
| Target | $\ddot\theta = -(g/l)\sin\theta$, evaluated at each stored state |
| Seed | 42 (NumPy and PyTorch) |

**Train/test split:** the split is by whole trajectories. Trajectories 0–79 go to training and 80–99 to testing, and only then are they flattened into individual time steps. No time step from a test trajectory appears in training. Because initial conditions are drawn i.i.d., taking the first 80 is equivalent to a random trajectory-level split.

| Array | Shape |
|---|---|
| `all_states` | (100, 1000, 2) |
| `all_accelerations` | (100, 1000) |
| `X_train`, `Y_train` | (80000, 2), (80000, 1) |
| `X_test`, `Y_test` | (20000, 2), (20000, 1) |

Tensors are `float32`. The simulation runs in `float64`.

**Note on the data:** with these ranges, some initial conditions have more energy than the separatrix ($E > g/l$). For those, the pendulum swings over the top and rotates, and $\theta$ is not wrapped. On re-running the notebook's code, 14 of the 100 trajectories rotate, and $\theta$ reaches about ±38 rad. This does not affect the physics, because the dynamics only depend on $\sin\theta$, but it widens the input range the model will see.

![Single trajectory, θ₀ = 1 rad, ω₀ = 0](figures/single_trajectory_theta0_1.png)

*Angle, angular velocity, and acceleration for one trajectory ($\theta_0 = 1$ rad, $\omega_0 = 0$), taken from the notebook output.*

---

## Running it

```bash
git clone https://github.com/manseerataulakh/lagrangian-neural-networks-from-scratch.git
cd lagrangian-neural-networks-from-scratch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/01_pendulum_data_generation.ipynb
```

Run the cells in order. The dataset cell depends on the random state set by the seed in the first cell. The committed outputs came from Google Colab (PyTorch 2.14.1+cpu, NumPy 2.4.6, CPU). The notebook also runs in Colab without changes.

## Repository layout

```
notebooks/01_pendulum_data_generation.ipynb   executed notebook, outputs kept
figures/single_trajectory_theta0_1.png        figure extracted from the notebook output
requirements.txt
```

The simulation code lives only in the notebook for now. It will move into a module when the LNN code needs to import it.

## Citation

```bibtex
@article{cranmer2020lagrangian,
  title   = {Lagrangian Neural Networks},
  author  = {Cranmer, Miles and Greydanus, Sam and Hoyer, Stephan and Battaglia, Peter and Spergel, David and Ho, Shirley},
  journal = {arXiv preprint arXiv:2003.04630},
  year    = {2020}
}
```

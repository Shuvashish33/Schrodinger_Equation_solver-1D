# Solving the 1D Schrödinger Equation via Matrix Diagonalization (Finite Difference Method)
Here, I have solved 1D Schrödinger Equation esing numpy and vis matrix diagonalization method. For this I didn't just code and solve but also understood and explained the mathematics and physics behind this code and equation in a very comprehensive way, which took hours to make. You can read the explanation below-



A beginner-friendly, step-by-step computational physics implementation of the **1D Time-Independent Schrödinger Equation (TISE)** using the **Central Finite Difference** method and **Matrix Diagonalization** in Python/NumPy.

Unlike shooting methods or boundary value ODE solvers (`solve_bvp`), turning the Schrödinger equation into a matrix eigenvalue problem ( $H\psi = E\psi$ ) requires **no initial guesses**, avoids trivial zero-solution hacks, and computes **all energy eigenvalues and wavefunctions simultaneously**.

---

## Table of Contents
1. [Physical Model](#1-physical-model)
2. [From Continuous Space to a Discrete Grid (`N + 2` and `[1:-1]`)](#2-from-continuous-space-to-a-discrete-grid-n--2-and-1-1)
3. [Mathematics: Finite Difference Equations (Toy Model $N = 3$)](#3-mathematics-finite-difference-equations-toy-model-n--3)
4. [Building the Kinetic Energy Matrix $T$ in NumPy](#4-building-the-kinetic-energy-matrix-t-in-numpy)
5. [Why the Potential Energy Matrix $V$ is Diagonal](#5-why-the-potential-energy-matrix-v-is-diagonal)
6. [Solving $H\psi = E\psi$ & Extracting States (`[:, n]`)](#6-solving-hpsi--epsi--extracting-states--n)
7. [Continuous Wavefunction Normalization (`/ np.sqrt(dx)`)](#7-continuous-wavefunction-normalization--npsqrtdx)
8. [Scaling Up to $N = 500$ & Full Code](#8-scaling-up-to-n--500--full-code)
9. [Extending to Other Quantum Potentials](#9-extending-to-other-quantum-potentials)

---

## 1. Physical Model

The 1D Time-Independent Schrödinger Equation is:

$$-\frac{\hbar^2}{2m} \frac{d^2 u(x)}{dx^2} + V(x)\,u(x) = E\,u(x)$$

For a **Particle in a 1D Infinite Potential Well (Box)** of length $L = 1$:
* Inside the box ($0 < x < 1$), the potential is $V(x) = 0$.
* At the infinite walls ($x = 0$ and $x = 1$), the wavefunction must vanish: $u(0) = 0$ and $u(1) = 0$.

Working in dimensionless (natural) units where $\frac{\hbar^2}{2m} = 1$, the differential equation simplifies to:

$$-\frac{d^2 u}{dx^2} + V(x)\,u(x) = E\,u(x)$$

Its known exact analytical solutions for $V(x) = 0$ are:

$$E_n = n^2 \pi^2, \qquad u_n(x) = \sqrt{2}\sin(n\pi x), \qquad n = 1, 2, 3, \dots$$

---

## 2. From Continuous Space to a Discrete Grid (`N + 2` and `[1:-1]`)

To understand how the code works without getting lost in $500 \times 500$ matrices, let's trace the entire algorithm using a small toy grid with **$N = 3$ interior points**.

Inside the box $[0, 1]$, we want $N = 3$ unknown points where the wave can vary ($u_1, u_2, u_3$), plus the 2 boundary walls at $x = 0$ and $x = 1$ where the wave height is **already known** ($u_0 = 0$ and $u_4 = 0$).

That requires **$N + 2 = 5$ total grid points**:

```python
N = 3
x = np.linspace(0, 1, N + 2)[1:-1]
dx = x[1] - x[0]
```

Here is what `np.linspace(0, 1, 5)` produces before slicing:

| Index (`+`) | Index (`-`) | `x` value | Role in Physics | Value of $u(x)$ |
| :---: | :---: | :---: | :--- | :--- |
| `0` | `-5` | `0.00` | Left wall (Boundary) | $u_0 = 0$ **(Known)** |
| `1` | `-4` | `0.25` | Interior point 1 | $u_1$ **(Unknown)** |
| `2` | `-3` | `0.50` | Interior point 2 | $u_2$ **(Unknown)** |
| `3` | `-2` | `0.75` | Interior point 3 | $u_3$ **(Unknown)** |
| `4` | `-1` | `1.00` | Right wall (Boundary) | $u_4 = 0$ **(Known)** |

### Why `[1:-1]` instead of `np.linspace(0, 1, N)`?
In Python slicing `array[start : stop]`, `start` is **included** and `stop` is **excluded**. Index `-1` always refers to the last element regardless of how large `N` is.
* `[1:-1]` drops index `0` (`0.00`) and index `-1` (`1.00`), leaving only the $N = 3$ unknown interior points:
  `x = [0.25, 0.50, 0.75]` with step size `dx = 0.25`.
* If we did not slice off the endpoints, the solver would treat $u(0)$ and $u(1)$ as free unknowns instead of enforcing the rigid walls $u(0) = u(1) = 0$.

---

## 3. Mathematics: Finite Difference Equations (Toy Model $N = 3$)

Using the second-order **Central Finite Difference** formula for the second derivative at grid point $i$:

$$u''(x_i) \approx \frac{u_{i-1} - 2u_i + u_{i+1}}{\Delta x^2}$$

Substituting this into $-u''(x_i) = E\,u_i$ (multiplying by $-1$):

$$\frac{-u_{i-1} + 2u_i - u_{i+1}}{\Delta x^2} = E\,u_i$$

For $N = 3$, $\Delta x = 0.25$, so $\Delta x^2 = 0.0625$ and $\frac{1}{\Delta x^2} = 16$. Writing this equation at each of our 3 interior points:

1. **At $i = 1$ ($x_1 = 0.25$):**
   $$16(-u_0 + 2u_1 - u_2) = E\,u_1$$
   Since $u_0 = 0$ (left wall), $u_0$ vanishes:
   $$32u_1 - 16u_2 + 0u_3 = E\,u_1$$

2. **At $i = 2$ ($x_2 = 0.50$):**
   $$16(-u_1 + 2u_2 - u_3) = E\,u_2$$
   $$-16u_1 + 32u_2 - 16u_3 = E\,u_2$$

3. **At $i = 3$ ($x_3 = 0.75$):**
   $$16(-u_2 + 2u_3 - u_4) = E\,u_3$$
   Since $u_4 = 0$ (right wall), $u_4$ vanishes:
   $$0u_1 - 16u_2 + 32u_3 = E\,u_3$$

Writing all three simultaneous equations in matrix form $T\mathbf{u} = E\mathbf{u}$:

$$\begin{bmatrix} 32 & -16 & 0 \\ -16 & 32 & -16 \\ 0 & -16 & 32 \end{bmatrix} \begin{bmatrix} u_1 \\ u_2 \\ u_3 \end{bmatrix} = E \begin{bmatrix} u_1 \\ u_2 \\ u_3 \end{bmatrix}$$

Notice how slicing `[1:-1]` automatically bakes the boundary conditions $u_0 = 0$ and $u_4 = 0$ into the top and bottom rows of the matrix.

---

## 4. Building the Kinetic Energy Matrix $T$ in NumPy

In Python, that $N \times N$ tridiagonal matrix is constructed in a single line:

```python
T = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / dx**2
```

For $N = 3$, using scalar multiplication and element-wise matrix subtraction:

1. **`2 * np.eye(3)`** (main diagonal, `k=0`):

   $$
   \begin{bmatrix}
   2 & 0 & 0 \\
   0 & 2 & 0 \\
   0 & 0 & 2
   \end{bmatrix}
   $$

2. **`np.eye(3, k=1)`** (superdiagonal, 1 step above main diagonal) and **`np.eye(3, k=-1)`** (subdiagonal, 1 step below):

   $$
   \begin{bmatrix}
   2 & 0 & 0 \\
   0 & 2 & 0 \\
   0 & 0 & 2
   \end{bmatrix}
   -
   \begin{bmatrix}
   0 & 1 & 0 \\
   0 & 0 & 1 \\
   0 & 0 & 0
   \end{bmatrix}
   -
   \begin{bmatrix}
   0 & 0 & 0 \\
   1 & 0 & 0 \\
   0 & 1 & 0
   \end{bmatrix}
   =
   \begin{bmatrix}
   2 & -1 & 0 \\
   -1 & 2 & -1 \\
   0 & -1 & 2
   \end{bmatrix}
   $$

3. **Dividing by `dx**2`** ($0.0625$, equivalent to multiplying every entry by $16$):

   $$
   T =
   \begin{bmatrix}
   32 & -16 & 0 \\
   -16 & 32 & -16 \\
   0 & -16 & 32
   \end{bmatrix}
   $$

---

## 5. Why the Potential Energy Matrix $V$ is Diagonal

In the full equation $-u''(x_i) + V(x_i)u_i = E\,u_i$, the potential energy term $V(x_i)u_i$ acts **locally** at point $i$—it only multiplies $u_i$ and never involves neighboring points $u_{i-1}$ or $u_{i+1}$.

For example, if we had a potential $V(x) = x^2$ on `x = [0.25, 0.50, 0.75]`, the potential terms $[0.0625\,u_1,\; 0.2500\,u_2,\; 0.5625\,u_3]$ written as a matrix-vector product become:

$$\begin{bmatrix} 0.0625 & 0 & 0 \\ 0 & 0.2500 & 0 \\ 0 & 0 & 0.5625 \end{bmatrix} \begin{bmatrix} u_1 \\ u_2 \\ u_3 \end{bmatrix} = \begin{bmatrix} 0.0625\,u_1 \\ 0.2500\,u_2 \\ 0.5625\,u_3 \end{bmatrix}$$

Because all off-diagonal couplings are zero, $V$ is always a **diagonal matrix**, created with `np.diag(...)`. For a particle in a box ($V(x) = 0$), `V = np.diag(np.zeros_like(x))` produces an $N \times N$ matrix of zeros so we can form the total Hamiltonian matrix:

$$H = T + V$$

---

## 6. Solving $H\psi = E\psi$ & Extracting States (`[:, n]`)

Since $H$ is a real symmetric matrix ($H = H^T$), we use NumPy's specialized symmetric eigensolver `np.linalg.eigh`:

```python
H = T + V
energies, wavefunctions = np.linalg.eigh(H)
```

`eigh` returns two arrays, automatically **sorted from lowest energy to highest**:
* `energies`: 1D array of $N$ eigenvalues $[E_0, E_1, \dots, E_{N-1}]$.
* `wavefunctions`: 2D matrix of shape $(N, N)$ where **each column is an eigenvector**:

```text
                col 0     col 1     col 2
               (n = 1)   (n = 2)   (n = 3)
row 0 (x=0.25) [ 0.5000,  0.7071,  0.5000 ]
row 1 (x=0.50) [ 0.7071,  0.0000, -0.7071 ]
row 2 (x=0.75) [ 0.5000, -0.7071,  0.5000 ]
```

*(Note: Eigenvectors are unique up to an overall $\pm 1$ sign; `eigh` may flip the sign of a column without changing the physics.)*

For our coarse $N = 3$ toy model, the exact numerical output is:

| State (`n`) | Computed `energies[n]` | Exact ($n^2\pi^2$) | Eigenvector `wavefunctions[:, n]` |
| :---: | :---: | :---: | :--- |
| `0` (Ground) | `9.3726` | `9.8696` | `[0.5000, 0.7071, 0.5000]` |
| `1` (1st Excited) | `32.0000` | `39.4784` | `[0.7071, 0.0000, -0.7071]` |
| `2` (2nd Excited) | `54.6274` | `88.8264` | `[0.5000, -0.7071, 0.5000]` |

To extract the $n$-th wavefunction for plotting, we slice `wavefunctions[:, n]`:
* `:` before the comma selects **all rows** (all spatial $x$ positions).
* `n` after the comma selects **column `n`** (the $n$-th energy state).

---

## 7. Continuous Wavefunction Normalization (`/ np.sqrt(dx)`)

By linear algebra convention, `np.linalg.eigh` normalizes discrete vectors by Euclidean length (without $\Delta x$):

$$\sum_{i=1}^{N} |\psi_{\text{raw}, i}|^2 = 1$$

For $N = 3$: $0.5^2 + 0.7071^2 + 0.5^2 = 1.0$. However, in continuous quantum mechanics, the **probability integral** over space must equal $1$:

$$\int_0^1 |\psi(x)|^2 \, dx \approx \sum_{i=1}^{N} |\psi_i|^2 \, \Delta x = 1$$

If we divide the raw eigenvector by $\sqrt{\Delta x}$:

$$\psi_n = \frac{\psi_{\text{raw}}}{\sqrt{\Delta x}}$$

Then when $\psi_n$ is squared inside the probability integral, $(\sqrt{\Delta x})^2$ cancels the $\Delta x$ step width:

$$\sum_{i=1}^{N} \left(\frac{\psi_{\text{raw}, i}}{\sqrt{\Delta x}}\right)^2 \Delta x = \sum_{i=1}^{N} \frac{\psi_{\text{raw}, i}^2}{\Delta x} \cdot \Delta x = \sum_{i=1}^{N} \psi_{\text{raw}, i}^2 = 1$$

For $N = 3$ ($\Delta x = 0.25$, $\sqrt{\Delta x} = 0.5$), dividing `[0.5000, 0.7071, 0.5000]` by `0.5` yields `[1.0000, 1.4142, 1.0000]`.
* The peak at $x = 0.5$ is $1.4142 \approx \sqrt{2}$, matching the exact analytical amplitude $\sqrt{2}\sin(\pi x)$.
* Checking the Riemann sum area confirms: $(1.0^2 + 1.4142^2 + 1.0^2) \times 0.25 = 4 \times 0.25 = 1.0$.

We do not multiply by `dx` in the `plt.plot(x, psi_n)` call because we are plotting the wavefunction $\psi_n(x)$ itself, not the integrated area.

---

## 8. Scaling Up to $N = 500$ & Full Code

With $N = 3$, the coarse step $\Delta x = 0.25$ gave `E0 = 9.3726` (~5% error vs. $\pi^2 \approx 9.8696$).

Setting **`N = 500`** shrinks $\Delta x$ to $\frac{1}{501} \approx 0.002$. Because central finite difference error scales as $\mathcal{O}(\Delta x^2)$, decreasing $\Delta x$ by $\sim 125\times$ reduces the error by $\sim 15{,}600\times$, yielding `E0 = 9.86957` (5–6 digits of precision) in ~20 milliseconds.

### Complete Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt

# 1. Setup spatial grid (exclude x=0 and x=1 because u=0 at the walls)
N = 500
x = np.linspace(0, 1, N + 2)[1:-1]
dx = x[1] - x[0]

# 2. Build Kinetic Energy matrix (-d^2/dx^2) using central finite difference
T = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / dx**2

# 3. Build Potential Energy matrix V(x) (0 for particle in a box)
V = np.diag(np.zeros_like(x))

# 4. Assemble Hamiltonian H = T + V and solve H * psi = E * psi
H = T + V
energies, wavefunctions = np.linalg.eigh(H)

# Print the first 3 energy eigenvalues
print("Ground state E0:", energies[0])   # ~9.8696  (exact: pi^2)
print("1st excited  E1:", energies[1])   # ~39.4784 (exact: 4*pi^2)
print("2nd excited  E2:", energies[2])   # ~88.8264 (exact: 9*pi^2)

# 5. Plot the first 3 normalized eigenfunctions
# Note: f"n={n+1}, E={energies[n]:.2f}" formats quantum number (1-indexed) and rounds E to 2 decimals
for n in range(3):
    psi_n = wavefunctions[:, n] / np.sqrt(dx)
    plt.plot(x, psi_n, label=f"n={n+1}, E={energies[n]:.2f}")

plt.xlabel("x")
plt.ylabel("u(x)")
plt.title("1D Particle in a Box: First 3 Eigenstates")
plt.legend()
plt.grid(True)
plt.show()
```

---

## 9. Extending to Other Quantum Potentials

One of the biggest advantages of this formulation is that switching to a completely different physical system only requires changing the domain `x` and the diagonal potential `V`—the solver remains identical.

For example, to solve the **Quantum Harmonic Oscillator** ($V(x) = x^2$ on $x \in [-5, 5]$, where $\psi(\pm 5) \approx 0$):

```python
x = np.linspace(-5, 5, N + 2)[1:-1]
dx = x[1] - x[0]

T = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / dx**2
V = np.diag(x**2)

H = T + V
energies, wavefunctions = np.linalg.eigh(H)
# Yields E_n = 1, 3, 5, ... (for -u'' + x^2 u = E u)
```

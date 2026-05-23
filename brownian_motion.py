import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, norm

def simulate_brownian_motion(T, n_steps, n_paths=1, seed=None):
    """Simulate multiple Brownian Motion paths using vectorized NumPy operations."""
    dt = T / n_steps
    step_length = np.sqrt(dt)
    
    rng = np.random.default_rng(seed)
    increments = step_length * rng.normal(loc=0.0, scale=1.0, size=(n_paths, n_steps))
    
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 1:] = np.cumsum(increments, axis=1)
    return paths, np.linspace(0, T, n_steps + 1)

def get_covariance(s, t, dt, paths):
    """Calculate manual empirical covariance vs NumPy's reference."""
    idx_s = int(round(s / dt))
    idx_t = int(round(t / dt))
    
    W_s = paths[:, idx_s]
    W_t = paths[:, idx_t]

    # Manual unbiased covariance
    mean_s = np.mean(W_s)
    mean_t = np.mean(W_t)
    emp_cov = (1 / (len(paths) - 1)) * np.sum((W_s - mean_s) * (W_t - mean_t))
    
    np_cov = np.cov(W_s, W_t)[0, 1]
    return emp_cov, np_cov


if __name__ == "__main__":
    # Parameters
    T = 10.0
    n_steps = 1000
    n_paths = 10000
    dt = T / n_steps
    
    # Generate data
    paths, time_grid = simulate_brownian_motion(T, n_steps, n_paths, seed=42)

    # Part B: Plot 3 sample paths
    plt.figure(1, figsize=(10, 5))
    colors = ['red', 'darkgreen', 'purple']
    for i in range(3):
        plt.plot(time_grid, paths[i], color=colors[i], label=f"Path {i+1}")
        
    plt.title("3 Standard Brownian Motion Paths")
    plt.xlabel("Time (t)")
    plt.ylabel("W(t)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    # Part C: Distribution Verification at t = 5
    plt.figure(2, figsize=(10, 5))
    t_check = 5.0
    idx_check = int(round(t_check / dt))
    W_t_realizations = paths[:, idx_check]

    # Empirical vs Theoretical density
    kde = gaussian_kde(W_t_realizations)
    x = np.linspace(W_t_realizations.min() - 1, W_t_realizations.max() + 1, 1000)
    
    plt.plot(x, norm.pdf(x, loc=0, scale=np.sqrt(t_check)), 'r--', label=f"Theoretical N(0, {t_check})")
    plt.plot(x, kde(x), 'b-', label="Empirical (KDE)")
    
    plt.title(f"Distribution Verification at t = {t_check}")
    plt.xlabel("Position")
    plt.ylabel("Density")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.show()

    # Part D: Covariance Verification
    s, t = 2.0, 6.0
    emp_cov, np_cov = get_covariance(s, t, dt, paths)
    
    print(f"Target min(s,t): {min(s, t)}")
    print(f"Manual Covariance: {emp_cov:.4f}")
    print(f"NumPy Covariance: {np_cov:.4f}")
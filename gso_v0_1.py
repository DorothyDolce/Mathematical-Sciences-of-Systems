import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
import warnings
import time

# --- Phase 1: Benchmark Environment (変更なし) ---

def rosenbrock(x: np.ndarray) -> float:
    x0 = x[0]
    x1 = x[1]
    return 100 * (x1 - x0**2)**2 + (1 - x0)**2

def rastrigin(x: np.ndarray) -> float:
    n = len(x)
    sum_val = np.sum(x**2 - 10 * np.cos(2 * np.pi * x))
    return 10 * n + sum_val

def plot_splat(ax, m: np.ndarray, C: np.ndarray, color='red', std_devs=2):
    if C.ndim == 1: # Diagonal covariance
        C = np.diag(C)
    try:
        eigvals, eigvecs = np.linalg.eigh(C)
    except np.linalg.LinAlgError:
        ax.plot(m[0], m[1], 'x', color=color, markersize=10)
        return
    angle = np.degrees(np.arctan2(*eigvecs[:, 0][::-1]))
    width, height = 2 * std_devs * np.sqrt(np.maximum(eigvals, 1e-9))
    ell = Ellipse(xy=m, width=width, height=height, angle=angle,
                  edgecolor=color, fc='None', lw=2, ls='--')
    ax.add_patch(ell)
    ax.plot(m[0], m[1], '+', color=color, markersize=8)

def plot_landscape(func, bounds_x, bounds_y, title, gso_state=None, resolution=100):
    plt.figure(figsize=(10, 8))
    ax = plt.gca()
    x = np.linspace(bounds_x[0], bounds_x[1], resolution)
    y = np.linspace(bounds_y[0], bounds_y[1], resolution)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                Z[i, j] = func(np.array([X[i, j], Y[i, j]]))
    
    if func.__name__ == 'rosenbrock':
        levels = np.logspace(np.log10(np.maximum(Z.min(), 0.01)), np.log10(Z.max()), 30)
        cs = ax.contourf(X, Y, Z, levels=levels, cmap='viridis', norm='log')
    else:
        levels = np.linspace(Z.min(), Z.max(), 30)
        cs = ax.contourf(X, Y, Z, levels=levels, cmap='viridis')
    plt.colorbar(cs, label='f(x) value')

    if func.__name__ == 'rosenbrock': opt_coords = (1.0, 1.0)
    elif func.__name__ == 'rastrigin': opt_coords = (0.0, 0.0)
    else: opt_coords = None
    if opt_coords:
        ax.plot(opt_coords[0], opt_coords[1], 'r*', markersize=15, 
                markeredgecolor='white', label='Global Optimum')
    if gso_state:
        colors = plt.cm.jet(np.linspace(0, 1, len(gso_state)))
        for i, (m, C) in enumerate(gso_state):
            plot_splat(ax, m, C, color=colors[i])
    ax.set_title(title, fontsize=16)
    ax.set_xlabel('$x_0$', fontsize=12)
    ax.set_ylabel('$x_1$', fontsize=12)
    ax.legend()
    ax.set_xlim(bounds_x)
    ax.set_ylim(bounds_y)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.pause(0.1)
    plt.show(block=False)

# --- Phase 2: GSO v0.1 Implementation (With Bug Fix) ---

class NESEngine:
    """ A single 'Splat' optimizer (v0.1: Diagonal Covariance) """
    def __init__(self, d: int, m_init: np.ndarray, sigma_init: np.ndarray):
        self.d = d
        self.m = m_init.copy()
        self.sigma = sigma_init.copy()
        self.eta_m = 1.0  # Learning rate for mean
        self.eta_sigma = 0.1 # Learning rate for sigma

    def sample(self, lambda_: int) -> (np.ndarray, np.ndarray):
        """ Sample `lambda_` points """
        z = np.random.randn(lambda_, self.d)
        samples = self.m + self.sigma * z
        return samples, z

    def _calculate_weights(self, f_values: np.ndarray) -> np.ndarray:
        """
        Calculate fitness-shaping weights based on ranking.
        This is for MINIMIZATION.
        """
        lambda_ = len(f_values)
        ranks = f_values.argsort()
        
        # --- 🔴 BUG FIX 🔴 ---
        # We want high utility for low f(x) (best rank).
        # We want low utility for high f(x) (worst rank).
        # Original (Buggy): utilities = np.linspace(-0.5, 0.5, lambda_)
        # Fixed:
        utilities = np.linspace(0.5, -0.5, lambda_) # Best utility first
        # ---------------------

        weights = np.zeros(lambda_)
        weights[ranks] = utilities # Assign best utility to best rank
        
        # Normalize weights
        weights_sum = np.sum(np.abs(weights))
        if weights_sum > 1e-9: # Avoid division by zero
            weights /= weights_sum
        return weights

    def update(self, samples: np.ndarray, f_values: np.ndarray, z_samples: np.ndarray):
        """ Update m and sigma based on the performance of the samples """
        if len(samples) == 0:
            return

        weights = self._calculate_weights(f_values)
        
        # 1. Update mean (move towards better samples)
        # grad_m = sum(w_i * z_i)
        grad_m = np.sum(weights[:, np.newaxis] * z_samples, axis=0)
        self.m = self.m + self.eta_m * self.sigma * grad_m # Use sigma as step size

        # 2. Update sigma (adapt step size)
        # grad_sigma = sum(w_i * (z_i^2 - 1))
        grad_sigma = np.sum(weights[:, np.newaxis] * (z_samples**2 - 1), axis=0)
        self.sigma = self.sigma * np.exp(0.5 * self.eta_sigma * grad_sigma)
        
        # Clamp sigma to avoid collapse or explosion
        self.sigma = np.clip(self.sigma, 1e-6, 10.0)

    def get_state(self) -> (np.ndarray, np.ndarray):
        """ Return the current state (mean and diagonal covariance) """
        return self.m, self.sigma**2


class GSOManager:
    """ GSO v0.1 Manager """
    def __init__(self, k: int, d: int, func, bounds: tuple, lambda_total: int = 100):
        self.k = k
        self.d = d
        self.func = func
        self.bounds_min = bounds[0]
        self.bounds_max = bounds[1]
        self.lambda_total = lambda_total
        self.lambda_per_splat = max(4, lambda_total // k)
        
        kernel = 1.0 * Matern(length_scale=1.0, nu=2.5)
        self.gpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True)
        
        self.all_samples = np.empty((0, self.d))
        self.all_fvalues = np.empty((0,))

        self.splats = []
        for _ in range(k):
            m_init = np.random.uniform(self.bounds_min, self.bounds_max, self.d)
            sigma_init = np.full(self.d, (self.bounds_max - self.bounds_min) / 4.0)
            self.splats.append(NESEngine(self.d, m_init, sigma_init))
            
        self.best_f = np.inf
        self.best_x = None

    def run_optimization(self, n_generations: int, plot_every: int = 10):
        print(f"--- Starting GSO v0.1 (Fixed) ---")
        print(f"Problem: {self.func.__name__}")
        print(f"Splats (k): {self.k}, Total Samples/Gen: {self.lambda_total}")
        
        plt.ion()
        
        for gen in range(n_generations):
            gen_start_time = time.time()
            
            all_new_samples = np.empty((0, self.d))
            all_new_z = np.empty((0, self.d))
            splat_indices = []
            
            # 1. Sample
            for i, splat in enumerate(self.splats):
                samples, z = splat.sample(self.lambda_per_splat)
                # Clip samples to bounds
                samples = np.clip(samples, self.bounds_min, self.bounds_max)
                all_new_samples = np.vstack([all_new_samples, samples])
                all_new_z = np.vstack([all_new_z, z])
                splat_indices.extend([i] * self.lambda_per_splat)

            # 2. Evaluate
            all_new_fvalues = np.array([self.func(s) for s in all_new_samples])
            
            min_f_gen = np.min(all_new_fvalues)
            if min_f_gen < self.best_f:
                self.best_f = min_f_gen
                self.best_x = all_new_samples[np.argmin(all_new_fvalues)]

            # 3. Update GPR Map
            self.all_samples = np.vstack([self.all_samples, all_new_samples])
            self.all_fvalues = np.concatenate([self.all_fvalues, all_new_fvalues])
            
            try:
                max_gpr_points = 500
                if len(self.all_fvalues) > max_gpr_points:
                    indices = np.random.choice(len(self.all_fvalues), max_gpr_points, replace=False)
                    X_fit = self.all_samples[indices]
                    y_fit = self.all_fvalues[indices]
                else:
                    X_fit = self.all_samples
                    y_fit = self.all_fvalues
                
                # Suppress GPR warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.gpr.fit(X_fit, y_fit)
            except Exception as e:
                print(f"Warning: GPR fit failed. {e}")

            # 4. Update Splats
            for i, splat in enumerate(self.splats):
                mask = (np.array(splat_indices) == i)
                if np.sum(mask) == 0: continue # Skip if no samples
                
                my_samples = all_new_samples[mask]
                my_fvalues = all_new_fvalues[mask]
                my_z = all_new_z[mask]
                
                splat.update(my_samples, my_fvalues, my_z)
            
            gen_time = time.time() - gen_start_time
            
            # 5. Log & Visualize
            if gen % plot_every == 0 or gen == n_generations - 1:
                print(f"--- Gen {gen}/{n_generations} --- Time: {gen_time:.2f}s ---")
                print(f"Best f(x) found: {self.best_f:.6f}")
                
                current_splat_states = [s.get_state() for s in self.splats]
                
                plt.close('all')
                plot_landscape(
                    self.func,
                    (self.bounds_min, self.bounds_max),
                    (self.bounds_min, self.bounds_max),
                    f"GSO v0.1 (Fixed) on {self.func.__name__} (Gen {gen})",
                    gso_state=current_splat_states
                )
        
        plt.ioff()
        print("--- GSO v0.1 Optimization Finished ---")
        print(f"Final Best f(x): {self.best_f}")
        print(f"Final Best x: {self.best_x}")
        print("Showing final plot. Close the plot window to exit.")
        plt.show() # Show the final plot, and block until closed


# --- Main execution block ---
if __name__ == "__main__":
    
    # --- Configuration ---
    N_GENERATIONS = 100
    K_SPLATS = 5
    LAMBDA_TOTAL = 100
    PLOT_EVERY_N_GENS = 10
    
    BENCHMARK_FUNC = rastrigin
    BOUNDS = (-5.12, 5.12)
    
    # --- Run ---
    gso_manager = GSOManager(
        k=K_SPLATS,
        d=2,
        func=BENCHMARK_FUNC,
        bounds=BOUNDS,
        lambda_total=LAMBDA_TOTAL
    )
    
    gso_manager.run_optimization(
        n_generations=N_GENERATIONS,
        plot_every=PLOT_EVERY_N_GENS
    )
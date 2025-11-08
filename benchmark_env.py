import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms
import warnings

# --- Step 1: Benchmark Functions ---

def rosenbrock(x: np.ndarray) -> float:
    """
    2D Rosenbrock function (Banana function).
    Minimum f(1, 1) = 0.
    
    """
    x0 = x[0]
    x1 = x[1]
    return 100 * (x1 - x0**2)**2 + (1 - x0)**2

def rastrigin(x: np.ndarray) -> float:
    """
    Rastrigin function (multi-modal).
    Global minimum f(0, 0, ...) = 0.
    
    """
    n = len(x)
    sum_val = np.sum(x**2 - 10 * np.cos(2 * np.pi * x))
    return 10 * n + sum_val

# --- Step 3: Splat Plotting Helper ---

def plot_splat(ax, m: np.ndarray, C: np.ndarray, color='red', std_devs=2):
    """
    Plots a 2D Gaussian distribution as an ellipse (splat) on a given axis.
    
    m: (2,) array - mean vector (center of the ellipse)
    C: (2, 2) array - covariance matrix (shape and rotation of the ellipse)
    """
    try:
        # Use eigenvalue decomposition to find ellipse properties
        eigvals, eigvecs = np.linalg.eigh(C)
    except np.linalg.LinAlgError:
        print(f"Warning: Covariance matrix {C} is singular, cannot plot ellipse.")
        ax.plot(m[0], m[1], 'x', color=color, markersize=10)
        return

    # Get angle of the first eigenvector
    angle = np.degrees(np.arctan2(*eigvecs[:, 0][::-1]))

    # Get ellipse width and height from eigenvalues (scaled by std_devs)
    # Eigenvalues are variance, so sqrt gives std dev
    width, height = 2 * std_devs * np.sqrt(eigvals)
    
    # Create the ellipse
    ell = Ellipse(xy=m, width=width, height=height, angle=angle,
                  edgecolor=color, fc='None', lw=2, ls='--')
    
    ax.add_patch(ell)
    # Plot the mean (center) as a cross
    ax.plot(m[0], m[1], '+', color=color, markersize=8)

# --- Step 2: Visualization Harness ---

def plot_landscape(func, 
                   bounds_x: tuple, 
                   bounds_y: tuple, 
                   title: str = "", 
                   gso_state: list = None,
                   resolution: int = 150):
    """
    Plots the 2D landscape of a benchmark function and overlays the GSO state.
    
    func: The benchmark function to plot (e.g., rosenbrock)
    bounds_x, bounds_y: Tuples (min, max) for the plot range
    gso_state: A list of tuples, where each tuple is (m, C) for a splat.
               e.g., [(m1, C1), (m2, C2), ...]
    resolution: Number of points on each axis for the contour plot
    """
    print(f"Generating plot for: {title}")
    plt.figure(figsize=(10, 8))
    ax = plt.gca()
    
    # 1. Create the grid
    x = np.linspace(bounds_x[0], bounds_x[1], resolution)
    y = np.linspace(bounds_y[0], bounds_y[1], resolution)
    X, Y = np.meshgrid(x, y)
    
    # 2. Evaluate the function on the grid
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            # Suppress runtime warnings (e.g., overflow) from difficult functions
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                Z[i, j] = func(np.array([X[i, j], Y[i, j]]))
                
    # 3. Plot the contour
    # Use log scale for Rosenbrock to better visualize the narrow valley
    if func.__name__ == 'rosenbrock':
        levels = np.logspace(np.log10(np.maximum(Z.min(), 0.01)), np.log10(Z.max()), 30)
        cs = ax.contourf(X, Y, Z, levels=levels, cmap='viridis', norm='log')
    else:
        levels = np.linspace(Z.min(), Z.max(), 30)
        cs = ax.contourf(X, Y, Z, levels=levels, cmap='viridis')
        
    plt.colorbar(cs, label='f(x) value')

    # 4. Plot the global optimum for reference
    if func.__name__ == 'rosenbrock':
        opt_coords = (1.0, 1.0)
    elif func.__name__ == 'rastrigin':
        opt_coords = (0.0, 0.0)
    else:
        opt_coords = None
            
    if opt_coords:
        ax.plot(opt_coords[0], opt_coords[1], 'r*', markersize=15, 
                markeredgecolor='white', label='Global Optimum')

    # 5. Plot the GSO state (the "Splats")
    if gso_state:
        print(f"Plotting {len(gso_state)} splats...")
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
    plt.show()

# --- Example Usage (Main execution block) ---
if __name__ == "__main__":
    
    print("--- Phase 1: Benchmark Environment Test ---")

    # --- Rosenbrock Test ---
    # 
    rosen_bounds = (-2.0, 2.0)
    test_point_r = np.array([1.0, 1.0])
    print(f"Rosenbrock at optimum {test_point_r}: {rosenbrock(test_point_r)}") # Should be 0.0
    
    # Create a sample GSO state for demonstration
    # (m1, C1): A splat far away
    # (m2, C2): A splat correctly oriented in the valley
    m1 = np.array([-1.0, 1.0])
    C1 = np.array([[0.2, 0.0], [0.0, 0.2]]) # Standard circle
    
    m2 = np.array([0.9, 0.8])
    C2 = np.array([[0.1, 0.09], [0.09, 0.1]]) # Rotated ellipse
    
    sample_gso_state_r = [(m1, C1), (m2, C2)]
    
    plot_landscape(
        rosenbrock, 
        rosen_bounds, 
        rosen_bounds, 
        "2D Rosenbrock Function ('Banana')",
        gso_state=sample_gso_state_r
    )

    # --- Rastrigin Test ---
    # 
    rastrigin_bounds = (-5.12, 5.12)
    test_point_g = np.array([0.0, 0.0])
    print(f"\nRastrigin at optimum {test_point_g}: {rastrigin(test_point_g)}") # Should be 0.0

    # Create a sample GSO state for demonstration
    # Three splats heading for different local minima
    m_g1 = np.array([-3.0, 2.0])
    C_g1 = np.array([[0.3, 0.0], [0.0, 0.3]]) 
    
    m_g2 = np.array([1.0, -4.0])
    C_g2 = np.array([[0.2, 0.1], [0.1, 0.2]])
    
    m_g3 = np.array([-0.1, -0.1]) # Near global optimum
    C_g3 = np.array([[0.1, 0.0], [0.0, 0.1]])
    
    sample_gso_state_g = [(m_g1, C_g1), (m_g2, C_g2), (m_g3, C_g3)]

    plot_landscape(
        rastrigin, 
        rastrigin_bounds, 
        rastrigin_bounds, 
        "2D Rastrigin Function (Multi-modal)",
        gso_state=sample_gso_state_g
    )
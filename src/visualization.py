import numpy as np
import matplotlib.pyplot as plt

def plot_speedup():
    """
    Plots Classical O(N^3) vs Quantum O(log N) complexities
    to illustrate the exponential advantage.
    """
    N = np.logspace(1, 4, 50) # From 10 to 10,000 features
    
    # Classical SVD complexity ~ N^3 (for NxN matrix)
    # Scaling for visualization (normalized at N=10)
    y_classical = N**3
    y_classical = y_classical / y_classical[0] 
    
    # Quantum QSVT complexity ~ polylog(N) ~ (log N)^3 roughly
    y_quantum = (np.log2(N))**3
    y_quantum = y_quantum / y_quantum[0]
    
    plt.figure(figsize=(10, 6))
    plt.plot(N, y_classical, label='Classical SVD ($O(N^3)$)', color='#FF4B4B', linewidth=2.5)
    plt.plot(N, y_quantum, label='Quantum QSVT ($O(\log^k N)$)', color='#4BFF4B', linewidth=2.5)
    
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Dimension N (Features)', fontsize=12)
    plt.ylabel('Relative Computational Cost', fontsize=12)
    plt.title('Exponential Speedup: Classical vs Quantum Classifier', fontsize=14)
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend(fontsize=12)
    
    plt.tight_layout()
    plt.savefig('speedup_plot.png', dpi=300)
    plt.close()
    return 'speedup_plot.png'

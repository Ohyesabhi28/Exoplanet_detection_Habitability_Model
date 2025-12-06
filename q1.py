import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

def estimateDensity(data, method, parameters):
   
    data = np.asarray(data)

    if method == 'histogram':
        bins = parameters.get('bins', 10)
        density, edges = np.histogram(data, bins=bins, density=True)
        centers = 0.5 * (edges[1:] + edges[:-1])

        # Plotting
        plt.bar(centers, density, width=np.diff(edges), edgecolor='black', alpha=0.7)
        plt.title('Histogram Density Estimation')
        plt.xlabel('Data')
        plt.ylabel('Density')

    elif method == 'kde':
        bandwidth = parameters.get('bandwidth', None)
        kde = gaussian_kde(data, bw_method=bandwidth)
        x = np.linspace(min(data), max(data), 1000)
        y = kde(x)

        # Plotting
        plt.plot(x, y, label='KDE')
        plt.title('Kernel Density Estimation')
        plt.xlabel('Data')
        plt.ylabel('Density')
        plt.grid(True)

    else:
        raise ValueError(f"Unknown method: {method}")

    plt.show()


data = np.random.normal(0, 1, 1000)
estimateDensity(data, 'histogram', {'bins': 20})
estimateDensity(data, 'kde', {'bandwidth': 0.5})


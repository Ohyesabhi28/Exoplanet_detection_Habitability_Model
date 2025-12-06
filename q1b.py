import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

def parzen_density_estimate(data, h=3, x_range=(0, 15), num_points=200):
    data = np.asarray(data)
    x = np.linspace(x_range[0], x_range[1], num_points)
    n = len(data)
    density = np.zeros_like(x)
    for xi in data:
        density += norm.pdf(x, loc=xi, scale=h)
    density /= n

    plt.plot(x, density, label=f'Parzen Estimate (h={h})', color='blue')
    plt.title('Parzen Window Density Estimation (Gaussian Kernel)')
    plt.xlabel('x')
    plt.ylabel('Estimated Density')
    plt.grid(True)
    plt.legend()
    plt.show()

data = [2, 3, 5, 8, 10, 11, 12]
parzen_density_estimate(data, h=3)

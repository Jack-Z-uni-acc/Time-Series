import numpy as np
import matplotlib.pyplot as plt

nu = 4
sigma2 = 1
omega = 0.5
phi = 0.8
kappa = 1

def step(mu, xi):

	y = mu + xi
	v = xi
	u = v / (1 + v**2 / (nu * sigma2))
	mu = omega + phi * mu + kappa * u

	return y, u, v, mu

nsteps = 400
mu = 1

ys = []
us = []
vs = []
mus = []
xis = []

for _ in range(nsteps):

	xi = np.random.standard_t(nu) * np.sqrt(sigma2)
	y, u, v, mu = step(mu, xi)

	xis.append(xi)
	ys.append(y)
	us.append(u)
	vs.append(v)
	mus.append(mu)

t_axis = range(nsteps)

plt.plot(t_axis, xis, label='xi')
plt.plot(t_axis, us, label='u')
plt.legend()
plt.show()
import jax.numpy as jnp
import jax
import numpy as np
import matplotlib.pyplot as plt

class AR1:

	def __init__(self, mu0, omega=0.5, sigma2=1, nu=4, phi=0.8, kappa=1):

		self.mu = mu0

		self.u = self.v = self.y = None

		self.omega = omega
		self.sigma2 = sigma2
		self.nu = nu
		self.phi = phi
		self.kappa = kappa

	def observe(self, key):

		xi = jax.random.t(key, self.nu) * jnp.sqrt(self.sigma2)
		self.y = self.mu + xi

		return xi

	def innovate(self):

		if self.y is None:
			 raise ValueError('Run observe before innovate.')

		self.v = self.y - self.mu
		self.u = self.v / (1 + self.v**2 / (self.nu * self.sigma2))

	def update(self):

		if (self.u is None) or (self.v is None) or (self.y is None):
			raise ValueError('Run observe and innovate before update.')

		self.mu = self.omega + self.phi * self.mu + self.kappa * self.u

def run_process(process, nsteps=400, seed=422):

	key1 = jax.random.key(seed)
	keylist = jax.random.split(key1, num=nsteps)
	t_axis = range(nsteps)
	process.observe(key1)

	def step(mu, key):

		process.mu = mu
		process.innovate()
		process.update()
		xi = process.observe(key)
		mu = process.mu

		return mu, (xi, process.mu, process.y, process.u, process.v)

	_, timeseries = jax.lax.scan(step, 1, keylist)

	return timeseries, t_axis

process = AR1(1)

(xis, mus, ys, us, vs), t_axis = run_process(process)

plt.plot(t_axis, xis, label='xi')
plt.plot(t_axis, ys, label='y')
plt.legend()
plt.show()










































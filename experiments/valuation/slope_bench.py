"""CPU/GPU benchmark. Synchronize all outputs and report XLA temporary bytes."""

import argparse
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml

from experiments.valuation import slope


def inputs(batch, features, outputs, loss):
  rng = np.random.default_rng(2027)
  x = rng.integers(-3, 4, size=(batch, features))
  shape = (features, outputs)
  w = pml.array(rng.integers(-4, 5, shape), p=3,
                log_radius=rng.choice([0., -.5, -1.], shape))
  y_shape = (batch,) if loss == 'ce' else (batch, outputs)
  y = rng.integers(outputs, size=y_shape)
  return jax.block_until_ready((w, jnp.asarray(x), jnp.asarray(y)))


def measure(fn, data, repeats):
  start = perf_counter()
  compiled = jax.jit(fn).lower(*data).compile()
  compile_time = perf_counter() - start
  result = jax.block_until_ready(compiled(*data))
  samples = []
  for _ in range(repeats):
    start = perf_counter()
    jax.block_until_ready(compiled(*data))
    samples.append(perf_counter() - start)
  memory = compiled.memory_analysis()
  temp = memory.temp_size_in_bytes if memory is not None else -1
  return result, compile_time, np.median(samples) * 1000, temp


def run(shape, loss, compare, repeats):
  data = inputs(*shape, loss)

  def objective(w, x, y):
    if loss == 'ce':
      return pml.losses.softmax_cross_entropy(x @ w, y).mean()
    return pml.losses.direct_loss(x @ w, y).mean()

  def affine(w, x, y):
    return slope.affine_slopes(w, x, y, loss=loss)

  def integer(w, x, y):
    return slope.affine_slopes(w, x, y, loss=loss, integer_centers=True)

  variants = [('affine', affine), ('integer', integer)]
  if compare:
    variants.append(('jvp', pml.value_and_grad(objective)))
  values = []
  for name, fn in variants:
    (value, slopes), seconds, ms, temp = measure(fn, data, repeats)
    values.append(slopes.values)
    print(loss, *shape, name, f'{seconds:.3f}', f'{ms:.4f}', temp,
          f'{value:.6f}', flush=True)
  for v in values[1:]:
    np.testing.assert_allclose(values[0], v, rtol=2e-5, atol=2e-6)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--loss', choices=['ce', 'direct'], default='direct')
  parser.add_argument('--repeats', type=int, default=15)
  args = parser.parse_args()
  print(jax.devices()[0], jax.__version__)
  print('loss B d m path compile_s warm_ms temp_bytes value')
  for dimensions in [(16, 8, 4), (32, 16, 8), (64, 128, 32), (64, 512, 64)]:
    run(dimensions, args.loss, dimensions[1] <= 16, args.repeats)

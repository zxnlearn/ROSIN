from typing import Any, Callable, List, Mapping, MutableMapping, Optional, Text, Tuple
from flax import linen as nn
import jax.numpy as jnp
import gin
import jax
@gin.configurable
class SDFNet(nn.Module):
  """A SDF Net."""
  d_out: int = 257
  d_in: int = 3
  d_hidden: int = 256
  n_layers: int = 8
  skip_in: Tuple[int]= (4,)
  multires : int = 12
  bias: float= 0.5
  geometric_init: bool = True
  weight_norm: bool = True
  inside_outside: bool = False

  def setup(self):
      dims = [self.d_in] + [self.d_hidden for _ in range(self.n_layers)] + [self.d_out]

      self.embed_fn_fine = None

      # if self.multires > 0:
      #     embed_fn, input_ch = get_embedder(self.multires, input_dims=d_in)
      #     self.embed_fn_fine = embed_fn
      #     dims[0] = input_ch

      self.num_layers = len(dims)
      # self.skip_in = self.skip_in
      # self.scale = self.scale

      for l in range(0, self.num_layers - 1):
          if l + 1 in self.skip_in:
              out_dim = dims[l + 1] - dims[0]
          else:
              out_dim = dims[l + 1]

          lin = nn.Linear(dims[l], out_dim)

          if self.geometric_init:
              if l == self.num_layers - 2:
                  if not self.inside_outside:
                      nn.init.normal_(lin.weight, mean=jnp.sqrt(jnp.pi) / jnp.sqrt(dims[l]), std=0.0001)
                      nn.init.constant_(lin.bias, -self.bias)
                  else:
                      nn.init.normal_(lin.weight, mean=-jnp.sqrt(jnp.pi) / jnp.sqrt(dims[l]), std=0.0001)
                      nn.init.constant_(lin.bias, self.bias)
              elif self.multires > 0 and l == 0:
                  nn.init.constant_(lin.bias, 0.0)
                  nn.init.constant_(lin.weight[:, 3:], 0.0)
                  nn.init.normal_(lin.weight[:, :3], 0.0, jnp.sqrt(2) / jnp.sqrt(out_dim))
              elif self.multires > 0 and l in self.skip_in:
                  nn.init.constant_(lin.bias, 0.0)
                  nn.init.normal_(lin.weight, 0.0, jnp.sqrt(2) / jnp.sqrt(out_dim))
                  nn.init.constant_(lin.weight[:, -(dims[0] - 3):], 0.0)
              else:
                  nn.init.constant_(lin.bias, 0.0)
                  nn.init.normal_(lin.weight, 0.0, jnp.sqrt(2) / jnp.sqrt(out_dim))

          if self.weight_norm:
              lin = nn.utils.weight_norm(lin)

          setattr(self, "lin" + str(l), lin)

      self.activation = nn.Softplus(beta=100)

  @nn.compact
  def __call__(self,
               inputs
               ):

      # inputs = inputs * self.scale
      # if self.embed_fn_fine is not None:
      #     inputs = self.embed_fn_fine(inputs)

      x = inputs
      for l in range(0, self.num_layers - 1):
          lin = getattr(self, "lin" + str(l))

          if l in self.skip_in:
              x = jnp.concatenate([x, inputs], 1) / jnp.sqrt(2)

          x = lin(x)

          if l < self.num_layers - 2:
              x = self.activation(x)
      return x[:, :1] , x[:, 1:]







  # def gradient(self, x):
  #     x.requires_grad_(True)
  #     y = self.sdf(x)
  #     d_output = torch.ones_like(y, requires_grad=False, device=y.device)
  #     gradients = torch.autograd.grad(
  #         outputs=y,
  #         inputs=x,
  #         grad_outputs=d_output,
  #         create_graph=True,
  #         retain_graph=True,
  #         only_inputs=True)[0]
  #     return gradients.unsqueeze(1)



class SingleVarianceNetwork(nn.Module):
    def setup(self, init_val=0.3):
        self.init_val = init_val
        # self.register_parameter('variance', nn.Parameter(torch.tensor(init_val)))

    @nn.compact
    def __call__(self, x):
        variance=self.param('variance', nn.initializers.constant(self.init_val), (1,), jnp.float32)
        return jnp.ones([len(x), 1]) * jnp.exp(variance * 10.0)







class LaplaceDensity(nn.Module):  # alpha * Laplace(loc=0, scale=beta).cdf(-sdf)
    def setup(self, params_init={'beta':0.1}, beta_min=0.0001):
        self.beta_min = beta_min
        self.params_init=params_init

    @nn.compact
    def __call__(self, sdf, beta=None):
        p_beta = self.param('beta', nn.initializers.constant(self.params_init['beta']), (1,), jnp.float32)
        # jax.debug.print("{}",p_beta)
        if beta is None:
            beta = jnp.abs(p_beta) + self.beta_min

        alpha = 1 / beta
        return alpha * (0.5 + 0.5 * jnp.sign(sdf)* jnp.expm1(-jnp.abs(sdf) / beta))

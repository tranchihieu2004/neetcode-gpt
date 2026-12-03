from typing import List, Tuple
import numpy as np


class Solution:

  def batch_norm(
      self,
      x: List[List[float]],
      gamma: List[float],
      beta: List[float],
      running_mean: List[float],
      running_var: List[float],
      momentum: float,
      eps: float,
      training: bool,
  ) -> Tuple[List[List[float]], List[float], List[float]]:
    x_arr = np.asarray(x, dtype=np.float64)
    gamma_arr = np.asarray(gamma, dtype=np.float64)
    beta_arr = np.asarray(beta, dtype=np.float64)
    rm_arr = np.asarray(running_mean, dtype=np.float64)
    rv_arr = np.asarray(running_var, dtype=np.float64)

    if training:
      batch_mean = np.mean(x_arr, axis=0)
      batch_var = np.var(x_arr, axis=0)
      x_hat = (x_arr - batch_mean) / np.sqrt(batch_var + eps)

      rm_arr = (1.0 - momentum) * rm_arr + momentum * batch_mean
      rv_arr = (1.0 - momentum) * rv_arr + momentum * batch_var
    else:
      x_hat = (x_arr - rm_arr) / np.sqrt(rv_arr + eps)

    y_arr = gamma_arr * x_hat + beta_arr

    y_list = np.round(y_arr, 4).tolist()
    rm_list = np.round(rm_arr, 4).tolist()
    rv_list = np.round(rv_arr, 4).tolist()
    return y_list, rm_list, rv_list
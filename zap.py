import numpy as np
from typing import Callable, Tuple, Optional, Dict, Any
import warnings
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import multiprocessing as mp


class ZAP:
    """
    Implementation of zeroth-order adaptive perturbation (ZAP) algorithm.
    """
    def __init__(
        self,
        a: float = 0.16,
        A: float = 100,
        b: float = 0.1,
        tau: float = 0.602,
        gamma: float = 0.101,
        max_iter: int = 1000,
        tol: float = 1e-4,
        rel_tol: float = 1e-3,
        min_iter: int = 20,
        seed: Optional[int] = None,
        parallel: bool = False,
        n_workers: Optional[int] = None,
        averaging: bool = False,
        q: int = 3
    ):
        """
        Initialize ZAP optimizer.
        
        Parameters:
        -----------
        a : float
            Initial learning rate parameter
        b : float
            Initial perturbation magnitude parameter
        tau : float
            Decay rate for learning rate
        gamma : float
            Decay rate for perturbation magnitude
        max_iter : int
            Maximum number of iterations
        tol : float
            Absolute convergence tolerance for parameter and loss changes
        rel_tol : float
            Relative convergence tolerance
        min_iter : int
            Minimum number of iterations before checking convergence
        seed : int, optional
            Random seed for reproducibility
        parallel : bool
            Whether to use parallel evaluation
        n_workers : int, optional
            Number of parallel workers (defaults to 2 for parallel mode)
        averaging : bool
            Whether to use gradient averaging with multiple perturbations
        q : int
            Number of independent gradient estimates to average (only used when averaging=True)
        """
        self.a = a
        self.b = b
        self.A = A
        self.tau = tau
        self.gamma = gamma
        self.max_iter = max_iter
        self.tol = tol
        self.rel_tol = rel_tol
        self.min_iter = min_iter
        self.parallel = parallel
        self.n_workers = n_workers if n_workers is not None else (4 if parallel else 1)
        self.averaging = averaging
        self.q = q if averaging else 1
        
        if seed is not None:
            np.random.seed(seed)
            
        # optimization history
        self.history = {
            'theta': [],
            'loss': [],
            'beta_t': [],
            'alpha_t': [],
            'wall_time': [],
            'parallel_speedup': [],
            'gradient_variance': []  # track gradient estimate variance when averaging
        }
        
    def _generate_perturbation(self, dim: int) -> np.ndarray:
        """
        Generate random perturbation vector with ±1 components.
        
        Parameters:
        -----------
        dim : int
            Dimension of parameter vector
            
        Returns:
        --------
        np.ndarray
            Perturbation vector with ±1 components
        """
        return 2 * np.random.randint(0, 2, size=dim) - 1
        
    def _compute_coefficients(self, t: int) -> Tuple[float, float]:
        """
        Compute perturbation size beta_t and learning rate alpha_t for iteration t.
        
        Parameters:
        -----------
        t : int
            Current iteration number
            
        Returns:
        --------
        Tuple[float, float]
            (alpha_t, beta_t) coefficients for current iteration
        """
        alpha_t = self.a / (self.A + t + 1) ** self.tau
        beta_t = self.b / (t + 1) ** self.gamma
        return alpha_t, beta_t
    
    @staticmethod
    def _evaluate_function_at_point(args):
        """
        Helper function for parallel evaluation of loss function.
        
        Parameters:
        -----------
        args : tuple
            (loss_func, theta_point)
            
        Returns:
        --------
        float
            Function value at theta_point
        """
        loss_func, theta_point = args
        return loss_func(theta_point)
        
    def _estimate_gradient(
        self, 
        theta: np.ndarray, 
        delta: np.ndarray, 
        beta_t: float,
        loss_func: Callable[[np.ndarray], float]
    ) -> Tuple[np.ndarray, float, float, float, float]:
        """
        Estimate gradient using ZAP two-point approximation with optional averaging.
        
        Parameters:
        -----------
        theta : np.ndarray
            Current parameter vector
        delta : np.ndarray
            Perturbation vector (used as first perturbation when averaging)
        beta_t : float
            Perturbation magnitude
        loss_func : Callable
            Function to optimize (should return scalar loss)
            
        Returns:
        --------
        Tuple[np.ndarray, float, float, float, float]
            (gradient_estimate, loss_plus, loss_minus, evaluation_time, gradient_variance)
        """
        start_time = time.time()
        
        if self.averaging and self.q > 1:
            # compute multiple independent gradient estimates and average them
            gradient_estimates = []
            loss_plus_values = []
            loss_minus_values = []
            
            for j in range(self.q):
                # use provided delta for first estimate, generate new ones for others
                if j == 0:
                    current_delta = delta
                else:
                    current_delta = self._generate_perturbation(len(theta))
                
                # perturbed points
                theta_plus = theta + beta_t * current_delta
                theta_minus = theta - beta_t * current_delta
                
                if self.parallel and self.n_workers > 1:
                    # parallel evaluation using threads
                    try:
                        with ThreadPoolExecutor(max_workers=2) as executor:
                            future_plus = executor.submit(loss_func, theta_plus)
                            future_minus = executor.submit(loss_func, theta_minus)
                            
                            loss_plus = future_plus.result()
                            loss_minus = future_minus.result()
                    except Exception as e:
                        warnings.warn(f"parallel evaluation failed, falling back to sequential: {e}")
                        loss_plus = loss_func(theta_plus)
                        loss_minus = loss_func(theta_minus)
                else:
                    # sequential evaluation
                    loss_plus = loss_func(theta_plus)
                    loss_minus = loss_func(theta_minus)
                
                # gradient estimate for this perturbation
                gradient_est_j = (loss_plus - loss_minus) / (2 * beta_t) * (1.0 / current_delta)
                gradient_estimates.append(gradient_est_j)
                loss_plus_values.append(loss_plus)
                loss_minus_values.append(loss_minus)
            
            # average the gradient estimates
            gradient_est = np.mean(gradient_estimates, axis=0)
            
            # compute variance of gradient estimates for monitoring
            if len(gradient_estimates) > 1:
                gradient_variance = np.var(gradient_estimates, axis=0, ddof=1)
                gradient_variance = np.mean(gradient_variance)  # average variance across dimensions
            else:
                gradient_variance = 0.0
            
            # use first perturbation's function values for backward compatibility
            loss_plus = loss_plus_values[0]
            loss_minus = loss_minus_values[0]
            
        else:
            # standard single gradient estimate
            theta_plus = theta + beta_t * delta
            theta_minus = theta - beta_t * delta
            
            if self.parallel and self.n_workers > 1:
                # parallel evaluation using threads (better for shared memory access)
                try:
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        # submit both function evaluations
                        future_plus = executor.submit(loss_func, theta_plus)
                        future_minus = executor.submit(loss_func, theta_minus)
                        
                        # collect results
                        loss_plus = future_plus.result()
                        loss_minus = future_minus.result()
                        
                except Exception as e:
                    warnings.warn(f"parallel evaluation failed, falling back to sequential: {e}")
                    # fallback to sequential evaluation
                    loss_plus = loss_func(theta_plus)
                    loss_minus = loss_func(theta_minus)
            else:
                # sequential evaluation
                loss_plus = loss_func(theta_plus)
                loss_minus = loss_func(theta_minus)
            
            # gradient estimate using component-wise division
            gradient_est = (loss_plus - loss_minus) / (2 * beta_t) * (1.0 / delta)
            gradient_variance = 0.0  # no variance for single estimate
        
        evaluation_time = time.time() - start_time
        
        return gradient_est, loss_plus, loss_minus, evaluation_time, gradient_variance
        
    def optimize(
        self, 
        loss_func: Callable[[np.ndarray], float],
        theta_init: np.ndarray,
        verbose: bool = False
    ) -> Dict[str, Any]:
        """
        Optimize function using ZAP algorithm.
        
        Parameters:
        -----------
        loss_func : Callable
            Function to minimize (should return scalar loss)
        theta_init : np.ndarray
            Initial parameter vector
        verbose : bool
            Whether to print optimization progress
            
        Returns:
        --------
        Dict[str, Any]
            Optimization results containing:
            - 'theta': optimized parameters
            - 'loss': final loss value
            - 'iterations': number of iterations
            - 'converged': whether optimization converged
            - 'history': optimization history
        """
        theta = theta_init.copy()
        dim = len(theta)
        
        # clear history
        self.history = {'theta': [], 'loss': [], 'beta_t': [], 'alpha_t': [], 'wall_time': [], 'parallel_speedup': [], 'gradient_variance': []}
        
        # initial loss evaluation
        start_time = time.time()
        current_loss = loss_func(theta)
        self.history['theta'].append(theta.copy())
        self.history['loss'].append(current_loss)
        self.history['wall_time'].append(time.time() - start_time)
        
        if verbose:
            print(f"initial loss: {current_loss:.6f}")
            
        converged = False
        
        for t in range(self.max_iter):
            # compute coefficients for this iteration
            alpha_t, beta_t = self._compute_coefficients(t)
            self.history['alpha_t'].append(alpha_t)
            self.history['beta_t'].append(beta_t)
            
            # generate perturbation
            delta = self._generate_perturbation(dim)
            
            # estimate gradient
            try:
                gradient_est, loss_plus, loss_minus, eval_time, grad_var = self._estimate_gradient(
                    theta, delta, beta_t, loss_func
                )
                self.history['wall_time'].append(eval_time)
                self.history['gradient_variance'].append(grad_var)
            except Exception as e:
                warnings.warn(f"gradient estimation failed at iteration {t}: {e}")
                break
                
            # update parameters
            theta_new = theta - alpha_t * gradient_est
            
            # evaluate new loss
            try:
                new_loss = loss_func(theta_new)
            except Exception as e:
                warnings.warn(f"loss evaluation failed at iteration {t}: {e}")
                break
                
            # store history
            self.history['theta'].append(theta_new.copy())
            self.history['loss'].append(new_loss)
            
            # check convergence (only after minimum iterations)
            if t >= self.min_iter:
                theta_change = np.linalg.norm(theta_new - theta)
                loss_change = abs(new_loss - current_loss)
                
                # compute relative changes for better scale invariance
                theta_norm = np.linalg.norm(theta)
                theta_rel_change = theta_change / (theta_norm + 1e-10)  # avoid division by zero
                
                loss_abs = abs(current_loss)
                loss_rel_change = loss_change / (loss_abs + 1e-10)  # avoid division by zero
                
                # check both absolute and relative convergence
                theta_converged = theta_change < self.tol or theta_rel_change < self.rel_tol
                loss_converged = loss_change < self.tol or loss_rel_change < self.rel_tol
                
                if theta_converged and loss_converged:
                    converged = True
                    if verbose:
                        print(f"converged at iteration {t+1}")
                        print(f"  theta_change: {theta_change:.2e} (rel: {theta_rel_change:.2e})")
                        print(f"  loss_change: {loss_change:.2e} (rel: {loss_rel_change:.2e})")
                    break
                    
                # additional debug info every 10 iterations when verbose
                if verbose and (t + 1) % 10 == 0:
                    print(f"  convergence check - theta_change: {theta_change:.2e} (rel: {theta_rel_change:.2e}), "
                          f"loss_change: {loss_change:.2e} (rel: {loss_rel_change:.2e})")
                    
            # update for next iteration
            theta = theta_new
            current_loss = new_loss
            
            if verbose and (t + 1) % 10 == 0:
                avg_eval_time = np.mean(self.history['wall_time'][-10:]) if len(self.history['wall_time']) >= 10 else np.mean(self.history['wall_time'])
                parallel_status = "parallel" if self.parallel else "sequential"
                print(f"iteration {t+1}: loss = {current_loss:.6f}, "
                      f"||theta|| = {np.linalg.norm(theta):.4f}, "
                      f"avg_eval_time = {avg_eval_time:.4f}s ({parallel_status})")
                      
        total_wall_time = sum(self.history['wall_time'])
        avg_eval_time = np.mean(self.history['wall_time']) if self.history['wall_time'] else 0
        
        return {
            'theta': theta,
            'loss': current_loss,
            'iterations': t + 1,
            'converged': converged,
            'history': self.history,
            'total_wall_time': total_wall_time,
            'avg_eval_time': avg_eval_time,
            'parallel_mode': self.parallel
        }
        
    def multi_restart_optimize(
        self,
        loss_func: Callable[[np.ndarray], float],
        theta_init: np.ndarray,
        n_restarts: int = 5,
        init_noise_scale: float = 0.1,
        verbose: bool = False
    ) -> Dict[str, Any]:
        """
        Optimize using multiple random restarts to handle non-convexity.
        
        Parameters:
        -----------
        loss_func : Callable
            Function to minimize
        theta_init : np.ndarray
            Initial parameter vector (used as base for restarts)
        n_restarts : int
            Number of random restarts
        init_noise_scale : float
            Scale of random noise added to initial parameters
        verbose : bool
            Whether to print progress
            
        Returns:
        --------
        Dict[str, Any]
            Best optimization result across all restarts
        """
        best_result = None
        best_loss = float('inf')
        
        for i in range(n_restarts):
            # add random noise to initial parameters
            if i == 0:
                # first restart uses original initialization
                theta_start = theta_init.copy()
            else:
                # subsequent restarts add gaussian noise
                noise = np.random.normal(0, init_noise_scale, size=theta_init.shape)
                theta_start = theta_init + noise
                
            if verbose:
                print(f"\nrestart {i+1}/{n_restarts}")
                
            try:
                result = self.optimize(loss_func, theta_start, verbose=verbose)
                
                if result['loss'] < best_loss:
                    best_loss = result['loss']
                    best_result = result
                    if verbose:
                        print(f"new best loss: {best_loss:.6f}")
                        
            except Exception as e:
                if verbose:
                    print(f"restart {i+1} failed: {e}")
                continue
                
        return best_result

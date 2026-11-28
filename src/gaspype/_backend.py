from typing import Any, Callable
from types import ModuleType
import importlib
import numpy

_namespace_names = {'numpy': 'numpy', 'jax': 'jax.numpy', 'torch': 'torch', 'pytorch': 'torch'}


def get_backend(backend: str | ModuleType = 'numpy', device: Any = None) -> tuple[Any, Any]:
    """Get the array namespace and the device for a backend

    Args:
        backend: 'numpy', 'jax', 'torch' or the module of a NumPy compatible
            array library (e.g. jax.numpy)
        device: Optional device for the JAX or PyTorch backend: A device of
            the backend or a string like 'cpu', 'gpu' or 'gpu:1'. For PyTorch
            'gpu' is an alias for 'cuda', other PyTorch device strings
            like 'cuda:1' or 'mps' are passed to torch.device.

    Returns:
        Tuple of array namespace and device
    """
    if isinstance(backend, str):
        namespace: Any = importlib.import_module(_namespace_names.get(backend, backend))
    else:
        namespace = backend

    if device is not None:
        if is_jax(namespace):
            if isinstance(device, str):
                import jax
                kind, _, index = device.partition(':')
                device = jax.devices(kind)[int(index or 0)]
        elif is_torch(namespace):
            if isinstance(device, str) and device.partition(':')[0] == 'gpu':
                device = 'cuda' + device[3:]
            device = namespace.device(device)
        else:
            raise ValueError('A device can only be selected for the JAX or PyTorch backend')

    return namespace, device


def is_jax(namespace: Any) -> bool:
    """Check if the array namespace is jax.numpy"""
    return bool(namespace.__name__ == 'jax.numpy')


def is_torch(namespace: Any) -> bool:
    """Check if the array namespace is torch"""
    return bool(namespace.__name__ == 'torch')


def as_float_array(a: Any, namespace: Any, device: Any = None) -> Any:
    """Convert a scalar, list or array to a floating point array

    Args:
        a: Scalar, list or array
        namespace: Array namespace of the returned array
        device: Device of the returned array or None for
            keeping the device or using the default device

    Returns:
        Array of the namespace
    """
    if is_torch(namespace):
        return _as_float_tensor(a, namespace, device)

    arr = namespace.asarray(a)
    if device is not None:
        import jax
        arr = jax.device_put(arr, device)
    return arr if arr.dtype.kind == 'f' else arr.astype(float)


def _as_float_tensor(a: Any, torch: Any, device: Any) -> Any:
    """Variant of as_float_array for PyTorch: All values are converted to
    float64, since the data of the species systems is float64 and the
    default dtype of PyTorch (float32) would silently reduce the precision.
    The conversion is differentiable, gradients of float32 tensors are kept."""
    if isinstance(a, torch.Tensor):
        return a.to(dtype=torch.float64, device=device)
    return torch.asarray(a, dtype=torch.float64, device=device)


def as_index_array(a: Any, namespace: Any) -> Any:
    """Convert an array with integral values to an integer array for indexing"""
    if is_torch(namespace):
        return a.to(namespace.int64)
    return a.astype(int)


def take_rows(a: Any, indices: Any, namespace: Any) -> Any:
    """Select rows (first axis) of an array by an integer array of indices

    Returns:
        Array with shape indices.shape + a.shape[1:]
    """
    if is_torch(namespace):
        # Advanced indexing by tensors is not supported by torch.compile
        # and vmap of grad, index_select is supported by both
        return namespace.index_select(a, 0, indices.reshape(-1)).reshape(indices.shape + a.shape[1:])
    return namespace.take(a, indices, axis=0)


def to_numpy(a: Any) -> Any:
    """Convert an array of any backend to a NumPy array"""
    if hasattr(a, 'detach'):
        # PyTorch tensors can be on a GPU and part of a computational graph
        a = a.detach().cpu()
    return numpy.asarray(a)


def iterate(step: Callable[[Any], tuple[Any, Any]], x: Any, max_iterations: int, namespace: Any) -> Any:
    """Repeat an iteration step until it reports convergence

    Args:
        step: Function that takes the current values and returns a tuple
            of the new values and a boolean scalar array that is true if
            the iteration is converged
        x: Start values
        max_iterations: Maximum number of calls of step
        namespace: Array namespace of x

    Returns:
        Values returned by the last call of step
    """
    if is_jax(namespace):
        return _iterate_jax(step, x, max_iterations)
    if is_torch(namespace):
        return _iterate_torch(step, x, max_iterations)

    for _ in range(max_iterations):
        x, converged = step(x)
        if converged:
            break
    return x


def find_root(residuals: Callable[[Any], Any], step: Callable[[Any], tuple[Any, Any]], x: Any,
              max_iterations: int, namespace: Any) -> Any:
    """Find the root of residuals by repeating an iteration step (see iterate)

    The unknowns of each problem are on the last axis of x, the problems of a
    batch are independent of each other. For traced JAX values (e.g. by jax.jit,
    jax.vmap or jax.grad) the derivatives of the root are defined by the implicit
    function theorem. They are therefore independent of the iterations and
    available in forward and reverse mode. The same applies for PyTorch
    (autograd and torch.func transforms).

    Args:
        residuals: Function that returns the residuals for the values
        step: Function that takes the current values and returns a tuple
            of the new values and a boolean scalar array that is true if
            the iteration is converged
        x: Start values
        max_iterations: Maximum number of calls of step
        namespace: Array namespace of x

    Returns:
        Values returned by the last call of step
    """
    if is_torch(namespace):
        return _find_root_torch(step, x, max_iterations)
    if not is_jax(namespace):
        return iterate(step, x, max_iterations, namespace)

    import jax

    # Without tracers there is nothing to differentiate, the plain iteration
    # avoids the compilation of the functions by custom_root
    if not isinstance(residuals(x), jax.core.Tracer):
        return _iterate_jax(step, x, max_iterations)

    def solve(_: Any, x0: Any) -> Any:
        return _iterate_jax(step, x0, max_iterations)

    def tangent_solve(g: Callable[[Any], Any], y: Any) -> Any:
        # The Jacobian is block diagonal over the batch, therefore its columns are
        # obtained by applying the linearized residuals to batches of unit vectors
        jnp = jax.numpy
        unit_vectors = jnp.broadcast_to(jnp.eye(y.shape[-1], dtype=y.dtype), y.shape + y.shape[-1:])
        jacobian = jax.vmap(g, in_axes=-1, out_axes=-1)(unit_vectors)
        return jnp.linalg.solve(jacobian, y[..., None])[..., 0]

    return jax.lax.custom_root(residuals, x, solve, tangent_solve)


def _iterate_jax(step: Callable[[Any], tuple[Any, Any]], x: Any, max_iterations: int) -> Any:
    """Variant of iterate for JAX, which runs the iteration by
    jax.lax.while_loop if the values are traced (e.g. by jax.jit or jax.vmap)"""
    import jax

    x, converged = step(x)
    try:
        done = bool(converged)
    except jax.errors.TracerBoolConversionError:
        # The values are traced, therefore Python control flow can not depend on them
        def cond(state: tuple[Any, Any, Any]) -> Any:
            i, _, converged = state
            return (i < max_iterations) & ~converged

        def body(state: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
            i, x, _ = state
            x, converged = step(x)
            return i + 1, x, converged

        return jax.lax.while_loop(cond, body, (1, x, converged))[1]

    for _ in range(max_iterations - 1):
        if done:
            break
        x, converged = step(x)
        done = bool(converged)
    return x


def _iterate_torch(step: Callable[[Any], tuple[Any, Any]], x: Any, max_iterations: int) -> Any:
    """Variant of iterate for PyTorch

    The iteration stops early if it is converged. Under torch.compile and
    torch.func.vmap the control flow can not depend on values, therefore
    step is called a fixed number of times (max_iterations). An iteration step
    must therefore not change converged values.
    """
    import torch

    fixed_iterations = torch.compiler.is_compiling()
    for i in range(max_iterations):
        x, converged = step(x)
        if fixed_iterations:
            continue
        try:
            done = bool(converged)
        except RuntimeError:
            # Data-dependent control flow is not supported by torch.func.vmap
            fixed_iterations = True
            continue
        if done:
            break
    return x


def _find_root_torch(step: Callable[[Any], tuple[Any, Any]], x: Any, max_iterations: int) -> Any:
    """Variant of find_root for PyTorch

    The root is found without tracking derivatives. A subsequent Newton step
    starting from the root has the root as value, its derivatives with respect
    to all parameters of step (but not x) are the derivatives of the root given
    by the implicit function theorem: -J^-1 * dF/dparameters.
    """
    import torch

    with torch.no_grad():
        root = _iterate_torch(step, x.detach(), max_iterations).detach()
    return step(root)[0]

import numpy as np 

def calculate_eigenvalues(matrix: list) -> jnp.array:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    # Write code here
    matrix = np.array(matrix)
    eigenvals = np.linalg.eigvals(matrix)
    return np.sort(eigenvals)
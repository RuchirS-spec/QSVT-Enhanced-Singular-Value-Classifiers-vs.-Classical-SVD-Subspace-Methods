import numpy as np

class SVDClassifier:
    """
    Classical Subspace Classifier using Singular Value Decomposition.
    Projects test vectors onto the principal subspace of each class.
    """
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.bases = {}
        self.classes_ = []

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.bases = {}
        
        for label in self.classes_:
            # Transpose: Features x Samples
            X_c = X[y == label].T 
            
            U, S, Vt = np.linalg.svd(X_c, full_matrices=False)
            
            k = self._get_k(S)
            
            # Subspace Basis: Columns of U correspond to the column space (features)
            self.bases[label] = U[:, :k]
            
    def _get_k(self, S):
        if self.n_components is None:
            tol = 1e-10
            return np.sum(S > tol)
        elif isinstance(self.n_components, int):
            return min(self.n_components, len(S))
        elif isinstance(self.n_components, float) and 0 < self.n_components < 1.0:
            energy = np.cumsum(S**2) / np.sum(S**2)
            return np.searchsorted(energy, self.n_components) + 1
        else:
            return len(S)

    def predict(self, X):
        y_pred = []
        for i in range(X.shape[0]):
            z = X[i]
            best_label = None
            min_residual = float('inf')
            
            norm_z = np.linalg.norm(z)
            if norm_z < 1e-12: norm_z = 1.0
            
            for label in self.classes_:
                U = self.bases[label]
                
                # Projection length = || U^T z ||
                proj_coeffs = U.T @ z
                proj_len = np.linalg.norm(proj_coeffs)
                
                # Residual = sqrt( ||z||^2 - ||Pz||^2 ) / ||z||
                residual = np.sqrt(max(0, norm_z**2 - proj_len**2)) / norm_z
                
                if residual < min_residual:
                    min_residual = residual
                    best_label = label
            
            y_pred.append(best_label)
        return np.array(y_pred)

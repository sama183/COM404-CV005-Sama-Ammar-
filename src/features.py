import numpy as np
from skimage.feature import local_binary_pattern

def extract_lbp_hist(image, P, R):
    """Extract normalized rotation-invariant uniform LBP histogram."""
    lbp = local_binary_pattern(image, P=P, R=R, method="uniform")
    n_bins = P + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    hist = hist.astype("float32")
    hist /= (hist.sum() + 1e-7)
    return hist

def extract_features(image, config="concat"):
    """Extract LBP features for (8,1), (16,2), or concatenated."""
    if config == "(8,1)":
        return extract_lbp_hist(image, P=8, R=1)
    elif config == "(16,2)":
        return extract_lbp_hist(image, P=16, R=2)
    elif config == "concat":
        h1 = extract_lbp_hist(image, P=8, R=1)
        h2 = extract_lbp_hist(image, P=16, R=2)
        return np.concatenate([h1, h2])
    else:
        raise ValueError(f"Unknown config: {config}")

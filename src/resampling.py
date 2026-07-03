from imblearn.under_sampling import RandomUnderSampler


def apply_random_undersampling(X, y, random_state: int = 42):
    """Même technique de rééquilibrage que les 3 notebooks : sous-échantillonnage
    aléatoire de la classe majoritaire pour égaliser les deux classes."""
    sampler = RandomUnderSampler(random_state=random_state)
    return sampler.fit_resample(X, y)

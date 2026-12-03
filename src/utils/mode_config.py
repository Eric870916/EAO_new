# src/utils/mode_config.py
# Helpers for keeping solver/problem templates consistent with experiment mode.

VALID_MODES = ("single", "multi")


def apply_mode_templates(config):
    mode = config.get('mode', 'single')
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected one of {VALID_MODES}.")

    config.setdefault('solver', {})
    config.setdefault('problem', {})
    initial = config.setdefault('initial_solver', 'random_native')
    if initial not in ('random_native', 'lshade'):
        raise ValueError("initial_solver must be random_native or lshade")
    if mode == 'multi' and initial == 'lshade':
        raise ValueError("lshade initialization requires single-objective mode")
    seed = config.get('seed')
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("seed must be an integer in 0..4294967295")

    if mode == 'multi':
        config['solver']['template'] = 'moead'
        config['problem']['template'] = 'cmop'
    else:
        config['solver']['template'] = 'ga'
        config['problem']['template'] = 'composite'

    return config

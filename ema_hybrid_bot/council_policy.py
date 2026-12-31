"""Production V5.2 council policy. Versioned engines; historical internal IDs retained."""
VERSION = 'V5.2_ENGINES'
CHIEF = 'EMA_V31B'
CHIEF_MIN = 3
OTHER_MIN = 4
EXIT_MIN = 3

def entry_required(engine):
    return CHIEF_MIN if engine == CHIEF else OTHER_MIN

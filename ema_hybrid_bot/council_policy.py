"""Production V5.2 council policy. Existing engine and exit logic unchanged."""
VERSION = 'V5.2_CHIEF'
CHIEF = 'EMA_V31B'
CHIEF_MIN = 3
OTHER_MIN = 4
EXIT_MIN = 3

def entry_required(engine):
    return CHIEF_MIN if engine == CHIEF else OTHER_MIN

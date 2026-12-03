"""Paper-based TodyComm reimplementation; official parity and live runs are blocked."""

IMPLEMENTATION = 'paper_reimplementation'
SEMANTICS = 'todycomm_controlled_v1'
OFFICIAL_COMMIT = None

BLOCKERS = (
    'No verified author repository, upstream commit, or official parity evidence.',
    'No audited task-trained checkpoint or pinned sentence encoder release.',
    'Paper ambiguities use documented controlled-comparison conventions.',
    'Live evaluation and benchmark training are not enabled.',
)

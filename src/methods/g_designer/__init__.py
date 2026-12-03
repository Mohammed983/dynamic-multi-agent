"""G-Designer official-code integration, explicitly distinct from the paper VGAE."""

UPSTREAM_COMMIT = 'a6efcfa3b40bb4d9cbf46f883a95d62020bd8251'
OFFICIAL = 'g_designer_official_code_a6efcfa'
CONTROLLED = 'g_designer_official_code_gpt4o_mini_v1'
PAPER_BLOCKERS = (
    'Released code has no virtual task node, variational encoder or refinement decoder.',
    'Paper objective signs, refinement rank/solver, probability support and cycles are unresolved.',
    'No verified paper-matching trained checkpoint or exact training/profile manifest is supplied.',
)

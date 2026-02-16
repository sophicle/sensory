# Phase 6: End-to-End Orchestration

## Overview
Create `run_experiments.py` — a master orchestrator that runs the full
frequency-resolved alignment experiment pipeline in sequence:

1. Verify baseline embeddings exist
2. Generate all filtered embeddings (Phase 2 shell script)
3. Compute alignment scores (Phase 3)
4. Compute triangle alignment (Phase 5)
5. Generate figures and summary statistics (Phase 4)

## Design Decisions
- Uses `subprocess.run()` for each step — keeps each phase independent
- Validates required baseline directories before starting
- Supports `--dry_run` flag to print commands without executing
- Supports `--skip_embed` to skip embedding extraction (if already done)
- Supports `--skip_align` to skip alignment computation (if already done)
- Configurable via CLI arguments for dataset paths and model names
- Exit early on any step failure (set -e equivalent)
- Prints clear status messages and timing for each phase

## Testing Strategy
- Test `build_commands()` produces correct command lists
- Test `check_prerequisites()` validates directory existence
- Test `--dry_run` does not execute any subprocess
- No integration tests (would require actual models/data)

## Files
- `docs/phase6.md` (this file)
- `run_experiments.py`
- `tests/test_experiments.py`

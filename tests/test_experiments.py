"""
Tests for run_experiments.py — master experiment orchestrator.

Tests the command building, prerequisite checking, and dry-run logic.
Does not test actual subprocess execution (would require models/data).
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run_experiments


# ---------------------------------------------------------------------------
# Tests: check_prerequisites
# ---------------------------------------------------------------------------


class TestCheckPrerequisites:
    def test_all_present(self, tmp_path):
        dirs = [str(tmp_path / "a"), str(tmp_path / "b")]
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        missing = run_experiments.check_prerequisites(dirs)
        assert missing == []

    def test_some_missing(self, tmp_path):
        dirs = [str(tmp_path / "a"), str(tmp_path / "b")]
        (tmp_path / "a").mkdir()
        # b does not exist
        missing = run_experiments.check_prerequisites(dirs)
        assert len(missing) == 1
        assert str(tmp_path / "b") in missing

    def test_all_missing(self, tmp_path):
        dirs = [str(tmp_path / "x"), str(tmp_path / "y")]
        missing = run_experiments.check_prerequisites(dirs)
        assert len(missing) == 2

    def test_empty_list(self):
        missing = run_experiments.check_prerequisites([])
        assert missing == []


# ---------------------------------------------------------------------------
# Tests: build_commands
# ---------------------------------------------------------------------------


class TestBuildCommands:
    def _make_args(self, **kwargs):
        """Create a namespace mimicking parsed CLI args."""
        defaults = {
            "dry_run": False,
            "skip_embed": False,
            "skip_align": False,
            "skip_baseline": False,
            "skip_figures": False,
            "skip_prereq_check": False,
        }
        defaults.update(kwargs)
        return type("Args", (), defaults)()

    def test_full_pipeline_commands(self):
        args = self._make_args()
        commands = run_experiments.build_commands(args)
        names = [name for name, _ in commands]

        # Should have: baseline verifications, embed, vision align, audio align, triangles, figures
        assert "Filtered Embedding Extraction" in names
        assert "Vision Alignment Computation" in names
        assert "Audio Alignment Computation" in names
        assert any("Figure Generation" in n for n in names)
        # At least one triangle alignment
        assert any("Triangle" in n for n in names)
        # Both baseline verifications (C5)
        assert any("Baseline" in n and "WiT" in n for n in names)
        assert any("Baseline" in n and "AudioCaps" in n for n in names)

    def test_skip_embed(self):
        args = self._make_args(skip_embed=True)
        commands = run_experiments.build_commands(args)
        names = [name for name, _ in commands]
        assert "Filtered Embedding Extraction" not in names
        # Alignment should still be present
        assert "Vision Alignment Computation" in names

    def test_skip_align(self):
        args = self._make_args(skip_align=True)
        commands = run_experiments.build_commands(args)
        names = [name for name, _ in commands]
        assert "Vision Alignment Computation" not in names
        assert "Audio Alignment Computation" not in names
        assert not any("Triangle" in n for n in names)
        # F1: Baseline verification should STILL be present when only skip_align is set
        assert any("Baseline" in n and "WiT" in n for n in names)
        assert any("Baseline" in n and "AudioCaps" in n for n in names)
        # Embed and figures should still be present
        assert "Filtered Embedding Extraction" in names
        assert any("Figure Generation" in n for n in names)

    def test_skip_baseline(self):
        """F1: --skip_baseline should skip baseline verification independently."""
        args = self._make_args(skip_baseline=True)
        commands = run_experiments.build_commands(args)
        names = [name for name, _ in commands]
        assert not any("Baseline Alignment Verification" in n for n in names)
        # Alignment computation should still be present
        assert "Vision Alignment Computation" in names
        assert "Audio Alignment Computation" in names

    def test_skip_both(self):
        args = self._make_args(skip_embed=True, skip_align=True)
        commands = run_experiments.build_commands(args)
        names = [name for name, _ in commands]
        # F1: With skip_align but not skip_baseline, baseline verification is still present
        # So: baselines + figures
        baseline_count = sum(1 for n in names if "Baseline" in n)
        figure_count = sum(1 for n in names if "Figure Generation" in n)
        assert baseline_count == 2  # WiT + AudioCaps
        assert figure_count == len(run_experiments.DEFAULT_LLM_SUBDIRS)
        assert len(names) == baseline_count + figure_count

    def test_skip_all_three(self):
        """Skipping embed, align, and baseline leaves only figures."""
        args = self._make_args(skip_embed=True, skip_align=True, skip_baseline=True)
        commands = run_experiments.build_commands(args)
        names = [name for name, _ in commands]
        assert all("Figure Generation" in n for n in names)
        assert len(names) == len(run_experiments.DEFAULT_LLM_SUBDIRS)

    def test_skip_figures(self):
        """F8: --skip_figures should exclude figure generation."""
        args = self._make_args(skip_figures=True)
        commands = run_experiments.build_commands(args)
        names = [name for name, _ in commands]
        assert not any("Figure Generation" in n for n in names)
        # Other phases should still be present
        assert "Filtered Embedding Extraction" in names
        assert "Vision Alignment Computation" in names

    def test_commands_are_strings(self):
        args = self._make_args()
        commands = run_experiments.build_commands(args)
        for name, cmd in commands:
            assert isinstance(name, str)
            assert isinstance(cmd, str)
            assert len(cmd) > 0

    def test_embed_command_uses_bash_script(self):
        args = self._make_args()
        commands = run_experiments.build_commands(args)
        embed_cmds = [(n, c) for n, c in commands if "Embedding" in n]
        assert len(embed_cmds) == 1
        assert "run_all_filtered_embeddings.sh" in embed_cmds[0][1]

    def test_alignment_commands_have_output_flags(self):
        args = self._make_args()
        commands = run_experiments.build_commands(args)
        for name, cmd in commands:
            if "Alignment Computation" in name:
                assert "--output" in cmd
                assert "results/" in cmd


# ---------------------------------------------------------------------------
# Tests: run_command
# ---------------------------------------------------------------------------


class TestRunCommand:
    def test_dry_run_returns_true(self):
        result = run_experiments.run_command("test", "echo hello", dry_run=True)
        assert result is True

    def test_successful_command(self):
        result = run_experiments.run_command("test", "true", dry_run=False)
        assert result is True

    def test_failed_command(self):
        result = run_experiments.run_command("test", "false", dry_run=False)
        assert result is False


# ---------------------------------------------------------------------------
# Tests: Pipeline constants
# ---------------------------------------------------------------------------


class TestConstants:
    def test_required_dirs_are_strings(self):
        for d in run_experiments.REQUIRED_BASELINE_DIRS:
            assert isinstance(d, str)
            assert len(d) > 0

    def test_llm_subdirs_are_strings(self):
        for d in run_experiments.DEFAULT_LLM_SUBDIRS:
            assert isinstance(d, str)
            assert "tokens" in d

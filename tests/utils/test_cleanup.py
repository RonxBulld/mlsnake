"""
Tests for cleanup utility data models and validation.
清理工具数据模型和验证的测试。
"""

import pytest
from pathlib import Path
import time

from mlsnake.utils.cleanup import (
    FileInfo,
    CleanupConfig,
    CleanupPlan,
    CleanupResult,
)


class TestFileInfo:
    """Tests for FileInfo dataclass."""
    
    def test_valid_file_info_creation(self):
        """Test creating a valid FileInfo object."""
        file_info = FileInfo(
            path=Path("test.py"),
            size_bytes=1024,
            modified_time=time.time(),
            category="cache"
        )
        assert file_info.path == Path("test.py")
        assert file_info.size_bytes == 1024
        assert file_info.category == "cache"
    
    def test_invalid_category_raises_error(self):
        """Test that invalid category raises ValueError."""
        with pytest.raises(ValueError, match="Invalid category"):
            FileInfo(
                path=Path("test.py"),
                size_bytes=1024,
                modified_time=time.time(),
                category="invalid"
            )
    
    def test_negative_size_raises_error(self):
        """Test that negative size raises ValueError."""
        with pytest.raises(ValueError, match="size_bytes must be non-negative"):
            FileInfo(
                path=Path("test.py"),
                size_bytes=-100,
                modified_time=time.time(),
                category="cache"
            )
    
    def test_age_days_calculation(self):
        """Test age calculation in days."""
        # File modified 2 days ago
        two_days_ago = time.time() - (2 * 86400)
        file_info = FileInfo(
            path=Path("test.py"),
            size_bytes=1024,
            modified_time=two_days_ago,
            category="log"
        )
        age = file_info.age_days()
        assert 1.9 < age < 2.1  # Allow small tolerance
    
    def test_path_conversion_to_path_object(self):
        """Test that string paths are converted to Path objects."""
        file_info = FileInfo(
            path="test.py",
            size_bytes=1024,
            modified_time=time.time(),
            category="model"
        )
        assert isinstance(file_info.path, Path)


class TestCleanupConfig:
    """Tests for CleanupConfig dataclass."""
    
    def test_default_config_creation(self):
        """Test creating config with default values."""
        config = CleanupConfig()
        assert config.keep_latest_training_runs == 3
        assert config.keep_latest_models == 2
        assert config.dry_run is True
        assert config.require_confirmation is True
        assert config.remove_all_cache is True
        assert config.remove_analysis_artifacts is True
    
    def test_custom_config_creation(self):
        """Test creating config with custom values."""
        config = CleanupConfig(
            keep_latest_training_runs=5,
            keep_latest_models=3,
            dry_run=False
        )
        assert config.keep_latest_training_runs == 5
        assert config.keep_latest_models == 3
        assert config.dry_run is False
    
    def test_negative_retention_raises_error(self):
        """Test that negative retention values raise ValueError."""
        with pytest.raises(ValueError, match="keep_latest_training_runs must be non-negative"):
            CleanupConfig(keep_latest_training_runs=-1)
        
        with pytest.raises(ValueError, match="keep_latest_models must be non-negative"):
            CleanupConfig(keep_latest_models=-1)
    
    def test_all_patterns_combines_all_categories(self):
        """Test that all_patterns() returns combined patterns."""
        config = CleanupConfig()
        patterns = config.all_patterns()
        
        # Should include patterns from all categories
        assert "__pycache__" in patterns  # cache
        assert "logs/snake_dqn/Snake_DQN_*" in patterns  # log
        assert "models/snake_dqn/*.pth" in patterns  # model
        assert "food_curve.png" in patterns  # analysis
    
    def test_is_protected_file_source_extensions(self):
        """Test that source code files are protected."""
        config = CleanupConfig()
        
        # Protected extensions
        assert config.is_protected_file(Path("main.py")) is True
        assert config.is_protected_file(Path("config.yaml")) is True
        assert config.is_protected_file(Path("README.md")) is True
        assert config.is_protected_file(Path("setup.toml")) is True
        assert config.is_protected_file(Path("notes.txt")) is True
        
        # Not protected
        assert config.is_protected_file(Path("model.pth")) is False
        assert config.is_protected_file(Path("plot.png")) is False
    
    def test_is_protected_file_git_directory(self):
        """Test that .git directory is protected."""
        config = CleanupConfig()
        
        assert config.is_protected_file(Path(".git/config")) is True
        assert config.is_protected_file(Path(".git/objects/abc123")) is True
    
    def test_is_protected_file_mlsnake_directory(self):
        """Test that mlsnake source directory is protected except __pycache__."""
        config = CleanupConfig()
        
        # Protected source files
        assert config.is_protected_file(Path("mlsnake/core/game.py")) is True
        assert config.is_protected_file(Path("mlsnake/agents/dqn.py")) is True
        
        # Not protected: __pycache__ in mlsnake
        assert config.is_protected_file(Path("mlsnake/__pycache__/game.pyc")) is False
        assert config.is_protected_file(Path("mlsnake/core/__pycache__/game.pyc")) is False


class TestCleanupPlan:
    """Tests for CleanupPlan dataclass."""
    
    def test_valid_cleanup_plan_creation(self):
        """Test creating a valid cleanup plan."""
        file1 = FileInfo(Path("old.log"), 1000, time.time(), "log")
        file2 = FileInfo(Path("new.log"), 2000, time.time(), "log")
        
        plan = CleanupPlan(
            to_remove=[file1],
            to_keep=[file2],
            total_size_freed=1000,
            summary_by_category={"log": 1}
        )
        
        assert len(plan.to_remove) == 1
        assert len(plan.to_keep) == 1
        assert plan.total_size_freed == 1000
    
    def test_overlapping_files_raises_error(self):
        """Test that files in both lists raise ValueError."""
        file1 = FileInfo(Path("test.log"), 1000, time.time(), "log")
        
        with pytest.raises(ValueError, match="Files appear in both to_remove and to_keep"):
            CleanupPlan(
                to_remove=[file1],
                to_keep=[file1],  # Same file in both lists
                total_size_freed=1000,
                summary_by_category={"log": 1}
            )
    
    def test_size_mismatch_raises_error(self):
        """Test that size mismatch raises ValueError."""
        file1 = FileInfo(Path("test.log"), 1000, time.time(), "log")
        
        with pytest.raises(ValueError, match="total_size_freed.*does not match"):
            CleanupPlan(
                to_remove=[file1],
                to_keep=[],
                total_size_freed=500,  # Wrong size
                summary_by_category={"log": 1}
            )


class TestCleanupResult:
    """Tests for CleanupResult dataclass."""
    
    def test_valid_cleanup_result_creation(self):
        """Test creating a valid cleanup result."""
        result = CleanupResult(
            files_removed=10,
            bytes_freed=10240,
            errors=[],
            duration_seconds=1.5
        )
        
        assert result.files_removed == 10
        assert result.bytes_freed == 10240
        assert len(result.errors) == 0
        assert result.duration_seconds == 1.5
    
    def test_negative_values_raise_error(self):
        """Test that negative values raise ValueError."""
        with pytest.raises(ValueError, match="files_removed must be non-negative"):
            CleanupResult(files_removed=-1, bytes_freed=0, errors=[], duration_seconds=0)
        
        with pytest.raises(ValueError, match="bytes_freed must be non-negative"):
            CleanupResult(files_removed=0, bytes_freed=-1, errors=[], duration_seconds=0)
        
        with pytest.raises(ValueError, match="duration_seconds must be non-negative"):
            CleanupResult(files_removed=0, bytes_freed=0, errors=[], duration_seconds=-1)
    
    def test_success_rate_calculation(self):
        """Test success rate calculation."""
        # All successful
        result = CleanupResult(files_removed=10, bytes_freed=1000, errors=[], duration_seconds=1.0)
        assert result.success_rate() == 1.0
        
        # Some failures
        result = CleanupResult(
            files_removed=8,
            bytes_freed=800,
            errors=["Error 1", "Error 2"],
            duration_seconds=1.0
        )
        assert result.success_rate() == 0.8
        
        # No operations
        result = CleanupResult(files_removed=0, bytes_freed=0, errors=[], duration_seconds=0)
        assert result.success_rate() == 1.0
    
    def test_freed_mb_conversion(self):
        """Test conversion to megabytes."""
        result = CleanupResult(
            files_removed=1,
            bytes_freed=1024 * 1024 * 5,  # 5 MB
            errors=[],
            duration_seconds=1.0
        )
        assert result.freed_mb() == 5.0
        
        # Test rounding
        result = CleanupResult(
            files_removed=1,
            bytes_freed=1024 * 1024 * 5 + 512 * 1024,  # 5.5 MB
            errors=[],
            duration_seconds=1.0
        )
        assert result.freed_mb() == 5.5


# Property-Based Tests
# **Validates: Requirements 5.1, 5.2, 5.3**

class TestPropertyNoDataLossOfImportantFiles:
    """
    Property 1: No Data Loss of Important Files
    
    For all files f in repository:
    If f matches source code patterns (.py, .yaml, .md, .txt, .toml):
        f NOT IN cleanup_plan.to_remove
    If f is in mlsnake/ directory (except __pycache__):
        f NOT IN cleanup_plan.to_remove
    If f is in .git/ directory:
        f NOT IN cleanup_plan.to_remove
    """
    
    @pytest.mark.parametrize("extension", [".py", ".yaml", ".md", ".txt", ".toml"])
    def test_source_code_extensions_never_removed(self, extension):
        """Test that files with source code extensions are never marked for removal."""
        config = CleanupConfig()
        
        # Create file with protected extension
        test_file = Path(f"test_file{extension}")
        
        # Verify it's protected
        assert config.is_protected_file(test_file) is True, \
            f"Files with {extension} extension should be protected"
    
    @pytest.mark.parametrize("path", [
        "mlsnake/core/game.py",
        "mlsnake/agents/dqn.py",
        "mlsnake/env/snake_env.py",
        "mlsnake/utils/logging.py",
    ])
    def test_mlsnake_source_files_protected(self, path):
        """Test that mlsnake source files are protected."""
        config = CleanupConfig()
        test_path = Path(path)
        
        assert config.is_protected_file(test_path) is True, \
            f"Source file {path} should be protected"
    
    @pytest.mark.parametrize("path", [
        "mlsnake/__pycache__/game.pyc",
        "mlsnake/core/__pycache__/game.pyc",
        "mlsnake/agents/__pycache__/dqn.pyc",
    ])
    def test_mlsnake_pycache_not_protected(self, path):
        """Test that __pycache__ in mlsnake is not protected."""
        config = CleanupConfig()
        test_path = Path(path)
        
        assert config.is_protected_file(test_path) is False, \
            f"Cache file {path} should not be protected"
    
    @pytest.mark.parametrize("path", [
        ".git/config",
        ".git/HEAD",
        ".git/objects/abc123",
        ".git/refs/heads/main",
    ])
    def test_git_directory_protected(self, path):
        """Test that .git directory is always protected."""
        config = CleanupConfig()
        test_path = Path(path)
        
        assert config.is_protected_file(test_path) is True, \
            f"Git file {path} should be protected"
    
    @pytest.mark.parametrize("path", [
        "models/snake_dqn/checkpoint.pth",
        "logs/snake_dqn/Snake_DQN_20240101/events.out",
        "training_analysis_report.md",
        "food_curve.png",
        "__pycache__/test.pyc",
    ])
    def test_non_source_files_not_protected(self, path):
        """Test that non-source files are not protected."""
        config = CleanupConfig()
        test_path = Path(path)
        
        # These should not be protected (can be cleaned up)
        assert config.is_protected_file(test_path) is False, \
            f"Non-source file {path} should not be protected"
    
    def test_cleanup_plan_never_contains_protected_files(self):
        """Test that a cleanup plan never contains protected files in to_remove."""
        config = CleanupConfig()
        
        # Create a mix of protected and non-protected files
        protected_file = FileInfo(Path("main.py"), 1000, time.time(), "other")
        cache_file = FileInfo(Path("__pycache__/test.pyc"), 500, time.time(), "cache")
        model_file = FileInfo(Path("models/old.pth"), 2000, time.time(), "model")
        
        # Simulate a cleanup plan
        to_remove = [cache_file, model_file]
        to_keep = [protected_file]
        
        # Verify no protected files in to_remove
        for file_info in to_remove:
            assert not config.is_protected_file(file_info.path), \
                f"Protected file {file_info.path} should not be in to_remove list"
        
        # Create the plan (should not raise error)
        plan = CleanupPlan(
            to_remove=to_remove,
            to_keep=to_keep,
            total_size_freed=sum(f.size_bytes for f in to_remove),
            summary_by_category={"cache": 1, "model": 1}
        )
        
        assert len(plan.to_remove) == 2
        assert len(plan.to_keep) == 1

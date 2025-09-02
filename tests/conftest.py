"""
Shared pytest fixtures for testing infrastructure.

This module provides common fixtures that can be used across all test modules.
"""

import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, MagicMock
from typing import Dict, Any, Generator

import pytest
import numpy as np
import torch


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """
    Provides a temporary directory that is automatically cleaned up after the test.
    
    Yields:
        Path: Path object pointing to the temporary directory
    """
    temp_path = tempfile.mkdtemp()
    try:
        yield Path(temp_path)
    finally:
        shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def temp_file(temp_dir: Path) -> Path:
    """
    Creates a temporary file in the temp directory.
    
    Args:
        temp_dir: Temporary directory fixture
        
    Returns:
        Path: Path to the temporary file
    """
    temp_file_path = temp_dir / "test_file.txt"
    temp_file_path.write_text("test content")
    return temp_file_path


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """
    Provides a mock configuration dictionary for testing.
    
    Returns:
        Dict[str, Any]: Mock configuration with common settings
    """
    return {
        "batch_size": 32,
        "learning_rate": 0.001,
        "epochs": 10,
        "model_type": "test",
        "data_path": "/test/data",
        "output_path": "/test/output",
        "device": "cpu",
        "verbose": False,
        "seed": 42
    }


@pytest.fixture
def sample_tensor() -> torch.Tensor:
    """
    Provides a sample PyTorch tensor for testing.
    
    Returns:
        torch.Tensor: A 3D tensor with shape (2, 3, 4)
    """
    torch.manual_seed(42)
    return torch.randn(2, 3, 4)


@pytest.fixture
def sample_numpy_array() -> np.ndarray:
    """
    Provides a sample NumPy array for testing.
    
    Returns:
        np.ndarray: A 3D array with shape (2, 3, 4)
    """
    np.random.seed(42)
    return np.random.randn(2, 3, 4)


@pytest.fixture
def mock_model() -> Mock:
    """
    Provides a mock model object for testing.
    
    Returns:
        Mock: A mock object with common model methods
    """
    model = Mock()
    model.train.return_value = None
    model.eval.return_value = None
    model.forward.return_value = torch.randn(1, 10)
    model.parameters.return_value = [torch.randn(5, 5)]
    model.state_dict.return_value = {"layer.weight": torch.randn(5, 5)}
    model.load_state_dict.return_value = None
    return model


@pytest.fixture
def mock_optimizer() -> Mock:
    """
    Provides a mock optimizer object for testing.
    
    Returns:
        Mock: A mock optimizer with common methods
    """
    optimizer = Mock()
    optimizer.zero_grad.return_value = None
    optimizer.step.return_value = None
    optimizer.state_dict.return_value = {"state": {}, "param_groups": []}
    optimizer.load_state_dict.return_value = None
    return optimizer


@pytest.fixture
def mock_dataloader() -> Mock:
    """
    Provides a mock DataLoader object for testing.
    
    Returns:
        Mock: A mock DataLoader that yields sample batches
    """
    dataloader = Mock()
    sample_batch = (torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,)))
    dataloader.__iter__.return_value = iter([sample_batch, sample_batch])
    dataloader.__len__.return_value = 2
    return dataloader


@pytest.fixture
def sample_voxel_data() -> np.ndarray:
    """
    Provides sample voxel data for 3D testing.
    
    Returns:
        np.ndarray: A 3D voxel grid with shape (64, 64, 64)
    """
    np.random.seed(42)
    return np.random.random((64, 64, 64))


@pytest.fixture
def sample_point_cloud() -> np.ndarray:
    """
    Provides sample point cloud data for testing.
    
    Returns:
        np.ndarray: Point cloud data with shape (1000, 3)
    """
    np.random.seed(42)
    return np.random.randn(1000, 3)


@pytest.fixture
def sample_csv_data(temp_dir: Path) -> Path:
    """
    Creates a sample CSV file for testing.
    
    Args:
        temp_dir: Temporary directory fixture
        
    Returns:
        Path: Path to the created CSV file
    """
    csv_content = """id,feature1,feature2,label
1,0.5,0.3,chair
2,0.7,0.2,table
3,0.1,0.9,chair
4,0.6,0.4,table"""
    
    csv_path = temp_dir / "sample_data.csv"
    csv_path.write_text(csv_content)
    return csv_path


@pytest.fixture(autouse=True)
def clean_environment():
    """
    Automatically cleans the test environment before and after each test.
    
    This fixture runs automatically for all tests and ensures:
    - Random seeds are set for reproducibility
    - Environment variables are restored
    - No test artifacts leak between tests
    """
    # Setup
    original_env = os.environ.copy()
    torch.manual_seed(42)
    np.random.seed(42)
    
    yield
    
    # Teardown
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def mock_file_system(monkeypatch) -> Mock:
    """
    Provides a mock file system for testing file operations.
    
    Args:
        monkeypatch: pytest's monkeypatch fixture
        
    Returns:
        Mock: Mock object representing file system operations
    """
    mock_fs = MagicMock()
    mock_fs.exists.return_value = True
    mock_fs.is_file.return_value = True
    mock_fs.is_dir.return_value = False
    mock_fs.read_text.return_value = "mock file content"
    mock_fs.write_text.return_value = None
    
    monkeypatch.setattr("pathlib.Path.exists", mock_fs.exists)
    monkeypatch.setattr("pathlib.Path.is_file", mock_fs.is_file)
    monkeypatch.setattr("pathlib.Path.is_dir", mock_fs.is_dir)
    monkeypatch.setattr("pathlib.Path.read_text", mock_fs.read_text)
    monkeypatch.setattr("pathlib.Path.write_text", mock_fs.write_text)
    
    return mock_fs


@pytest.fixture(scope="session")
def device() -> str:
    """
    Determines the device to use for testing (CPU or GPU).
    
    Returns:
        str: Device string ('cuda' if available, otherwise 'cpu')
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


class TestConfig:
    """Test configuration constants."""
    DEFAULT_BATCH_SIZE = 4
    DEFAULT_LEARNING_RATE = 0.001
    DEFAULT_EPOCHS = 2
    SEED = 42


@pytest.fixture(scope="session")
def test_config() -> TestConfig:
    """
    Provides test configuration constants.
    
    Returns:
        TestConfig: Configuration class with test constants
    """
    return TestConfig()
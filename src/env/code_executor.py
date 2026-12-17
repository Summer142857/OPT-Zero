"""
Run generated optimization Python code in a separate subprocess.
"""
import sys
import tempfile
import subprocess
from typing import Tuple, Optional
from pathlib import Path


def execute_code_safe(code: str, timeout: int = 60) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Execute Python code in a separate subprocess with a timeout.
    
    Args:
        code: Python code string to execute
        timeout: Maximum execution time in seconds
    
    Returns:
        (success, stdout, stderr)
    """
    try:
        # Create a temporary file with the code
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_file = f.name
        
        try:
            # Execute in subprocess
            result = subprocess.run(
                [sys.executable, temp_file],
                capture_output=True,
                text=True,
                timeout=timeout
            )
            
            success = result.returncode == 0
            stdout = result.stdout
            stderr = result.stderr
            
            return success, stdout, stderr
            
        finally:
            # Clean up temp file
            Path(temp_file).unlink(missing_ok=True)
            
    except subprocess.TimeoutExpired:
        return False, None, f"Execution timeout after {timeout} seconds"
    except Exception as e:
        return False, None, str(e)


import os
import re
import pytest

def test_no_secrets_in_tracked_files():
    # Patterns for secrets
    patterns = [
        re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
        re.compile(r"AQ\.[0-9A-Za-z_-]{20,}")
    ]
    
    # Get tracked files using git
    import subprocess
    result = subprocess.run(['git', 'ls-files'], capture_output=True, text=True)
    tracked_files = result.stdout.splitlines()
    
    # Exclude binary files or non-text files if necessary
    text_extensions = {'.py', '.md', '.csv', '.json', '.txt', '.yml', '.yaml', '.example', 'LICENSE'}
    
    found_secrets = []
    
    for file_path in tracked_files:
        _, ext = os.path.splitext(file_path)
        if ext.lower() not in text_extensions and os.path.basename(file_path) != 'LICENSE':
            continue
            
        if not os.path.exists(file_path):
            continue
            
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                for pattern in patterns:
                    if pattern.search(content):
                        found_secrets.append(file_path)
                        break
        except UnicodeDecodeError:
            # Skip files that aren't valid UTF-8
            continue
            
    assert not found_secrets, f"Secrets found in: {', '.join(found_secrets)}"

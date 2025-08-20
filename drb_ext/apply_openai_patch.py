#!/usr/bin/env python3
"""
Patch script to replace Gemini API with OpenAI-compatible API in Deep Research Bench.
This script modifies the DRB utils/api.py to use our OpenAI-compatible client.
"""

import os
import sys
import shutil
from pathlib import Path


def apply_drb_openai_patch():
    """Apply OpenAI-compatible patch to DRB utils/api.py."""
    
    workspace_root = Path(__file__).parent.parent
    drb_api_path = workspace_root / "deep_research_bench" / "utils" / "api.py"
    backup_path = drb_api_path.with_suffix(".py.backup")
    patch_path = workspace_root / "drb_ext" / "judge_openai_compatible.py"
    
    if not drb_api_path.exists():
        raise FileNotFoundError(f"DRB api.py not found at {drb_api_path}")
    
    if not patch_path.exists():
        raise FileNotFoundError(f"OpenAI patch not found at {patch_path}")
    
    # Create backup if it doesn't exist
    if not backup_path.exists():
        print(f"Creating backup: {backup_path}")
        shutil.copy2(drb_api_path, backup_path)
    else:
        print(f"Backup already exists: {backup_path}")
    
    # Read the patch content
    with open(patch_path, 'r', encoding='utf-8') as f:
        patch_content = f.read()
    
    # Apply the patch
    print(f"Applying OpenAI-compatible patch to: {drb_api_path}")
    with open(drb_api_path, 'w', encoding='utf-8') as f:
        f.write(patch_content)
    
    print("✅ DRB OpenAI-compatible patch applied successfully!")
    return True


def restore_drb_backup():
    """Restore original DRB utils/api.py from backup."""
    
    workspace_root = Path(__file__).parent.parent
    drb_api_path = workspace_root / "deep_research_bench" / "utils" / "api.py"
    backup_path = drb_api_path.with_suffix(".py.backup")
    
    if not backup_path.exists():
        raise FileNotFoundError(f"Backup not found at {backup_path}")
    
    print(f"Restoring backup: {backup_path} -> {drb_api_path}")
    shutil.copy2(backup_path, drb_api_path)
    
    print("✅ DRB backup restored successfully!")
    return True


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Apply or restore DRB OpenAI patch")
    parser.add_argument("action", choices=["apply", "restore"], 
                       help="Action to perform")
    
    args = parser.parse_args()
    
    try:
        if args.action == "apply":
            apply_drb_openai_patch()
        elif args.action == "restore":
            restore_drb_backup()
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
"""
Check if all required dependencies for compression study are installed.
"""

import sys

def check_dependency(module_name, import_name=None):
    """Check if a module is installed."""
    if import_name is None:
        import_name = module_name

    try:
        mod = __import__(import_name)
        version = getattr(mod, '__version__', 'unknown')
        print(f"[OK] {module_name:20s} (version: {version})")
        return True
    except ImportError:
        print(f"[MISSING] {module_name:20s} (NOT INSTALLED)")
        return False

def main():
    print("\n" + "="*70)
    print("CHECKING DEPENDENCIES FOR COMPRESSION STUDY")
    print("="*70 + "\n")

    dependencies = [
        ('numpy', 'numpy'),
        ('torch', 'torch'),
        ('open3d', 'open3d'),
        ('bitarray', 'bitarray'),
        ('matplotlib', 'matplotlib'),
        ('tqdm', 'tqdm'),
    ]

    missing = []

    for module_name, import_name in dependencies:
        if not check_dependency(module_name, import_name):
            missing.append(module_name)

    print("\n" + "="*70)

    if missing:
        print("MISSING DEPENDENCIES")
        print("="*70)
        print(f"\nThe following packages are missing: {', '.join(missing)}\n")
        print("To install all required packages, run:")
        print("  pip install -r requirements.txt")
        print("\nOr install missing packages individually:")
        for pkg in missing:
            print(f"  pip install {pkg}")
        print()
        return 1
    else:
        print("ALL DEPENDENCIES INSTALLED [OK]")
        print("="*70)
        print("\nYou can now run the compression pipeline:")
        print("  python test_compression_pipeline.py")
        print("  python compress_dataset.py")
        print("  python compare_methods.py")
        print()
        return 0

if __name__ == '__main__':
    sys.exit(main())

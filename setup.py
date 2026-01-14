"""
Setup script for AutoStream Agent
Helps verify installation and setup
"""

import sys
import os


def check_python_version():
    """Check if Python version is 3.9+"""
    if sys.version_info < (3, 9):
        print("ERROR: Python 3.9 or higher is required.")
        print(f"   Current version: {sys.version}")
        return False
    print(f"OK: Python version {sys.version.split()[0]}")
    return True


def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        "langchain",
        "langchain_google_genai",
        "langgraph",
        "faiss"
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == "langchain_google_genai":
                __import__("langchain_google_genai")
            elif package == "faiss":
                __import__("faiss")
            else:
                __import__(package)
            print(f"OK: {package} installed")
        except ImportError:
            print(f"ERROR: {package} not found")
            missing.append(package)
    
    return len(missing) == 0


def check_api_key():
    """Check if API key is set"""
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        print(f"OK: GOOGLE_API_KEY found (length: {len(api_key)})")
        return True
    else:
        print("WARNING: GOOGLE_API_KEY not found in environment")
        print("   Set it using: export GOOGLE_API_KEY='your-key'")
        return False


def check_knowledge_base():
    """Check if knowledge base file exists"""
    if os.path.exists("knowledge_base.json"):
        print("OK: knowledge_base.json found")
        return True
    else:
        print("ERROR: knowledge_base.json not found")
        return False


def main():
    """Run all checks"""
    print("\n" + "="*60)
    print(" " * 15 + "AutoStream Agent - Setup Check")
    print("="*60 + "\n")
    
    all_ok = True
    
    print("1. Checking Python version...")
    if not check_python_version():
        all_ok = False
    
    print("\n2. Checking dependencies...")
    if not check_dependencies():
        all_ok = False
        print("\n   Install missing packages with: pip install -r requirements.txt")
    
    print("\n3. Checking knowledge base...")
    if not check_knowledge_base():
        all_ok = False
    
    print("\n4. Checking API key...")
    check_api_key()  # Warning only, not blocking
    
    print("\n" + "="*60)
    if all_ok:
        print("Setup looks good! You can run: python main.py")
    else:
        print("ERROR: Please fix the issues above before running the agent.")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()


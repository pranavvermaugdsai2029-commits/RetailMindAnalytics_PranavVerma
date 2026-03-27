"""
run.py - Entry point for RetailMind Product Intelligence Agent
==============================================================
Launches the Streamlit application.
Run with: python run.py
"""

import subprocess
import sys
import os

def main():
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(script_dir, "app.py")
    
    # Launch Streamlit
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", app_path,
        "--server.port=8501",
        "--server.headless=true"
    ])

if __name__ == "__main__":
    main()
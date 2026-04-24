# app.py — HuggingFace Spaces entry point
# This file simply redirects to the Streamlit app

import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "src/app/streamlit_app.py",
        "--server.port", "7860",
        "--server.address", "0.0.0.0"
    ])

import subprocess
import sys
import time
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
APP_FILE = PROJECT_DIR / "streamlit_app" / "app.py"
STDOUT_LOG = PROJECT_DIR / "streamlit_app" / "streamlit_stdout.log"
STDERR_LOG = PROJECT_DIR / "streamlit_app" / "streamlit_stderr.log"


def main():
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_FILE),
        "--server.port",
        "8501",
        "--server.headless",
        "true",
    ]

    while True:
        with STDOUT_LOG.open("ab") as stdout_log, STDERR_LOG.open("ab") as stderr_log:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_DIR,
                stdout=stdout_log,
                stderr=stderr_log,
                stdin=subprocess.DEVNULL,
            )
            return_code = process.wait()

            stderr_log.write(
                f"\nStreamlit process exited with code {return_code}. Restarting in 3 seconds...\n".encode(
                    "utf-8"
                )
            )
            stderr_log.flush()

        time.sleep(3)


if __name__ == "__main__":
    main()

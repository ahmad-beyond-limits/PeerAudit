import os
from pathlib import Path

# Try to load environment variables from .env
env_path = Path(__file__).resolve().parent.parent / '.env'
if env_path.exists():
    with open(env_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                parts = line.split('=', 1)
                if len(parts) == 2:
                    k, v = parts[0].strip(), parts[1].strip()
                    os.environ[k] = v

# Config Constants
LLAMA_CPP_URL = os.getenv('LLAMA_CPP_URL', 'http://localhost:8080/v1/chat/completions')
LLAMA_CPP_MODEL = os.getenv('LLAMA_CPP_MODEL', 'llama cli -hf Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M')

# Directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / 'data' / 'raw'
DATA_PROCESSED_DIR = BASE_DIR / 'data' / 'processed'
RESULTS_DIR = BASE_DIR / 'results'
RESULTS_FIGURES_DIR = RESULTS_DIR / 'figures'
RESULTS_PROMPTS_DIR = RESULTS_DIR / 'prompts'
RESULTS_GENERATED_DIR = RESULTS_DIR / 'generated_reviews'

def setup_directories():
    """Create all required directories if they do not exist."""
    for directory in [DATA_RAW_DIR, DATA_PROCESSED_DIR, RESULTS_DIR, RESULTS_FIGURES_DIR, RESULTS_PROMPTS_DIR, RESULTS_GENERATED_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

if __name__ == '__main__':
    setup_directories()
    print("Directories set up successfully.")

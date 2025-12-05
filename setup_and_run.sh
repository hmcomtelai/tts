#!/bin/bash
# French LLM Benchmark Setup and Run Script
# This script installs Ollama and all dependencies, then runs the benchmark

set -e

echo "=========================================="
echo "French LLM Benchmark Setup"
echo "=========================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if Ollama is installed
check_ollama() {
    if command -v ollama &> /dev/null; then
        echo -e "${GREEN}Ollama is already installed${NC}"
        return 0
    else
        return 1
    fi
}

# Install Ollama
install_ollama() {
    echo -e "${YELLOW}Installing Ollama...${NC}"
    curl -fsSL https://ollama.com/install.sh | sh
    echo -e "${GREEN}Ollama installed successfully${NC}"
}

# Start Ollama server
start_ollama() {
    echo -e "${YELLOW}Starting Ollama server...${NC}"
    # Check if already running
    if pgrep -x "ollama" > /dev/null; then
        echo -e "${GREEN}Ollama server is already running${NC}"
    else
        ollama serve &
        sleep 5
        echo -e "${GREEN}Ollama server started${NC}"
    fi
}

# Install Python dependencies
install_python_deps() {
    echo -e "${YELLOW}Installing Python dependencies...${NC}"
    pip install -r requirements.txt
    echo -e "${GREEN}Python dependencies installed${NC}"
}

# Main installation
main() {
    # Check and install Ollama
    if ! check_ollama; then
        install_ollama
    fi

    # Start Ollama server
    start_ollama

    # Install Python dependencies
    install_python_deps

    echo ""
    echo -e "${GREEN}=========================================="
    echo "Setup complete!"
    echo "==========================================${NC}"
    echo ""
    echo "To run the benchmark:"
    echo "  python french_benchmark.py"
    echo ""
    echo "Options:"
    echo "  --quick           : Run quick test with 3 topics"
    echo "  --models MODEL    : Test specific models only"
    echo "  --topics N        : Number of topics to test (1-10)"
    echo "  --list-models     : List all available models"
    echo "  --output FILE     : Output file name"
    echo ""
    echo "Examples:"
    echo "  python french_benchmark.py --quick"
    echo "  python french_benchmark.py --models llama3.2:1b qwen3:1.7b"
    echo "  python french_benchmark.py --topics 5 --output my_results.json"
}

main "$@"

#!/usr/bin/env python3
"""
Quick test script to validate the benchmark with a few small models.
This is useful for testing before running the full benchmark.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from french_benchmark import (
    run_full_benchmark,
    generate_report,
    check_ollama_running,
    start_ollama_server,
    FRENCH_CONVERSATION_TOPICS
)

# Small models for quick testing
QUICK_TEST_MODELS = [
    {"name": "smollm:135m", "family": "smollm", "size_b": 0.135},
    {"name": "qwen2.5:0.5b", "family": "qwen2.5", "size_b": 0.5},
    {"name": "qwen3:0.6b", "family": "qwen3", "size_b": 0.6},
    {"name": "tinyllama:1.1b", "family": "tinyllama", "size_b": 1.1},
    {"name": "llama3.2:1b", "family": "llama3.2", "size_b": 1.0},
]

def main():
    print("=" * 60)
    print("FRENCH LLM QUICK BENCHMARK TEST")
    print("=" * 60)
    print(f"Testing {len(QUICK_TEST_MODELS)} small models")
    print(f"Using 2 topics with 8 turns each")
    print("=" * 60)
    print()

    # Check Ollama
    if not check_ollama_running():
        print("Starting Ollama server...")
        start_ollama_server()

    # Use only 2 topics for quick test
    topics = FRENCH_CONVERSATION_TOPICS[:2]

    # Run benchmark
    results = run_full_benchmark(QUICK_TEST_MODELS, topics)

    # Generate report
    if results:
        generate_report(results, "quick_test_results.json")
        print("\nQuick test completed!")
        print("Results saved to: quick_test_results.json")
    else:
        print("\nNo results. Please check Ollama is running.")
        print("Run: ollama serve")
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Binance LLM Agent Demo - minimal CLI for demo purposes.
"""

import argparse
import sys

def demo_mode():
    print("Running LLM Agent Demo in demo mode...")
    # Placeholder for actual demo logic
    print("Running demo mode (placeholder)")

def benchmark_mode():
    print("Running benchmark mode...")
    # Placeholder for actual benchmark logic
    print("Running benchmark mode (placeholder)")

def ragas_mode():
    print("Running RAGAS evaluation mode...")
    print("Running RAGAS evaluation mode (placeholder)")

def main():
    parser = argparse.ArgumentParser(description="Binance LLM Agent Demo")
    parser.add_argument("--demo", action="store_true", help="Run demo mode")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark mode")
    parser.add_argument("--ragas", action="store_true", help="Run RAGAS mode")
    parser.add_argument("--questions", nargs="+", help="Run interactive mode with questions")
    args = parser.parse_args()

    if args.demo:
        demo_mode()
    elif args.benchmark:
        benchmark_mode()
    elif args.ragas:
        ragas_mode()
    else:
        print("No mode specified. Use --demo, --benchmark, or --ragas")
        print("Run 'python -m src.main --help' for usage")

if __name__ == "__main__":
    main()
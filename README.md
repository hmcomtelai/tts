# French LLM Inference Benchmark for Ollama

A comprehensive benchmark suite to test and compare small LLM models for French language inference using Ollama.

## Features

- **60+ models tested**: From tiny 135M to 9B parameters
- **10 French conversation topics**: Cuisine, Travel, Literature, History, Cinema, Daily Life, Music, Education, Sports, Environment
- **8 turns per conversation**: Tests conversation memory and context retention
- **Multiple metrics**:
  - Speed (tokens/second)
  - French language quality (language detection)
  - Conversation coherence (topic relevance)
  - Overall weighted score

## Models Tested

### Ultra Small (< 1B)
- SmolLM: 135m, 360m
- BGE-M3: 567m
- Qwen: 0.5b
- Qwen 2: 0.5b
- Qwen 2.5: 0.5b
- Qwen 3: 0.6b
- Granite 4: 350m

### Small (1B - 3B)
- Llama 3.2: 1b, 3b
- Gemma 3: 1b
- Gemma 3n: e2b
- Qwen 3: 1.7b
- Qwen: 1.8b
- Qwen 2: 1.5b
- Qwen 2.5: 1.5b, 3b
- TinyLlama: 1.1b
- TinyDolphin: 1.1b
- DeepSeek-R1: 1.5b
- DeepScaler: 1.5b
- Falcon 3: 1b, 3b
- Granite 3.1 MOE: 1b, 3b
- Granite 3 MOE: 1b, 3b
- Granite 3.3: 2b
- Granite 4: 1b, 3b
- Orca Mini: 3b
- Hermes 3: 3b
- Gemma: 2b
- Gemma 2: 2b
- Phi 2: 2.7b
- Dolphin Phi: 2.7b
- SmolLM: 1.7b
- Llama Guard 3: 1b

### Medium (3B - 5B)
- Gemma 3: 4b
- Gemma 3n: e4b
- Qwen 3: 4b
- Qwen: 4b
- Phi 3: 3.8b
- Phi 4 Mini: 3.8b
- Nemotron Mini: 4b

### Large (5B - 9B)
- Llama 3.1: 8b
- Llama 3: 8b
- Llama 2: 7b
- Mistral: 7b
- Qwen 2.5: 7b
- Qwen 2: 7b
- Qwen: 7b
- Falcon 3: 7b
- Orca Mini: 7b
- Hermes 3: 8b
- Granite 3.3: 8b
- Gemma: 7b
- Gemma 2: 9b
- Llama Guard 3: 8b

## Installation

### 1. Install Ollama

```bash
# Linux/macOS
curl -fsSL https://ollama.com/install.sh | sh

# Or use the setup script
./setup_and_run.sh
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Start Ollama Server

```bash
ollama serve
```

## Usage

### Full Benchmark

Run the complete benchmark with all models and topics:

```bash
python french_benchmark.py
```

### Quick Test

Run a quick test with 5 small models and 2 topics:

```bash
python run_quick_test.py
# or
python french_benchmark.py --quick
```

### Custom Options

```bash
# Test specific models
python french_benchmark.py --models llama3.2:1b qwen3:1.7b gemma3:1b

# Limit number of topics (1-10)
python french_benchmark.py --topics 5

# Custom output file
python french_benchmark.py --output my_results.json

# List all available models
python french_benchmark.py --list-models
```

## Conversation Topics

1. **Cuisine Française** - French cooking and culinary traditions
2. **Voyage en France** - Travel planning in France
3. **Littérature Française** - French literature and authors
4. **Histoire de France** - French history
5. **Cinéma Français** - French cinema
6. **Vie Quotidienne en France** - Daily life in France
7. **Musique Française** - French music
8. **Éducation en France** - French education system
9. **Sport en France** - Sports in France
10. **Environnement et Écologie** - Environment and ecology in France

Each topic contains 8 conversation turns that progressively explore the subject, maintaining full conversation history.

## Scoring Methodology

### Speed Score (30%)
- Measures tokens generated per second
- Normalized to a baseline of 50 tokens/second

### French Language Score (40%)
- Uses language detection to verify responses are in French
- Calculates percentage of French responses

### Coherence Score (30%)
- Evaluates topic relevance using keyword matching
- Considers response length and substance

### Overall Score
```
Overall = 0.3 × Speed + 0.4 × French + 0.3 × Coherence
```

## Output

The benchmark generates:

1. **Console output**: Rich tables showing rankings
2. **JSON file**: Detailed results with all metrics
3. **CSV file**: Summary table for analysis (if pandas installed)

### Sample Output

```
╭─────────────────────────────────────────╮
│ FRENCH LLM BENCHMARK RESULTS            │
╰─────────────────────────────────────────╯

Ranking by Speed (tokens/second)
┏━━━━━━┳━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ Rank ┃ Model           ┃ Size (B) ┃ Speed (tok/s) ┃ French %  ┃ Coherence  ┃
┡━━━━━━╇━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ 1    │ smollm:135m     │ 0.1      │ 127.3         │ 75%       │ 0.42       │
│ 2    │ qwen2.5:0.5b    │ 0.5      │ 89.2          │ 95%       │ 0.68       │
│ ...  │ ...             │ ...      │ ...           │ ...       │ ...        │
└──────┴─────────────────┴──────────┴───────────────┴───────────┴────────────┘
```

## System Requirements

- **OS**: Linux, macOS, or Windows (with WSL)
- **RAM**: 8GB minimum, 16GB+ recommended for larger models
- **Storage**: 50GB+ for all models
- **GPU**: Optional but recommended for faster inference

## Troubleshooting

### Ollama not running
```bash
# Start the server
ollama serve

# Or in background
ollama serve &
```

### Model download fails
```bash
# Manually download a model
ollama pull llama3.2:1b
```

### Memory issues
- Start with smaller models first
- Use `--models` flag to test specific models
- Close other applications to free RAM

## License

MIT License - Feel free to use and modify for your needs.

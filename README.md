# tabAK

Transformer components and workflows for classification and language modeling in Python / PyTorch.

## Overview

tabAK provides modular Transformer implementations (attention, embeddings, feed_forward, tokenizer, classifier, language_model, etc.) designed for both classification and text generation tasks.

## Project Structure

- data/: Sample CSV datasets
- docs/: User guide and design documentation
- environment/: Conda / pip environment definitions
- examples/: Example scripts for training, prediction, and generation
- src/tabak/: Package source code
- tests/: Pytest unit tests

## Installation

Editable install (local development):

    pip install -e .

Install directly from GitHub:

    pip install git+https://github.com/satokin313/tabAK.git

## Quick Start

Train / predict with the classifier:

    python examples/train_classifier.py
    python examples/predict_classifier.py

Train the language model / generate text:

    python examples/train_language_model.py
    python examples/generate_text.py

## Running Tests

    pytest

## Documentation

- [User Guide](docs/USER_GUIDE.md)
- [Design and Dependencies](docs/tabAK_design_and_dependencies.md)
- [What You Can Do with tabAK](docs/what_you_can_do_with_tabAK.md)

## License & Acknowledgments

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

The Transformer architecture and design are inspired by [OpenAI's GPT-2](https://github.com/openai/gpt-2) (MIT License). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for precautionary third-party copyright and license notices.

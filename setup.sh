#!/bin/bash
set -e
BASE_DIR="$(cd "$(dirname "$0")" && pwd)"

# SNAC model
if [ ! -d "$BASE_DIR/snac_24khz" ]; then
    echo "Downloading SNAC model..."
    git lfs install
    git clone https://huggingface.co/hubertsiuzdak/snac_24khz "$BASE_DIR/snac_24khz"
else
    echo "SNAC model already exists, skipping."
fi

# Tokenizer (pinned revision b9eb57a0)
TOKENIZER_DIR="$BASE_DIR/data/tokenization"
mkdir -p "$TOKENIZER_DIR"
if [ ! -f "$TOKENIZER_DIR/tokenizer.json" ]; then
    echo "Downloading tokenizer..."
    cd "$TOKENIZER_DIR"
    for f in tokenizer_config.json tokenizer.json special_tokens_map.json; do
        wget -q "https://huggingface.co/baseten/orpheus-3b-0.1-ft/resolve/b9eb57a06083cb9e5a083885fad991aa79c0bd24/$f" -O "$f"
    done
else
    echo "Tokenizer already exists, skipping."
fi

# Python deps
echo "Installing Python dependencies..."
pip install snac==1.2.1 batched==0.1.4 einops

echo "Setup complete."

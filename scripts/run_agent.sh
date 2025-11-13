#!/bin/bash

# Exit immediately if a command exits with a non-zero status.
set -e

# --- Configuration ---
PROJECT_DIR=$(dirname "$0")/..
VENV_PATH="$PROJECT_DIR/.venv"

# --- Argument validation ---
if [ -z "$1" ] || [ -z "$2" ]; then
  echo "Usage: $0 <topic> <voice_file_path>"
  exit 1
fi

TOPIC="$1"
VOICE_FILE="$2"

# --- Environment Checks ---
# Activate virtual environment if it exists
if [ -d "$VENV_PATH" ]; then
  echo "Activating Python virtual environment..."
  source "$VENV_PATH/bin/activate"
else
  echo "Warning: Virtual environment not found at $VENV_PATH. Using system Python."
fi

# Check for GOOGLE_API_KEY
if [ -z "$GOOGLE_API_KEY" ]; then
  echo "Error: GOOGLE_API_KEY environment variable is not set."
  echo "Please export it before running: export GOOGLE_API_KEY='your-key'"
  exit 1
fi

# --- Run the Agent ---
echo "Starting the AI content agent..."
# Use python from the activated venv
python "$PROJECT_DIR/app.py" --topic "$TOPIC" --voice_file "$VOICE_FILE"

# --- Success Message ---
echo "Agent run completed successfully."
# The app.py script will print the output directory path.

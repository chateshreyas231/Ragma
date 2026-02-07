#!/bin/bash
# Simple script to run the RAG MA webapp

echo "Starting RAG MA Web Application..."
echo ""

# Check if streamlit is installed
if ! python -c "import streamlit" 2>/dev/null; then
    echo "Streamlit not found. Installing webapp dependencies..."
    pip install -r requirements-webapp.txt
fi

# Run the webapp
streamlit run webapp.py

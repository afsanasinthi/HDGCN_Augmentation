#!/bin/bash
echo "============================================"
echo "  Running All Evaluations for 3 Custom Splits"
echo "============================================"
echo ""

echo "Running evaluation for Split 1..."
bash evaluate_split1.sh
echo ""

echo "Running evaluation for Split 2..."
bash evaluate_split2.sh
echo ""

echo "Running evaluation for Split 3..."
bash evaluate_split3.sh
echo ""

echo "============================================"
echo "  Generating Final Combined Results..."
echo "============================================"
python combine_results.py

echo ""
echo "============================================"
echo "  All Evaluations Complete!"
echo "  Check final_results.txt for combined results"
echo "============================================"


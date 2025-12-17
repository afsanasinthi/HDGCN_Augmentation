#!/bin/bash
echo "============================================"
echo "  Training HD-GCN on Split 2 (10 train, 30 test subjects)"
echo "============================================"
echo ""

echo "[1/6] Training Joint CoM 1..."
python main.py --config config/ntu60-custom-split2/joint_com_1.yaml --device 0
echo ""

echo "[2/6] Training Bone CoM 1..."
python main.py --config config/ntu60-custom-split2/bone_com_1.yaml --device 0
echo ""

echo "[3/6] Training Joint CoM 2..."
python main.py --config config/ntu60-custom-split2/joint_com_2.yaml --device 0
echo ""

echo "[4/6] Training Bone CoM 2..."
python main.py --config config/ntu60-custom-split2/bone_com_2.yaml --device 0
echo ""

echo "[5/6] Training Joint CoM 21..."
python main.py --config config/ntu60-custom-split2/joint_com_21.yaml --device 0
echo ""

echo "[6/6] Training Bone CoM 21..."
python main.py --config config/ntu60-custom-split2/bone_com_21.yaml --device 0
echo ""

echo "============================================"
echo "  Split 2 Training Complete!"
echo "============================================"


#!/bin/bash

################################################################################
# HD-GCN Training Script for Split 2 and Split 3 (10 Epochs)
################################################################################

echo "================================================================================"
echo "  HD-GCN: Training and Testing Pipeline"
echo "  Dataset: NTU RGB+D 60"
echo "  Splits: 2 and 3"
echo "  Models per Split: 6 (Joint CoM 1, 2, 21 + Bone CoM 1, 2, 21)"
echo "  Total Models: 12"
echo "  Epochs: 10"
echo "  Batch Size: 32"
echo "================================================================================"
echo ""

START_TIME=$(date +%s)

################################################################################
# SPLIT 2: Training
################################################################################
echo ""
echo "================================================================================"
echo "  SPLIT 2: TRAINING (6 models, 10 epochs each)"
echo "================================================================================"
echo ""

echo "[1/6] Training Joint CoM 1..."
python main.py --config config/ntu60-custom-split2-10epoch/joint_com_1.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 2 - Joint CoM 1"
    exit 1
fi
echo ""

echo "[2/6] Training Bone CoM 1..."
python main.py --config config/ntu60-custom-split2-10epoch/bone_com_1.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 2 - Bone CoM 1"
    exit 1
fi
echo ""

echo "[3/6] Training Joint CoM 2..."
python main.py --config config/ntu60-custom-split2-10epoch/joint_com_2.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 2 - Joint CoM 2"
    exit 1
fi
echo ""

echo "[4/6] Training Bone CoM 2..."
python main.py --config config/ntu60-custom-split2-10epoch/bone_com_2.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 2 - Bone CoM 2"
    exit 1
fi
echo ""

echo "[5/6] Training Joint CoM 21..."
python main.py --config config/ntu60-custom-split2-10epoch/joint_com_21.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 2 - Joint CoM 21"
    exit 1
fi
echo ""

echo "[6/6] Training Bone CoM 21..."
python main.py --config config/ntu60-custom-split2-10epoch/bone_com_21.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 2 - Bone CoM 21"
    exit 1
fi
echo ""

echo "✓ Split 2 Training Complete!"
echo ""

################################################################################
# SPLIT 2: Evaluation
################################################################################
echo ""
echo "================================================================================"
echo "  SPLIT 2: EVALUATION (6 models)"
echo "================================================================================"
echo ""

echo "[1/6] Evaluating Joint CoM 1..."
python main.py --config config/ntu60-custom-split2-10epoch/joint_com_1.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/joint_CoM_1/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/joint_CoM_1/
echo ""

echo "[2/6] Evaluating Bone CoM 1..."
python main.py --config config/ntu60-custom-split2-10epoch/bone_com_1.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/bone_CoM_1/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/bone_CoM_1/
echo ""

echo "[3/6] Evaluating Joint CoM 2..."
python main.py --config config/ntu60-custom-split2-10epoch/joint_com_2.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/joint_CoM_2/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/joint_CoM_2/
echo ""

echo "[4/6] Evaluating Bone CoM 2..."
python main.py --config config/ntu60-custom-split2-10epoch/bone_com_2.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/bone_CoM_2/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/bone_CoM_2/
echo ""

echo "[5/6] Evaluating Joint CoM 21..."
python main.py --config config/ntu60-custom-split2-10epoch/joint_com_21.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/joint_CoM_21/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/joint_CoM_21/
echo ""

echo "[6/6] Evaluating Bone CoM 21..."
python main.py --config config/ntu60-custom-split2-10epoch/bone_com_21.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/bone_CoM_21/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/bone_CoM_21/
echo ""

echo "Running Six-Way Ensemble for Split 2..."
python ensemble_custom.py --dataset ntu/xsub --split-num 2 --main-dir work_dir/ntu_custom/split2/
echo ""

echo "✓ Split 2 Evaluation Complete! Results saved to: results_split2.txt"
echo ""

################################################################################
# SPLIT 3: Training
################################################################################
echo ""
echo "================================================================================"
echo "  SPLIT 3: TRAINING (6 models, 10 epochs each)"
echo "================================================================================"
echo ""

echo "[1/6] Training Joint CoM 1..."
python main.py --config config/ntu60-custom-split3-10epoch/joint_com_1.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 3 - Joint CoM 1"
    exit 1
fi
echo ""

echo "[2/6] Training Bone CoM 1..."
python main.py --config config/ntu60-custom-split3-10epoch/bone_com_1.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 3 - Bone CoM 1"
    exit 1
fi
echo ""

echo "[3/6] Training Joint CoM 2..."
python main.py --config config/ntu60-custom-split3-10epoch/joint_com_2.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 3 - Joint CoM 2"
    exit 1
fi
echo ""

echo "[4/6] Training Bone CoM 2..."
python main.py --config config/ntu60-custom-split3-10epoch/bone_com_2.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 3 - Bone CoM 2"
    exit 1
fi
echo ""

echo "[5/6] Training Joint CoM 21..."
python main.py --config config/ntu60-custom-split3-10epoch/joint_com_21.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 3 - Joint CoM 21"
    exit 1
fi
echo ""

echo "[6/6] Training Bone CoM 21..."
python main.py --config config/ntu60-custom-split3-10epoch/bone_com_21.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 3 - Bone CoM 21"
    exit 1
fi
echo ""

echo "✓ Split 3 Training Complete!"
echo ""

################################################################################
# SPLIT 3: Evaluation
################################################################################
echo ""
echo "================================================================================"
echo "  SPLIT 3: EVALUATION (6 models)"
echo "================================================================================"
echo ""

echo "[1/6] Evaluating Joint CoM 1..."
python main.py --config config/ntu60-custom-split3-10epoch/joint_com_1.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/joint_CoM_1/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/joint_CoM_1/
echo ""

echo "[2/6] Evaluating Bone CoM 1..."
python main.py --config config/ntu60-custom-split3-10epoch/bone_com_1.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/bone_CoM_1/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/bone_CoM_1/
echo ""

echo "[3/6] Evaluating Joint CoM 2..."
python main.py --config config/ntu60-custom-split3-10epoch/joint_com_2.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/joint_CoM_2/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/joint_CoM_2/
echo ""

echo "[4/6] Evaluating Bone CoM 2..."
python main.py --config config/ntu60-custom-split3-10epoch/bone_com_2.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/bone_CoM_2/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/bone_CoM_2/
echo ""

echo "[5/6] Evaluating Joint CoM 21..."
python main.py --config config/ntu60-custom-split3-10epoch/joint_com_21.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/joint_CoM_21/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/joint_CoM_21/
echo ""

echo "[6/6] Evaluating Bone CoM 21..."
python main.py --config config/ntu60-custom-split3-10epoch/bone_com_21.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/bone_CoM_21/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/bone_CoM_21/
echo ""

echo "Running Six-Way Ensemble for Split 3..."
python ensemble_custom.py --dataset ntu/xsub --split-num 3 --main-dir work_dir/ntu_custom/split3/
echo ""

echo "✓ Split 3 Evaluation Complete! Results saved to: results_split3.txt"
echo ""

# Calculate total time
END_TIME=$(date +%s)
TOTAL_TIME=$((END_TIME - START_TIME))
HOURS=$((TOTAL_TIME / 3600))
MINUTES=$(((TOTAL_TIME % 3600) / 60))
SECONDS=$((TOTAL_TIME % 60))

################################################################################
# Summary
################################################################################
echo ""
echo "================================================================================"
echo "  ALL TRAINING AND TESTING COMPLETE!"
echo "================================================================================"
echo ""
echo "Summary:"
echo "  - Total Models Trained: 12 (2 splits × 6 models)"
echo "  - Epochs per Model: 10"
echo "  - Total Time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo ""
echo "Results Files:"
echo "  - results_split2.txt (Split 2 ensemble results)"
echo "  - results_split3.txt (Split 3 ensemble results)"
echo ""
echo "To view results:"
echo "  cat results_split2.txt"
echo "  cat results_split3.txt"
echo ""
echo "================================================================================"


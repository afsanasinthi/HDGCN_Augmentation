#!/bin/bash

################################################################################
# HD-GCN Master Script
# This script trains and evaluates all models for 3 custom splits
# and generates ensemble results saved in text files
################################################################################

echo "================================================================================"
echo "  HD-GCN: Complete Training and Testing Pipeline"
echo "  Dataset: NTU RGB+D 60"
echo "  Protocol: Custom Cross-Subject (10 train, 30 test subjects)"
echo "  Splits: 3"
echo "  Models per Split: 6 (Joint CoM 1, 2, 21 + Bone CoM 1, 2, 21)"
echo "  Total Models: 18"
echo "  Batch Size: 32 (optimized for 12GB VRAM)"
echo "================================================================================"
echo ""

################################################################################
# Check if data files exist
################################################################################
echo "Checking for data files..."
if [ ! -f "./data/ntu/NTU60_CS_split1.npz" ] || [ ! -f "./data/ntu/NTU60_CS_split2.npz" ] || [ ! -f "./data/ntu/NTU60_CS_split3.npz" ]; then
    echo ""
    echo "ERROR: Data files not found!"
    echo ""
    echo "You need to prepare the data first. Please run these commands:"
    echo ""
    echo "  cd data/ntu"
    echo "  python get_raw_skes_data.py"
    echo "  python get_raw_denoised_data.py"
    echo "  python create_custom_splits.py"
    echo "  cd ../.."
    echo ""
    echo "This will create:"
    echo "  - NTU60_CS_split1.npz"
    echo "  - NTU60_CS_split2.npz"
    echo "  - NTU60_CS_split3.npz"
    echo ""
    echo "After data preparation, run this script again."
    echo ""
    exit 1
fi

echo "✓ All data files found!"
echo "  - NTU60_CS_split1.npz"
echo "  - NTU60_CS_split2.npz"
echo "  - NTU60_CS_split3.npz"
echo ""

# Get start time
START_TIME=$(date +%s)

################################################################################
# SPLIT 1: Training
################################################################################
echo ""
echo "================================================================================"
echo "  SPLIT 1: TRAINING (6 models)"
echo "================================================================================"
echo ""

echo "[1/6] Training Joint CoM 1..."
python main.py --config config/ntu60-custom-split1/joint_com_1.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 1 - Joint CoM 1"
    exit 1
fi
echo ""

echo "[2/6] Training Bone CoM 1..."
python main.py --config config/ntu60-custom-split1/bone_com_1.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 1 - Bone CoM 1"
    exit 1
fi
echo ""

echo "[3/6] Training Joint CoM 2..."
python main.py --config config/ntu60-custom-split1/joint_com_2.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 1 - Joint CoM 2"
    exit 1
fi
echo ""

echo "[4/6] Training Bone CoM 2..."
python main.py --config config/ntu60-custom-split1/bone_com_2.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 1 - Bone CoM 2"
    exit 1
fi
echo ""

echo "[5/6] Training Joint CoM 21..."
python main.py --config config/ntu60-custom-split1/joint_com_21.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 1 - Joint CoM 21"
    exit 1
fi
echo ""

echo "[6/6] Training Bone CoM 21..."
python main.py --config config/ntu60-custom-split1/bone_com_21.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 1 - Bone CoM 21"
    exit 1
fi
echo ""

echo "✓ Split 1 Training Complete!"
echo ""

################################################################################
# SPLIT 1: Evaluation
################################################################################
echo ""
echo "================================================================================"
echo "  SPLIT 1: EVALUATION (6 models)"
echo "================================================================================"
echo ""

echo "[1/6] Evaluating Joint CoM 1..."
python main.py --config config/ntu60-custom-split1/joint_com_1.yaml --phase test --save-score True --weights work_dir/ntu_custom/split1/joint_CoM_1/runs.pt --device 0 --work-dir work_dir/ntu_custom/split1/joint_CoM_1/
echo ""

echo "[2/6] Evaluating Bone CoM 1..."
python main.py --config config/ntu60-custom-split1/bone_com_1.yaml --phase test --save-score True --weights work_dir/ntu_custom/split1/bone_CoM_1/runs.pt --device 0 --work-dir work_dir/ntu_custom/split1/bone_CoM_1/
echo ""

echo "[3/6] Evaluating Joint CoM 2..."
python main.py --config config/ntu60-custom-split1/joint_com_2.yaml --phase test --save-score True --weights work_dir/ntu_custom/split1/joint_CoM_2/runs.pt --device 0 --work-dir work_dir/ntu_custom/split1/joint_CoM_2/
echo ""

echo "[4/6] Evaluating Bone CoM 2..."
python main.py --config config/ntu60-custom-split1/bone_com_2.yaml --phase test --save-score True --weights work_dir/ntu_custom/split1/bone_CoM_2/runs.pt --device 0 --work-dir work_dir/ntu_custom/split1/bone_CoM_2/
echo ""

echo "[5/6] Evaluating Joint CoM 21..."
python main.py --config config/ntu60-custom-split1/joint_com_21.yaml --phase test --save-score True --weights work_dir/ntu_custom/split1/joint_CoM_21/runs.pt --device 0 --work-dir work_dir/ntu_custom/split1/joint_CoM_21/
echo ""

echo "[6/6] Evaluating Bone CoM 21..."
python main.py --config config/ntu60-custom-split1/bone_com_21.yaml --phase test --save-score True --weights work_dir/ntu_custom/split1/bone_CoM_21/runs.pt --device 0 --work-dir work_dir/ntu_custom/split1/bone_CoM_21/
echo ""

echo "Running Six-Way Ensemble for Split 1..."
python ensemble_custom.py --dataset ntu/xsub --split-num 1 --main-dir work_dir/ntu_custom/split1/
echo ""

echo "✓ Split 1 Evaluation Complete! Results saved to: results_split1.txt"
echo ""

################################################################################
# SPLIT 2: Training
################################################################################
echo ""
echo "================================================================================"
echo "  SPLIT 2: TRAINING (6 models)"
echo "================================================================================"
echo ""

echo "[1/6] Training Joint CoM 1..."
python main.py --config config/ntu60-custom-split2/joint_com_1.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 2 - Joint CoM 1"
    exit 1
fi
echo ""

echo "[2/6] Training Bone CoM 1..."
python main.py --config config/ntu60-custom-split2/bone_com_1.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 2 - Bone CoM 1"
    exit 1
fi
echo ""

echo "[3/6] Training Joint CoM 2..."
python main.py --config config/ntu60-custom-split2/joint_com_2.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 2 - Joint CoM 2"
    exit 1
fi
echo ""

echo "[4/6] Training Bone CoM 2..."
python main.py --config config/ntu60-custom-split2/bone_com_2.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 2 - Bone CoM 2"
    exit 1
fi
echo ""

echo "[5/6] Training Joint CoM 21..."
python main.py --config config/ntu60-custom-split2/joint_com_21.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 2 - Joint CoM 21"
    exit 1
fi
echo ""

echo "[6/6] Training Bone CoM 21..."
python main.py --config config/ntu60-custom-split2/bone_com_21.yaml --device 0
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
python main.py --config config/ntu60-custom-split2/joint_com_1.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/joint_CoM_1/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/joint_CoM_1/
echo ""

echo "[2/6] Evaluating Bone CoM 1..."
python main.py --config config/ntu60-custom-split2/bone_com_1.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/bone_CoM_1/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/bone_CoM_1/
echo ""

echo "[3/6] Evaluating Joint CoM 2..."
python main.py --config config/ntu60-custom-split2/joint_com_2.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/joint_CoM_2/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/joint_CoM_2/
echo ""

echo "[4/6] Evaluating Bone CoM 2..."
python main.py --config config/ntu60-custom-split2/bone_com_2.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/bone_CoM_2/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/bone_CoM_2/
echo ""

echo "[5/6] Evaluating Joint CoM 21..."
python main.py --config config/ntu60-custom-split2/joint_com_21.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/joint_CoM_21/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/joint_CoM_21/
echo ""

echo "[6/6] Evaluating Bone CoM 21..."
python main.py --config config/ntu60-custom-split2/bone_com_21.yaml --phase test --save-score True --weights work_dir/ntu_custom/split2/bone_CoM_21/runs.pt --device 0 --work-dir work_dir/ntu_custom/split2/bone_CoM_21/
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
echo "  SPLIT 3: TRAINING (6 models)"
echo "================================================================================"
echo ""

echo "[1/6] Training Joint CoM 1..."
python main.py --config config/ntu60-custom-split3/joint_com_1.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 3 - Joint CoM 1"
    exit 1
fi
echo ""

echo "[2/6] Training Bone CoM 1..."
python main.py --config config/ntu60-custom-split3/bone_com_1.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 3 - Bone CoM 1"
    exit 1
fi
echo ""

echo "[3/6] Training Joint CoM 2..."
python main.py --config config/ntu60-custom-split3/joint_com_2.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 3 - Joint CoM 2"
    exit 1
fi
echo ""

echo "[4/6] Training Bone CoM 2..."
python main.py --config config/ntu60-custom-split3/bone_com_2.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 3 - Bone CoM 2"
    exit 1
fi
echo ""

echo "[5/6] Training Joint CoM 21..."
python main.py --config config/ntu60-custom-split3/joint_com_21.yaml --device 0
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed for Split 3 - Joint CoM 21"
    exit 1
fi
echo ""

echo "[6/6] Training Bone CoM 21..."
python main.py --config config/ntu60-custom-split3/bone_com_21.yaml --device 0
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
python main.py --config config/ntu60-custom-split3/joint_com_1.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/joint_CoM_1/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/joint_CoM_1/
echo ""

echo "[2/6] Evaluating Bone CoM 1..."
python main.py --config config/ntu60-custom-split3/bone_com_1.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/bone_CoM_1/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/bone_CoM_1/
echo ""

echo "[3/6] Evaluating Joint CoM 2..."
python main.py --config config/ntu60-custom-split3/joint_com_2.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/joint_CoM_2/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/joint_CoM_2/
echo ""

echo "[4/6] Evaluating Bone CoM 2..."
python main.py --config config/ntu60-custom-split3/bone_com_2.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/bone_CoM_2/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/bone_CoM_2/
echo ""

echo "[5/6] Evaluating Joint CoM 21..."
python main.py --config config/ntu60-custom-split3/joint_com_21.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/joint_CoM_21/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/joint_CoM_21/
echo ""

echo "[6/6] Evaluating Bone CoM 21..."
python main.py --config config/ntu60-custom-split3/bone_com_21.yaml --phase test --save-score True --weights work_dir/ntu_custom/split3/bone_CoM_21/runs.pt --device 0 --work-dir work_dir/ntu_custom/split3/bone_CoM_21/
echo ""

echo "Running Six-Way Ensemble for Split 3..."
python ensemble_custom.py --dataset ntu/xsub --split-num 3 --main-dir work_dir/ntu_custom/split3/
echo ""

echo "✓ Split 3 Evaluation Complete! Results saved to: results_split3.txt"
echo ""

################################################################################
# Generate Combined Results
################################################################################
echo ""
echo "================================================================================"
echo "  GENERATING FINAL COMBINED RESULTS"
echo "================================================================================"
echo ""

python combine_results.py

echo ""
echo "✓ Final combined results saved to: final_results.txt"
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
echo "  - Total Models Trained: 18 (3 splits × 6 models)"
echo "  - Total Time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo ""
echo "Results Files:"
echo "  - results_split1.txt (Split 1 ensemble results)"
echo "  - results_split2.txt (Split 2 ensemble results)"
echo "  - results_split3.txt (Split 3 ensemble results)"
echo "  - final_results.txt  (Combined results with statistics)"
echo ""
echo "To view final results:"
echo "  cat final_results.txt"
echo ""
echo "================================================================================"


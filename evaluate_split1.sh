#!/bin/bash
echo "============================================"
echo "  Evaluating Split 1"
echo "============================================"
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

echo "============================================"
echo "  Running Six-Way Ensemble for Split 1..."
echo "============================================"
python ensemble_custom.py --dataset ntu/xsub --split-num 1 --main-dir work_dir/ntu_custom/split1/

echo ""
echo "============================================"
echo "  Split 1 Evaluation Complete!"
echo "============================================"


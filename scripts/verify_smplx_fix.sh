#!/bin/bash
#
# 验证 smplx 修复并清除缓存
#

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
WORKSPACE_ROOT="$(dirname "$PROJECT_ROOT")"

echo "========================================================================"
echo "验证 smplx 修复 - 清除缓存并检查"
echo "========================================================================"
echo ""

echo "注意: 此脚本需要配置 ENV_PATH 环境变量"
echo "例如: export ENV_PATH=/path/to/anaconda3/envs/your_env"
echo ""

if [ -z "$ENV_PATH" ]; then
    echo "警告: ENV_PATH 未设置，使用默认路径"
    # 尝试自动检测 conda 环境
    if [ -n "$CONDA_PREFIX" ]; then
        ENV_PATH="$CONDA_PREFIX"
        echo "检测到 conda 环境: $ENV_PATH"
    else
        echo "错误: 请设置 ENV_PATH 环境变量"
        echo "例如: export ENV_PATH=/path/to/anaconda3/envs/your_env"
        exit 1
    fi
fi

SMPLX_PATH="$ENV_PATH/lib/python*/site-packages/smplx"

# 1. 检查修改
echo "步骤 1: 检查 body_models.py 修改状态"
echo "----------------------------------------"

if grep -q "^        joints = self.vertex_joint_selector(vertices, joints)" "$SMPLX_PATH/body_models.py"; then
    echo "✓ 找到未注释的 vertex_joint_selector 调用"
    
    # 显示所有出现的位置
    echo ""
    echo "出现位置:"
    grep -n "^        joints = self.vertex_joint_selector" "$SMPLX_PATH/body_models.py"
else
    echo "✗ 未找到未注释的 vertex_joint_selector 调用"
    echo "  文件可能未正确修改"
    exit 1
fi

echo ""

# 2. 清除 Python 缓存
echo "步骤 2: 清除 Python 缓存"
echo "----------------------------------------"

CACHE_COUNT=$(find "$SMPLX_PATH" -name "*.pyc" -o -name "__pycache__" -type d | wc -l)
echo "找到 $CACHE_COUNT 个缓存文件/目录"

if [ $CACHE_COUNT -gt 0 ]; then
    echo "清除 .pyc 文件..."
    find "$SMPLX_PATH" -name "*.pyc" -delete 2>/dev/null || true
    
    echo "清除 __pycache__ 目录..."
    find "$SMPLX_PATH" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
    
    echo "✓ 缓存已清除"
else
    echo "✓ 无需清除缓存"
fi

echo ""

# 3. 检查 MANO 模型文件
echo "步骤 3: 检查 MANO 模型文件"
echo "----------------------------------------"

MANO_PATH="${WORKSPACE_ROOT}/weights/MANO"
if [ -f "$MANO_PATH/mano/MANO_RIGHT.pkl" ]; then
    echo "✓ 找到 mano/MANO_RIGHT.pkl"
else
    echo "✗ 未找到 mano/MANO_RIGHT.pkl"
fi

if [ -f "$MANO_PATH/mano/MANO_LEFT.pkl" ]; then
    echo "✓ 找到 mano/MANO_LEFT.pkl"
else
    echo "✗ 未找到 mano/MANO_LEFT.pkl"
fi

echo ""

# 4. 生成测试脚本
echo "步骤 4: 生成测试脚本"
echo "----------------------------------------"

TEST_SCRIPT="/tmp/test_mano_joints_$$.py"

# 使用变量替换生成测试脚本
cat > "$TEST_SCRIPT" << PYTHON_EOF
import sys
import torch
import smplx

print("测试 MANO 关节点输出...")
print("-" * 60)

try:
    # 创建 MANO 模型
    mano = smplx.create(
        model_path='$MANO_PATH',
        model_type='mano',
        is_rhand=True,
        use_pca=False,
        flat_hand_mean=False
    )
    
    # 前向传播
    with torch.no_grad():
        output = mano(
            global_orient=torch.zeros(1, 3),
            hand_pose=torch.zeros(1, 45),
            transl=torch.zeros(1, 3)
        )
    
    num_joints = output.joints.shape[1]
    print(f"关节点数量: {num_joints}")
    
    if num_joints == 21:
        print("✓ 成功！输出 21 个关节点（包括指尖）")
        sys.exit(0)
    elif num_joints == 16:
        print("✗ 失败！仍然只有 16 个关节点（缺少指尖）")
        print("  可能需要:")
        print("  1. 重启 Python 环境")
        print("  2. 检查是否在正确的 conda 环境中")
        print("  3. 确认 body_models.py 修改正确")
        sys.exit(1)
    else:
        print(f"⚠️  异常！输出 {num_joints} 个关节点")
        sys.exit(1)
        
except Exception as e:
    print(f"✗ 错误: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
PYTHON_EOF

echo "✓ 测试脚本已生成: $TEST_SCRIPT"

echo ""

# 5. 运行测试
echo "步骤 5: 运行测试"
echo "----------------------------------------"
echo "请在正确的 conda 环境中运行以下命令:"
echo ""
echo "  conda activate dex_env"
echo "  python $TEST_SCRIPT"
echo ""
echo "或者直接运行:"
echo "  $ENV_PATH/bin/python $TEST_SCRIPT"
echo ""

echo "========================================================================"
echo "验证完成"
echo "========================================================================"
echo ""
echo "下一步:"
echo "  1. 如果测试通过（21 个关节点），重新转换所有数据集"
echo "  2. 如果测试失败（16 个关节点），尝试:"
echo "     - 重启终端"
echo "     - 重新激活 conda 环境"
echo "     - 再次运行测试"
echo ""

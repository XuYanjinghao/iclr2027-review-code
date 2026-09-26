#!/bin/bash
#
# 自动修复 smplx 包，使其返回 21 个关节点（包括指尖）
#
# 根据 ARCTIC 官方文档，需要取消注释 body_models.py 中的第 1681 行：
# joints = self.vertex_joint_selector(vertices, joints)
#

set -e

echo "========================================================================"
echo "修复 smplx 包 - 启用 21 个关节点输出（包括指尖）"
echo "========================================================================"
echo ""

# 查找所有 smplx 安装
SMPLX_FILES=$(find /path/to/conda -name "body_models.py" -path "*/smplx/*" 2>/dev/null)

if [ -z "$SMPLX_FILES" ]; then
    echo "❌ 错误: 未找到 smplx 安装"
    echo "请确保已安装 smplx 包"
    exit 1
fi

echo "找到以下 smplx 安装:"
echo "$SMPLX_FILES"
echo ""

# 处理每个文件
for FILE in $SMPLX_FILES; do
    echo "----------------------------------------"
    echo "处理: $FILE"
    echo "----------------------------------------"
    
    # 备份原文件
    BACKUP="${FILE}.backup_$(date +%Y%m%d_%H%M%S)"
    cp "$FILE" "$BACKUP"
    echo "✓ 已备份到: $BACKUP"
    
    # 检查 MANO 部分（约第 1681 行）是否已经修改过
    # 注意：有两种注释格式需要检查
    # 格式1: # joints = self.vertex_joint_selector
    # 格式2: # # Add pre-selected extra joints... (下一行是注释的)
    
    # 查找 MANO 类中的 vertex_joint_selector 调用
    MANO_LINE=$(grep -n "class MANO" "$FILE" | head -1 | cut -d: -f1)
    if [ -z "$MANO_LINE" ]; then
        echo "⚠️  警告: 未找到 MANO 类定义"
        continue
    fi
    
    # 在 MANO 类定义之后查找被注释的 vertex_joint_selector
    COMMENTED_LINE=$(tail -n +$MANO_LINE "$FILE" | grep -n "^        # joints = self.vertex_joint_selector(vertices, joints)" | head -1 | cut -d: -f1)
    
    if [ -z "$COMMENTED_LINE" ]; then
        echo "✓ MANO 部分已经修改过（或格式不同）"
        # 验证是否真的已修改
        if tail -n +$MANO_LINE "$FILE" | grep -q "^        joints = self.vertex_joint_selector(vertices, joints)"; then
            echo "  确认：已找到未注释的 vertex_joint_selector 调用"
        else
            echo "  ⚠️  警告：未找到 vertex_joint_selector 调用，请手动检查"
        fi
        continue
    fi
    
    # 执行修改：取消注释
    sed -i 's/^        # joints = self.vertex_joint_selector(vertices, joints)/        joints = self.vertex_joint_selector(vertices, joints)/' "$FILE"
    
    # 验证修改
    if grep -q "^        joints = self.vertex_joint_selector(vertices, joints)" "$FILE"; then
        echo "✓ 修改成功！"
        
        # 显示修改前后的对比
        echo ""
        echo "修改内容:"
        echo "  修改前: # joints = self.vertex_joint_selector(vertices, joints)"
        echo "  修改后: joints = self.vertex_joint_selector(vertices, joints)"
    else
        echo "❌ 修改失败！"
        echo "   恢复备份..."
        cp "$BACKUP" "$FILE"
        echo "   已恢复原文件"
    fi
    
    echo ""
done

echo "========================================================================"
echo "修复完成！"
echo "========================================================================"
echo ""
echo "下一步:"
echo "  1. 运行测试脚本验证修改:"
echo "     cd /path/to/workspace/Dex"
echo "     python scripts/debug_mano_joints.py"
echo ""
echo "  2. 重新转换所有数据集:"
echo "     python scripts/convert_arctic.py"
echo "     python scripts/convert_dexybc.py"
echo "     python scripts/convert_h2o.py"
echo "     python scripts/convert_hoi4d.py"
echo "     python scripts/convert_hot3d.py"
echo "     python scripts/convert_taco.py"
echo ""
echo "  3. 验证转换结果:"
echo "     python scripts/check_data_format.py"
echo ""

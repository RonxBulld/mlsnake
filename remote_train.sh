#!/bin/bash

# 远程GPU训练脚本
# 使用rsync进行稳定的文件同步，避免sshfs的文件系统挂载问题
#
# 为什么抛弃sshfs:
# 1. 网络不稳定时容易导致文件系统挂载失效
# 2. 大量文件操作时性能问题严重
# 3. 某些情况下会导致本地文件系统锁死
# 4. 需要FUSE权限和复杂的权限管理
#
# rsync的优势:
# 1. 稳定可靠，支持断点续传
# 2. 性能优秀，支持压缩传输
# 3. 无需特殊权限，不依赖FUSE
# 4. 自动处理文件变更检测

# 注意：不使用 set -e，因为我们需要在训练失败时也执行关机逻辑

# 默认参数
DEFAULT_USER="root"
DEFAULT_SHUTDOWN="yes"

# 远程服务器环境变量
REMOTE_PATH="/root/miniconda3/bin:/usr/local/bin:/root/miniconda3/bin:/usr/local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
REMOTE_PYTHONPATH="\$PYTHONPATH"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的消息
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 关机函数
shutdown_remote_server() {
    if [[ "$SHUTDOWN" == "yes" ]]; then
        print_info "准备关闭远程服务器..."
        # 等待几秒钟确保所有操作完成
        sleep 3

        # 发送关机命令
        if ssh -p "$PORT" "$USER@$HOST" "export PATH=$REMOTE_PATH && shutdown -h now" 2>/dev/null; then
            print_success "已发送关机命令到远程服务器"
        else
            print_warning "关机命令发送失败，请手动关闭服务器"
        fi
    else
        print_info "训练完成，不关闭服务器"
    fi
}

# 显示使用帮助
show_help() {
    echo "远程GPU训练脚本"
    echo ""
    echo "用法: $0 [选项]"
    echo ""
    echo "必需参数:"
    echo "  -p, --port PORT          SSH端口号"
    echo "  -h, --host HOST          远程主机名或IP地址"
    echo "  -c, --command COMMAND    要执行的训练命令"
    echo ""
    echo "可选参数:"
    echo "  -u, --user USERNAME      SSH用户名 (默认: $DEFAULT_USER)"
    echo "  -s, --shutdown           训练完成后关机 (默认: $DEFAULT_SHUTDOWN)"
    echo "  --no-shutdown            训练完成后不关机"
    echo "  --timeout SECONDS        训练超时时间(秒)，不设置则无限制"
    echo "  --help                   显示此帮助信息"
    echo ""
    echo "功能说明:"
    echo "  - 使用rsync稳定同步本地工作目录到远程服务器"
    echo "  - 自动处理远程服务器的 /root/autodl-tmp/models 目录"
    echo "  - 如果远程 models 目录不存在，会自动创建"
    echo "  - 训练完成后自动同步结果文件和模型回本地"
    echo ""
    echo "传输方式:"
    echo "  - 使用rsync进行文件同步，避免sshfs的文件系统挂载问题"
    echo "  - 支持断点续传，网络不稳定时能自动恢复"
    echo "  - 不需要特殊权限，无FUSE依赖"
    echo ""
    echo "注意: 无论训练成功还是失败，都会执行关机操作（除非指定 --no-shutdown）"
    echo ""
    echo "示例:"
    echo "  $0 -p 22 -h gpu-server.com -c 'python3 main.py --mode train --episodes 1000'"
    echo "  $0 --port 2222 --host 192.168.1.100 --user admin --command 'python3 train.py'"
    echo "  $0 --port 22 --host gpu-server.com --command 'python3 train.py' --no-shutdown"
}

# 解析命令行参数
USER="$DEFAULT_USER"
SHUTDOWN="$DEFAULT_SHUTDOWN"
PORT=""
HOST=""
COMMAND=""
TRAIN_TIMEOUT=""

while [[ $# -gt 0 ]]; do
    case $1 in
        -u|--user)
            USER="$2"
            shift 2
            ;;
        -p|--port)
            PORT="$2"
            shift 2
            ;;
        -h|--host)
            HOST="$2"
            shift 2
            ;;
        -c|--command)
            COMMAND="$2"
            shift 2
            ;;
        -s|--shutdown)
            SHUTDOWN="yes"
            shift
            ;;
        --no-shutdown)
            SHUTDOWN="no"
            shift
            ;;
        --timeout)
            TRAIN_TIMEOUT="$2"
            shift 2
            ;;
        --help)
            show_help
            exit 0
            ;;
        *)
            print_error "未知参数: $1"
            show_help
            exit 1
            ;;
    esac
done

# 检查必需参数
if [[ -z "$PORT" || -z "$HOST" || -z "$COMMAND" ]]; then
    print_error "缺少必需参数!"
    echo ""
    show_help
    exit 1
fi

# 验证参数格式
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [[ "$PORT" -lt 1 ]] || [[ "$PORT" -gt 65535 ]]; then
    print_error "端口号无效: $PORT (必须是1-65535之间的数字)"
    exit 1
fi

# 验证timeout参数（如果提供）
if [[ -n "$TRAIN_TIMEOUT" ]] && ! [[ "$TRAIN_TIMEOUT" =~ ^[0-9]+$ ]]; then
    print_error "超时时间无效: $TRAIN_TIMEOUT (必须是正整数)"
    exit 1
fi

# 获取当前工作目录的绝对路径
LOCAL_DIR="$(pwd)"

# 检查本地目录是否存在
if [[ ! -d "$LOCAL_DIR" ]]; then
    print_error "本地目录不存在: $LOCAL_DIR"
    exit 1
fi
REMOTE_WORKSPACE="/tmp/remote_workspace_$(date +%s)_$RANDOM"
REMOTE_MODELS_DIR="/root/autodl-tmp/models"

print_info "开始远程GPU训练任务"
print_info "========================================"
print_info "SSH用户信息: $USER@$HOST:$PORT"
print_info "本地目录: $LOCAL_DIR"
print_info "远程工作目录: $REMOTE_WORKSPACE"
print_info "远程models目录: $REMOTE_MODELS_DIR"
print_info "训练命令: $COMMAND"
print_info "训练完成后关机: $SHUTDOWN"
print_info "========================================"

# 检查rsync是否安装
if ! command -v rsync &> /dev/null; then
    print_error "rsync 未安装。请先安装 rsync:"
    echo "  Ubuntu/Debian: sudo apt-get install rsync"
    echo "  CentOS/RHEL: sudo yum install rsync"
    echo "  macOS: brew install rsync"
    exit 1
fi

# 检查SSH连接和环境
print_info "检查SSH连接..."
if ! ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no -p "$PORT" "$USER@$HOST" "echo 'SSH连接成功'" &> /dev/null; then
    print_error "无法连接到远程服务器 $USER@$HOST:$PORT"
    print_error "请检查:"
    print_error "  1. 网络连接"
    print_error "  2. SSH服务是否运行"
    print_error "  3. 用户名和密码是否正确"
    print_error "  4. 防火墙设置"
    exit 1
fi
print_success "SSH连接检查通过"

# 使用rsync同步文件到远程服务器
print_info "使用rsync同步文件到远程服务器..."

# 创建远程工作目录
if ! ssh -p "$PORT" "$USER@$HOST" "export PATH=$REMOTE_PATH && mkdir -p $REMOTE_WORKSPACE" 2>/dev/null; then
    print_error "无法创建远程工作目录: $REMOTE_WORKSPACE"
    exit 1
fi

# 使用rsync同步文件
print_info "正在同步代码文件..."
if ! rsync -avz --delete --exclude='.git/' --exclude='__pycache__/' --exclude='*.pyc' --exclude='*.pth' --exclude='*.log' \
     -e "ssh -p $PORT -o StrictHostKeyChecking=no" "$LOCAL_DIR/" "$USER@$HOST:$REMOTE_WORKSPACE/"; then
    print_error "rsync同步失败！"
    ssh -p "$PORT" "$USER@$HOST" "export PATH=$REMOTE_PATH && rm -rf $REMOTE_WORKSPACE" 2>/dev/null || true
    exit 1
fi
print_success "代码文件同步成功"

# 处理models目录：确保远程models目录存在，并同步本地models文件
print_info "检查远程models目录..."
if ! ssh -p "$PORT" "$USER@$HOST" "export PATH=$REMOTE_PATH && test -d $REMOTE_MODELS_DIR" 2>/dev/null; then
    print_info "远程models目录不存在，创建中..."
    if ! ssh -p "$PORT" "$USER@$HOST" "export PATH=$REMOTE_PATH && mkdir -p $REMOTE_MODELS_DIR" 2>/dev/null; then
        print_error "无法创建远程models目录: $REMOTE_MODELS_DIR"
        exit 1
    fi
    print_success "远程models目录创建成功"
else
    print_info "远程models目录已存在"
fi

# 确保本地models目录存在
if [[ ! -d "$LOCAL_DIR/models" ]]; then
    print_info "创建本地models目录..."
    mkdir -p "$LOCAL_DIR/models"
fi

# 同步本地models文件到远程（如果有的话）
if [[ -n "$(ls -A "$LOCAL_DIR/models" 2>/dev/null)" ]]; then
    print_info "同步本地models文件到远程..."
    if ! rsync -avz --exclude='.git/' -e "ssh -p $PORT -o StrictHostKeyChecking=no" \
         "$LOCAL_DIR/models/" "$USER@$HOST:$REMOTE_MODELS_DIR/"; then
        print_warning "models文件同步失败，将继续执行训练"
    else
        print_success "models文件同步成功"
    fi
fi

# 清理函数
cleanup() {
    print_info "清理资源..."

    # 使用 subshell 执行清理操作，即使出错也不会影响关机
    (
        # 在 subshell 中设置错误处理
        set +e  # 不因错误退出 subshell

        # 如果训练成功，先同步结果文件回本地
        if [[ -n "$REMOTE_WORKSPACE" && "$TRAIN_SUCCESS" == "true" ]]; then
            print_info "同步训练结果回本地..."

            # 同步训练结果（排除源代码文件，只同步新生成的结果文件）
            if ! rsync -avz --exclude='*.py' --exclude='__pycache__/' --exclude='.git/' --exclude='*.pyc' --exclude='*.pth' \
                 -e "ssh -p $PORT -o StrictHostKeyChecking=no" \
                 "$USER@$HOST:$REMOTE_WORKSPACE/" "$LOCAL_DIR/" 2>/dev/null; then
                print_warning "训练结果同步失败"
            else
                print_success "训练结果同步成功"
            fi

            # 同步models目录的结果
            if ssh -p "$PORT" "$USER@$HOST" "export PATH=$REMOTE_PATH && test -d $REMOTE_MODELS_DIR" 2>/dev/null; then
                print_info "同步models结果..."
                if ! rsync -avz -e "ssh -p $PORT -o StrictHostKeyChecking=no" \
                     "$USER@$HOST:$REMOTE_MODELS_DIR/" "$LOCAL_DIR/models/" 2>/dev/null; then
                    print_warning "models结果同步失败"
                else
                    print_success "models结果同步成功"
                fi
            fi
        fi

        # 删除远程工作目录
        if [[ -n "$PORT" && -n "$USER" && -n "$HOST" && -n "$REMOTE_WORKSPACE" ]]; then
            print_info "删除远程工作目录..."
            ssh -p "$PORT" "$USER@$HOST" "export PATH=$REMOTE_PATH && rm -rf $REMOTE_WORKSPACE" 2>/dev/null || print_warning "删除远程工作目录失败"
        fi

        print_success "清理完成"
    )

    # 最后执行关机操作，确保一切操作都完成后才关机
    # 使用双重保护：无论cleanup内部是否出错，都要尝试关机
    print_info "执行最终关机操作..."
    shutdown_remote_server
}

# 设置退出时的清理
trap cleanup EXIT

# 安装Python依赖
print_info "检查并安装Python依赖..."
if ssh -p "$PORT" "$USER@$HOST" "export PATH=$REMOTE_PATH && test -f $REMOTE_WORKSPACE/requirements.txt" 2>/dev/null; then
    print_info "检测到requirements.txt文件，开始安装依赖..."

    # 安装依赖
    print_info "正在安装requirements.txt中的依赖..."
    if ssh -p "$PORT" "$USER@$HOST" "export PATH=$REMOTE_PATH && cd $REMOTE_WORKSPACE && python3 -m pip install -r requirements.txt"; then
        print_success "Python依赖安装成功"
    else
        print_error "Python依赖安装失败，请检查requirements.txt文件或网络连接"
        exit 1
    fi
else
    print_info "未检测到requirements.txt文件，跳过依赖安装"
fi

# 检查并添加默认的model_path参数
if [[ "$COMMAND" != *"--model-path"* ]]; then
    #print_info "添加默认模型路径参数..."
    #COMMAND="$COMMAND --model-path /root/autodl-tmp/models/snake_model.pth"
    true
fi

# 在远程服务器上执行训练
print_info "开始执行训练..."
REMOTE_COMMAND="cd $REMOTE_WORKSPACE && export PATH=$REMOTE_PATH && export PYTHONPATH=$REMOTE_WORKSPACE:$REMOTE_PYTHONPATH && $COMMAND"

# 显示将要执行的命令
print_info "执行命令: $REMOTE_COMMAND"

# 执行训练命令，并记录结果
TRAIN_SUCCESS=false
TRAIN_START_TIME=$(date +%s)

# 使用timeout命令限制训练时间（可选，可以通过环境变量设置）
TIMEOUT_CMD=""
if [[ -n "$TRAIN_TIMEOUT" ]]; then
    TIMEOUT_CMD="timeout $TRAIN_TIMEOUT"
fi

if $TIMEOUT_CMD ssh -p "$PORT" -o ServerAliveInterval=60 -o ServerAliveCountMax=3 "$USER@$HOST" "$REMOTE_COMMAND"; then
    TRAIN_END_TIME=$(date +%s)
    TRAIN_DURATION=$((TRAIN_END_TIME - TRAIN_START_TIME))
    print_success "训练完成！耗时: ${TRAIN_DURATION}秒"
    TRAIN_SUCCESS=true
else
    TRAIN_END_TIME=$(date +%s)
    TRAIN_DURATION=$((TRAIN_END_TIME - TRAIN_START_TIME))
    EXIT_CODE=$?
    if [[ $EXIT_CODE -eq 124 ]]; then
        print_warning "训练因超时终止！耗时: ${TRAIN_DURATION}秒"
    else
        print_error "训练失败！退出码: $EXIT_CODE, 耗时: ${TRAIN_DURATION}秒"
    fi
    TRAIN_SUCCESS=false
fi

# 根据训练结果设置退出码
if [[ "$TRAIN_SUCCESS" == "true" ]]; then
    print_success "远程训练任务成功完成！"
    exit 0
else
    print_error "远程训练任务失败！"
    exit 1
fi
